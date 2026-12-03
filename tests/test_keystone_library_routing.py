import json
from types import SimpleNamespace

import pytest

from hierarchical_retrieval.keystone_topics import register_memory_tools


@pytest.fixture
def connect(tmp_path):
    pytest.importorskip("keystone.tools")

    def session(agent, *libraries, workspace="shared"):
        specs = {}
        registry = SimpleNamespace(register=lambda spec, **_: specs.update({spec.name: spec}))
        register_memory_tools(
            registry, tmp_path, workspace, library=libraries[0], libraries=libraries[1:], agent_id=agent
        )
        return specs

    return session


def call(specs, name, **args):
    result = specs[name].handler(args, None)
    assert result.ok, result.error
    return json.loads(result.content)


def note(specs, library, text, topic="交接"):
    return call(specs, "topic_note", library=library, topic=topic, text=text)


def test_locates_by_source_and_follows_same_object_across_writers(connect):
    reader = connect("reader", "west", "east")
    writer = connect("writer", "east", "west")
    note(writer, "west", "签收木盒的人是杨杉。")
    note(writer, "east", "签收银色刻刀的人是宋凯。")
    note(writer, "east", "签收木盒的人是高征。")
    note(writer, "east", "更正，签收银色刻刀的人是陆琴。")
    note(writer, "east", "更正，签收木盒的人是梁铭。")
    result = call(reader, "topic_locate", query="上次签收银色刻刀的人最后是谁？")
    assert result["status"] == "located"
    assert (result["library"], result["topic"]) == ("east", "交接")
    hits = result["candidates"][0]["matches"]
    assert [item["revision"] for item in hits] == [3, 1]
    for row in hits:
        fetched = call(reader, "topic_source", library="east", topic="交接", message_id=row["message_id"])
        assert fetched["content"] == row["quote"]
    assert "陆琴" in hits[0]["quote"]
    assert call(reader, "topic_list", library="east")["current"] is None


def test_requires_clarification_for_identical_objects_and_conjoins_original_clue(connect):
    host = connect("reader", "west", "east")
    note(host, "west", "旋紧瓶盖，用蓝绳封口。")
    note(host, "east", "旋紧瓶盖，用紫绳封口。")
    note(host, "east", "修理书架也用蓝绳。")
    result = call(host, "topic_locate", query="旋紧瓶盖")
    assert result["status"] == "clarify"
    assert {s["library"] for s in result["candidates"]} == {"west", "east"}
    assert all("matches" not in s for s in result["candidates"])
    answer = call(host, "topic_locate", query="旋紧瓶盖", clue="蓝绳")
    assert answer["status"] == "located"
    assert answer["library"] == "west"
    assert call(host, "topic_locate", query="旋紧瓶盖", clue="书架")["status"] == "missing"


def test_host_scope_is_mandatory_and_workspace_isolated(connect):
    allowed = connect("reader", "north", "south")
    private = connect("private-writer", "private")
    elsewhere = connect("writer", "south", workspace="other")
    note(private, "private", "标记青铜剪刀后锁进内柜。")
    note(elsewhere, "south", "标记青铜剪刀后锁进外柜。")
    result = call(allowed, "topic_locate", query="青铜剪刀")
    assert result == {"status": "missing", "candidates": [], "reason": result["reason"]}
    assert not allowed["topic_locate"].handler({"query": "青铜剪刀", "library": "private"}, None).ok
    assert allowed["topic_locate"].read_only
    assert "library" not in allowed["topic_locate"].schema["properties"]
    assert not allowed["topic_locate"].handler({"query": " "}, None).ok


def test_vague_question_does_not_default_to_the_only_active_library(connect):
    host = connect("reader", "alpha", "beta")
    note(host, "alpha", "转交档案袋给江禾。")
    call(host, "topic_open", topic="交接", library="alpha")
    assert call(host, "topic_locate", query="上次那个最后到底是谁？")["status"] == "clarify"
    assert call(host, "topic_locate", query="刚才改成什么了？")["status"] == "clarify"


def test_subject_and_requested_fields_in_separate_sentences(connect):
    reader = connect("reader", "red", "green")
    writer = connect("writer", "green", "red")
    for lib, action in (("red", "擦净镜片"), ("green", "叠好垫布")):
        note(writer, lib, f"托盘验收时{action}。签收人是阿秋，柜位是八号。")
    for serial in range(55):
        note(writer, "green", f"托盘验收时叠好垫布。签收人是安禾，柜位为第{serial}号。")
    prompt = "托盘叠好垫布的那件事，现用的签收人和柜位是什么？"
    result = call(reader, "topic_locate", query=prompt)
    assert result["status"] == "located" and result["library"] == "green"
    hits = result["candidates"][0]["matches"]
    assert [item["revision"] for item in hits] == [56, 55, 54, 53, 52]
    assert "叠好垫布" in hits[0]["quote"] and "第54号" in hits[0]["quote"]
    assert call(reader, "topic_locate", query="托盘验收的签收人和柜位呢？")["status"] == "clarify"


def test_clarification_may_be_in_another_sentence_of_the_same_event(connect):
    reader = connect("reader", "south", "west")
    note(reader, "south", "领用的是竹夹。木槿在场。")
    note(reader, "west", "领用的是竹夹。兰青在场。")
    # A different message about a different item in the other branch is not support.
    note(reader, "west", "领用的是吊秤。木槿在场。")
    result = call(reader, "topic_locate", query="竹夹", clue="木槿")
    assert result["status"] == "located" and result["library"] == "south"
