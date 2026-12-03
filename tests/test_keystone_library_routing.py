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
    assert result["message_id"] == result["revision"] == 3
    assert result["next_tool"] == "topic_source"
    assert "陆琴" not in str(result) and "宋凯" not in str(result)
    fetched = call(reader, "topic_source", library="east", topic="交接", message_id=result["message_id"])
    assert "陆琴" in fetched["content"]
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
    assert result["revision"] == 56
    fetched = call(reader, "topic_source", library="green", topic="交接", message_id=result["message_id"])
    assert "叠好垫布" in fetched["content"] and "第54号" in fetched["content"]
    assert call(reader, "topic_locate", query="托盘验收的签收人和柜位呢？")["status"] == "clarify"


def test_clarification_may_be_in_another_sentence_of_the_same_event(connect):
    reader = connect("reader", "south", "west")
    note(reader, "south", "领用的是竹夹。木槿在场。")
    note(reader, "west", "领用的是竹夹。兰青在场。")
    # A different message about a different item in the other branch is not support.
    note(reader, "west", "领用的是吊秤。木槿在场。")
    result = call(reader, "topic_locate", query="竹夹", clue="木槿")
    assert result["status"] == "located" and result["library"] == "south"


def test_scoped_fuzzy_lookup_does_not_turn_wrong_action_into_evidence(connect):
    worker = connect("worker", "east", "west")
    note(worker, "east", "石像底座；旋松螺钉。验收人陆秋。")
    note(worker, "west", "石像底座；夹紧弹片。验收人陈安。")
    wrong = call(worker, "topic_search", library="east", topic="交接", query="石像底座的夹紧弹片")
    assert wrong["matches"] == [] and wrong["next_tool"] == "topic_locate"
    assert "west" not in str(wrong) and "陈安" not in str(wrong)
    right = call(worker, "topic_search", library="east", topic="交接", query="石像底座的旋松螺钉")
    assert right["matches"][0]["message_id"] == 1
    missing = call(worker, "topic_search", library="west", topic="不曾存在", query="石像底座")
    assert missing["matches"] == [] and missing["next_tool"] == "topic_locate"


def test_distinct_events_within_same_branch_can_require_clarification(connect):
    worker = connect("worker", "north", "south")
    note(worker, "north", "打磨银框后，查验木板。")
    note(worker, "north", "推开铁门后，搬运铜环。")
    result = call(worker, "topic_locate", query="打磨银框、搬运铜环")
    assert result["status"] == "clarify"
    assert "message_id" not in result


def test_document_qualifier_must_match_the_entire_title_stem_or_the_note(connect):
    worker = connect("reader", "east", "west")
    note(worker, "east", "绕过木梯，读数是三格。", topic="泵房巡检")
    note(worker, "west", "绕过木梯，读数是七格。", topic="仓库库存")
    right = call(worker, "topic_locate", query="绕过木梯", clue="巡检表")
    assert right["status"] == "located" and right["library"] == "east"
    assert call(worker, "topic_locate", query="绕过木梯", clue="北楼巡检表")["status"] == "missing"
    note(worker, "west", "绕过木梯，在南楼标本柜旁签到。", topic="值班")
    assert call(worker, "topic_locate", query="绕过木梯", clue="北楼标本柜")["status"] == "missing"
    assert call(worker, "topic_locate", query="北楼标本柜", clue="绕过木梯")["status"] == "missing"


def test_overlapping_sources_in_one_topic_cannot_be_ordered_as_revisions(connect):
    worker = connect("reader", "north", "south")
    for origin in ["north-ledger", *(["south-ledger"] * 8)]:
        call(worker, "topic_note", topic="仪表", text="回转手轮后记录压力。", source=origin)
    tied = call(worker, "topic_locate", query="回转手轮")
    assert tied["status"] == "clarify" and "message_id" not in tied
    source = call(worker, "topic_locate", query="回转手轮", clue="north-ledger")
    assert source["status"] == "located" and source["revision"] == 1


@pytest.mark.parametrize("discovery", ["topic_locate", "topic_search"])
def test_branch_correction_between_lookup_and_read_requires_new_lookup(connect, discovery):
    from hierarchical_retrieval.keystone_grounding import (
        finish_memory_read,
        needs_user_clue,
    )

    reader = connect("reader", "red", "blue")
    writer = connect("writer", "red", "blue")
    note(writer, "red", "巡查灯塔：值班人为林怡。")
    args = {"query": "巡查灯塔"} if discovery == "topic_locate" else {"topic": "交接", "query": "巡查灯塔"}

    def event(name, params):
        return {"name": name, "ok": True, "args": params, "result": call(reader, name, **params)}

    before = event(discovery, args)
    note(writer, "red", "巡查灯塔：值班人更正为丁岸。")
    source = event("topic_source", {"topic": "交接", "library": "red", "message_id": 1})
    assert "林怡" in source["result"]["content"]
    assert finish_memory_read("林怡", [before, source]) != "林怡"
    assert not needs_user_clue([before, source])
    fresh = event(discovery, args)
    current = event("topic_source", {"topic": "交接", "library": "red", "message_id": 2})
    assert finish_memory_read("丁岸", [before, source, fresh, current]) == "丁岸"
