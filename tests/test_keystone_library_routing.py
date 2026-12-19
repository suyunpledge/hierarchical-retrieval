import json
from types import SimpleNamespace

import pytest

from hierarchical_retrieval.keystone_topics import register_memory_tools


@pytest.fixture
def connect(tmp_path):
    pytest.importorskip("keystone.tools")

    def session(agent, *libraries, workspace="shared", link_revisions=False):
        specs = {}
        registry = SimpleNamespace(register=lambda spec, **_: specs.update({spec.name: spec}))
        register_memory_tools(
            registry, tmp_path, workspace, library=libraries[0], libraries=libraries[1:],
            agent_id=agent, link_revisions=link_revisions,
        )
        return specs

    return session


def call(specs, name, **args):
    result = specs[name].handler(args, None)
    assert result.ok, result.error
    return json.loads(result.content)


def note(specs, library, text, topic="交接"):
    return call(specs, "topic_note", library=library, topic=topic, text=text)


def test_source_and_corroborated_symbol_are_not_tied_by_a_field_label_alone(connect):
    reader = connect("a", "north", "south")
    writer = connect("b", "south", "north")
    for value in (950, 1350):
        call(writer, "topic_note", library="north", topic="命令执行", source="快速轮询",
             text=f"快速轮询，calculateBackoffMs 新增可选参数 options，fast 为 true 时等待 {value} 毫秒。")
    call(reader, "topic_note", topic="时间显示", source="时长", text="时长可选参数为 true 时沿用 spaced 选项。")
    call(writer, "topic_note", topic="其他", source="显示", text="显示选项为 true 时保留单位。")
    query = "快速轮询 calculateBackoffMs fast 选项"
    for clues in [{}, {"clue": "可选参数，fast 为 true 时等待 950 毫秒"}]:
        for version, revision in [("current", 2), ("earliest", 1)]:
            result = call(reader, "topic_recall", query=query, version=version, **clues)
            assert (result["status"], result["library"], result["revision"]) == ("found", "north", revision)
    assert call(reader, "topic_recall", query=query, clue="选项")["status"] != "found"
    assert call(reader, "topic_recall", query=query, clue="等待 950 毫秒和保留单位")["status"] == "clarify"
    assert call(reader, "topic_recall", query="快速轮询 fast 选项")["status"] == "clarify"
    assert call(reader, "topic_recall", query=query.replace("fast", "slow"))["status"] == "clarify"
    # The same symbol in another bank may denote another decision.
    call(writer, "topic_note", topic="其他", source="本地执行", text="本地执行 calculateBackoffMs 新增选项。")
    assert call(reader, "topic_recall", query=query)["status"] == "clarify"


def test_field_name_as_its_own_source_is_not_a_stop_word(connect):
    worker = connect("a", "north")
    call(worker, "topic_note", topic="任务", source="导出", text="导出 write_file 支持 data。")
    call(worker, "topic_note", topic="任务", source="选项", text="选项另见系统设置。")
    assert call(worker, "topic_recall", query="导出 write_file data 选项")["status"] == "clarify"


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


def test_single_library_wrong_topic_does_not_offer_a_different_item(connect):
    reader = connect("reader", "ops")
    writer = connect("writer", "ops")
    note(writer, "ops", "白榆样机存放于柳岸桥。", topic="早班")
    note(writer, "ops", "青瓷样机存放于银杏台。", topic="晚班")
    wrong = call(reader, "topic_search", topic="早班", query="青瓷样机")
    assert wrong["matches"] == [] and wrong["next_tool"] == "topic_locate"
    assert "柳岸桥" not in str(wrong)
    assert call(reader, "topic_locate", query="青瓷样机")["topic"] == "晚班"


def test_compact_receipts_keep_all_fields_and_literal_user_whitespace(tmp_path):
    pytest.importorskip("keystone.tools")
    raw = []
    for compact in (False, True):
        specs = {}
        registry = SimpleNamespace(register=lambda spec, table=specs, **_: table.update({spec.name: spec}))
        register_memory_tools(
            registry, tmp_path / str(compact), "shared", library="ops", compact_receipts=compact
        )
        write = specs["topic_note"].handler(
            {"topic": "夜班", "text": "夜班交接  A, B: 7\n  签收。", "source": "夜班"}, None
        )
        read = specs["topic_recall"].handler({"query": "夜班交接"}, None)
        assert write.ok and read.ok
        raw.append((write.content, read.content))
    for before, after in zip(*raw):
        assert json.loads(before) == json.loads(after)
        assert len(after) < len(before)
    assert json.loads(raw[1][1])["content"] == "夜班交接  A, B: 7\n  签收。"


def test_only_explain_redirected_complete_reads_without_repeating_an_obsolete_code(connect):
    old = connect("writer", "ops")
    reader = connect("reader", "ops", link_revisions=True)
    for item, text in [
        ("苍松", "苍松在月泉湾，签收码 WP-953。"),
        ("石竹", "石竹在云石滩，签收码 AP-513。"),
        ("苍松", "苍松改到秋雨亭，签收码 TF-819。"),
    ]:
        call(old, "topic_note", topic="交接", source=item, text=text)
    current = call(reader, "topic_recall", query="月泉湾 交接 地点 签收码")
    assert "修订1" in current["via"] and "现行" in current["via"]
    assert "WP-953" not in str(current) and "TF-819" in current["content"]
    del current["via"]
    assert current == call(old, "topic_recall", query="月泉湾 交接 地点 签收码")
    assert current == call(reader, "topic_recall", query="秋雨亭")
    earliest = call(reader, "topic_recall", query="秋雨亭", version="earliest")
    assert "修订3" in earliest["via"] and "最早" in earliest["via"]
    assert "TF-819" not in str(earliest) and "WP-953" in earliest["content"]
    tied = call(reader, "topic_recall", query="签收码")
    assert tied["status"] == "clarify" and "via" not in tied


def test_named_recall_follows_the_same_subject_across_writers_and_topic_noise(connect):
    from hierarchical_retrieval.keystone_grounding import finish_memory_read

    a, b = connect("a", "ops"), connect("b", "ops")
    for writer, subject, text in [
        (a, "备件", "备件保存在山前站。"),
        (b, "顶灯", "顶灯交接在香樟街。"),
        (a, "顶灯", "顶灯更正为海棠桥。"),
        (b, "顶灯", "签收地点改为秋月亭。"),
        (a, "备件", "备件改到湖心港。"),
    ]:
        call(writer, "topic_note", topic="夜班", source=subject, text=text)
    assert a["topic_recall"].read_only
    for version, expected, mid in [("current", "秋月亭", 4), ("earliest", "香樟街", 2)]:
        args = {"query": "海棠桥", "version": version}
        result = call(a, "topic_recall", **args)
        assert result["status"] == "found" and expected in result["content"]
        assert result["message_id"] == mid and result["topic_revision"] == 5
        event = {"name": "topic_recall", "args": args, "result": result, "ok": True}
        assert finish_memory_read(expected, [event]) == expected
        wrong = {**event, "args": {**args, "version": "other"}}
        assert finish_memory_read(expected, [wrong]) != expected
        truncated = {**event, "result": {**result, "content": expected}}
        assert finish_memory_read(expected, [truncated]) != expected
    assert not a["topic_recall"].handler({"query": "顶灯", "version": "other"}, None).ok
    assert not a["topic_recall"].handler({"query": "顶灯", "library": "private"}, None).ok
    assert call(connect("c", "lab"), "topic_recall", query="顶灯")["status"] == "missing"


def test_recall_rechecks_topic_revision_and_never_guesses_a_scope(connect, monkeypatch):
    from hierarchical_retrieval.core.topic_workspace import TopicWorkspaceStore

    reader = connect("reader", "ops", "lab")
    writer = connect("writer", "ops", "lab")
    for library, item in (("ops", "顶灯"), ("lab", "管钳")):
        call(writer, "topic_note", library=library, topic="夜班", text=item + "在雁塔交接。", source=item)
    assert call(reader, "topic_recall", query="雁塔")["status"] == "clarify"
    original = TopicWorkspaceStore.source_message

    def racing_read(store, *args, **kwargs):
        call(writer, "topic_note", library="ops", topic="夜班", text="顶灯改在长街交接。", source="顶灯")
        return original(store, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(TopicWorkspaceStore, "source_message", racing_read)
        racing = call(reader, "topic_recall", query="雁塔", clue="顶灯")
    assert racing["status"] == "retry" and "content" not in racing
    fresh = call(reader, "topic_recall", query="雁塔", clue="顶灯")
    assert fresh["content"] == "顶灯改在长街交接。" and fresh["library"] == "ops"


def test_recall_preserves_paging_and_unnamed_record_boundaries(connect):
    reader = connect("reader", "ops")
    note(reader, "ops", "铜铃交给路遥。")
    note(reader, "ops", "木箱送到平安街。")
    unnamed = call(reader, "topic_recall", query="铜铃")
    assert unnamed["status"] == "located" and unnamed["message_id"] == 1
    assert "content" not in unnamed
    call(reader, "topic_note", topic="交接", source="门卡", text="门卡留在北楼。")
    call(reader, "topic_note", topic="交接", source="门卡", text="核验记录。" * 400 + "更正为南楼。")
    long = call(reader, "topic_recall", query="北楼")
    assert long["status"] == "located" and long["next_tool"] == "topic_source"
    assert long["message_id"] == 4 and "content" not in long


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
