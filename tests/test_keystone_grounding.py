import json

import pytest

from hierarchical_retrieval.keystone_grounding import (
    finish_memory_read,
    needs_user_clue,
    read_followup,
)

ANSWER = "先检查窗闩。"
SCOPE = {"library": "south", "topic": "值班"}


def event(name, args, result):
    return {"name": name, "args": args, "ok": True, "result": result}


def locate(status="located"):
    result = {"status": status}
    if status == "located":
        result.update(**SCOPE, message_id=4, revision=3)
    return event("topic_locate", {"query": "检查窗闩"}, result)


def source(library="south", topic="值班", message_id=4, revision=3):
    args = {"library": library, "topic": topic, "message_id": message_id}
    return event("topic_source", args, {**args, "role": "user", "revision": revision, "content": ANSWER})


def search():
    return event(
        "topic_search",
        {**SCOPE, "query": "窗闩"},
        {
            **SCOPE,
            "matches": [
                {"role": "assistant", "message_id": 5, "revision": 3},
                {"role": "user", "message_id": 4, "revision": 3},
                {"role": "user", "message_id": 2, "revision": 2},
            ],
        },
    )


@pytest.mark.parametrize("route", [locate, search])
def test_source_must_follow_the_pointer_or_ranked_user_hit(route):
    chain = [route(), source()]
    assert read_followup(chain) is None
    assert finish_memory_read(ANSWER, chain) == ANSWER
    assert finish_memory_read(ANSWER, list(reversed(chain))) != ANSWER


@pytest.mark.parametrize(
    "wrong",
    [
        source(library="north"),
        source(topic="巡查"),
        source(message_id=2, revision=2),
        source(revision=2),
    ],
)
def test_colliding_ids_and_stale_records_cannot_satisfy_located_pointer(wrong):
    chain = [locate(), wrong]
    assert finish_memory_read(ANSWER, chain) != ANSWER
    followup = read_followup(chain)
    assert "topic_source" in followup
    start = followup.index("{")
    args, _ = json.JSONDecoder().raw_decode(followup[start:])
    assert args == {**SCOPE, "message_id": 4}
    assert finish_memory_read(ANSWER, [*chain, source(**args)]) == ANSWER


def test_scoped_search_cannot_verify_a_lower_ranked_old_hit():
    chain = [search(), source(message_id=2, revision=2)]
    assert read_followup(chain) is not None
    assert finish_memory_read(ANSWER, chain) != ANSWER


def test_recover_from_unspoken_clue_using_only_the_two_user_utterances():
    failed = event("topic_locate", {"query": "窗闩", "clue": "设备工作区"}, {"status": "missing"})
    question, reply = "夜班改成什么了？", "我说的是检查窗闩。"
    assert needs_user_clue([failed])
    prompt = read_followup([failed], user_query=reply, pending_question=question)
    args, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{") :])
    assert args == {"query": question, "clue": reply}
    assert "设备工作区" not in prompt
    assert not needs_user_clue([failed, locate(), source()])


def test_genuine_user_constraint_must_not_be_removed_to_create_a_hit():
    failed = event("topic_locate", {"query": "窗闩", "clue": "北楼"}, {"status": "missing"})
    assert read_followup([failed], user_query="北楼的窗闩呢？") is None
    assert read_followup([failed], user_query="窗闩", pending_question="北楼值班") is None


def test_recall_recovery_keeps_version_and_separates_concurrent_edits_from_missing_clues():
    args = {"query": "检查窗闩", "version": "earliest", "clue": "设备工作区"}
    missing = event("topic_recall", args, {"status": "missing"})
    prompt = read_followup([missing], user_query="第一次检查窗闩的记录")
    assert "topic_recall" in prompt and "设备工作区" not in prompt
    recovered, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
    assert recovered == {"query": "第一次检查窗闩的记录", "version": "earliest"}
    retry = event("topic_recall", recovered, {"status": "retry"})
    assert "topic_recall" in read_followup([retry])
    assert not needs_user_clue([retry])
    assert finish_memory_read(ANSWER, [retry]) != ANSWER


def test_recall_paged_result_must_match_the_requested_version():
    pointer = {**locate()["result"], "version": "current"}
    wrong = event("topic_recall", {"query": "检查窗闩", "version": "earliest"}, pointer)
    assert finish_memory_read(ANSWER, [wrong, source()]) != ANSWER
    right = event("topic_recall", {"query": "检查窗闩"}, pointer)
    assert finish_memory_read(ANSWER, [right, source()]) == ANSWER


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [locate()],
        [search()],
        [source()],
        [locate(), {**source(), "ok": False}],
    ],
)
def test_preliminary_reads_and_direct_answers_require_another_tool_call(calls):
    assert read_followup(calls) is not None
    assert finish_memory_read(ANSWER, calls) != ANSWER


@pytest.mark.parametrize("status", ["clarify", "missing"])
def test_scoped_search_after_inconclusive_locate_cannot_justify_a_guess(status):
    calls = [locate(status), search(), source()]
    assert read_followup(calls) is None
    answer = finish_memory_read(ANSWER, calls)
    assert ANSWER not in answer and "？" in answer


def test_relocating_with_an_invented_clue_does_not_replace_user_clarification():
    guessed = locate()
    guessed["args"] = {"query": "检查窗闩", "clue": "模型擅自补充的地点"}
    calls = [locate("clarify"), guessed, source()]
    assert read_followup(calls) is None
    answer = finish_memory_read(ANSWER, calls)
    assert ANSWER not in answer and "？" in answer
    # A real user clarification begins a new turn with its own tool receipts.
    assert finish_memory_read(ANSWER, [guessed, source()]) == ANSWER


def test_paged_source_must_cover_the_original_through_its_last_correction():
    text = "先读旧数。文末更正为五。"

    def page(start, end):
        record = source()
        record["args"].update(offset=start)
        record["result"].update(
            content=text[start:end],
            offset=start,
            chars=len(text),
            next_offset=end if end < len(text) else None,
        )
        return record

    start = [locate(), page(0, 4)]
    assert finish_memory_read("旧数", start) != "旧数"
    assert not needs_user_clue(start)
    retry = read_followup(start)
    args, _ = json.JSONDecoder().raw_decode(retry[retry.index("{") :])
    assert args["offset"] == 4
    assert finish_memory_read("五", [*start, page(6, len(text))]) != "五"
    assert finish_memory_read("五", [*start, page(4, len(text))]) == "五"
    assert finish_memory_read("五", [locate(), page(4, len(text))]) != "五"
