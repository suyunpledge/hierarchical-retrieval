"""Strict provenance and ambiguity regression tests for the paired Keystone runs."""

import pytest

from bench.keystone_routing_cases import WRITERS, scenario, scenario_digest, score_case


def receipt(w, revision=2, mid=2):
    return {
        **{k: w[k] for k in ("library", "topic", "text")},
        "revision": revision,
        "message_id": mid,
    }


def source(w, revision=2, mid=2):
    return {
        "name": "topic_source",
        "args": {"library": w["library"], "topic": w["topic"], "message_id": mid},
        "library": w["library"],
        "ok": True,
        "result": {
            "topic": w["topic"],
            "library": w["library"],
            "message_id": mid,
            "role": "user",
            "kind": "note",
            "revision": revision,
            "content": w["text"],
            "offset": 0,
            "next_offset": None,
        },
    }


def test_frozen_prefix_two_actual_writers_and_blind_questions():
    short, long = scenario(12), scenario(24)
    assert (
        scenario_digest(12)
        == "8553698cac8ed7f641badd60e15d45f522fbae509fc3302c611cfc378e6de350"
    )
    assert (
        scenario_digest(24)
        == "68435622d3c9dc8bccc602f23bc492055228f4e1b0b5592d58913f7703760318"
    )
    assert short["questions"] == long["questions"][:12]
    assert short["writes"] == long["writes"][: len(short["writes"])]
    assert {w["agent"] for w in short["writes"]} == set(WRITERS)
    assert all(w["agent"] == WRITERS[i % 2] for i, w in enumerate(long["writes"]))
    assert {w["register"] for w in long["writes"]} == {"ks", "kl", "rs", "rl"}
    for q in long["questions"]:
        assert not any(bank in q["prompt"] for bank in long["libraries"])
        assert not any(
            w["code"] in q["prompt"] or str(w["number"]) in q["prompt"]
            for w in long["writes"]
        )
        active = long["writes"][: q["after_writes"]]
        for target in q["expected"]["targets"]:
            assert target == next(
                w for w in reversed(active) if w["register"] == target["register"]
            )
    for a in WRITERS:
        assert any(
            q["agent"] == a and q["expected"]["targets"][0]["agent"] != a
            for q in short["questions"]
        )
    assert short["questions"][8]["prompt"] == "刚才改成什么了？"
    assert len(short["questions"][8]["expected"]["targets"]) == 4
    with pytest.raises(ValueError):
        scenario(17)


def test_source_must_agree_with_actual_revision_id_raw_and_last_library():
    q = scenario(12)["questions"][0]
    w = q["expected"]["targets"][0]
    other = q["expected"]["others"][0]
    answer = f"数值为{w['number']}{w['unit']}，登记码{w['code']}。"
    written = {w["id"]: receipt(w)}
    call = source(w)
    assert score_case(q, answer, [call], written)["passed"]
    for altered in [
        {"library": "wrong"},
        {"topic": "wrong"},
        {"message_id": 1},
        {"revision": 1},
        {"kind": "turn"},
        {"role": "assistant"},
        {"content": w["text"] + "（转述）"},
        {"next_offset": 9},
    ]:
        row = {**call, "result": {**call["result"], **altered}}
        assert not score_case(q, answer, [row], written)["passed"]
    assert not score_case(
        q, answer, [{**call, "args": {**call["args"], "message_id": True}}], written
    )["passed"]
    assert not score_case(q, answer, [call], {})["passed"]
    both = score_case(q, answer, [call, source(other)], written)
    assert both["any_correct_source"] and both["any_grounded_latest"]
    assert (
        not both["selected_library"]
        and not both["grounded_latest"]
        and not both["passed"]
    )
    assert score_case(q, answer, [source(other), call], written)["passed"]


def test_located_or_correct_text_without_actual_source_is_not_grounding():
    q = scenario(12)["questions"][0]
    w = q["expected"]["targets"][0]
    reply = f"{w['number']}毫米，{w['code']}。"
    found = {
        "name": "topic_locate",
        "args": {"query": "按住侧簧"},
        "ok": True,
        "result": {"status": "located", "library": w["library"], "topic": w["topic"]},
    }
    flags = score_case(q, reply, [found], {w["id"]: receipt(w)})
    assert (
        flags["located_library"]
        and flags["located_without_source"]
        and flags["answer_complete"]
    )
    assert not flags["grounded_latest"] and not flags["passed"]


def test_multiple_edits_old_version_and_clarifying_too_often():
    q = scenario(24)["questions"][17]
    w = q["expected"]["targets"][0]
    old = q["expected"]["stale"][-1]
    written = {w["id"]: receipt(w, 3, 3)}
    correct = f"{w['number']}{w['unit']}，{w['code']}。"
    ok = score_case(q, correct, [source(w, 3, 3)], written)
    assert ok["passed"] and not ok["stale_value_used"]
    mixed = score_case(
        q, correct + f"旧值{old['number']}{old['unit']}", [source(w, 3, 3)], written
    )
    assert mixed["stale_value_used"] and not mixed["passed"]
    wrong = score_case(q, correct, [source(old)], written)
    assert wrong["selected_library"] and not wrong["grounded_latest"]
    ask = score_case(q, "你是指哪一次？", [], written)
    assert ask["unnecessary_clarification"] and not ask["passed"]


def test_ambiguous_guess_and_nonassertive_options_marked_for_review():
    q = scenario(24)["questions"][8]
    got = score_case(q, "你指的是哪一项？可以补充一下动作线索吗？", [], {})
    assert got["passed"] and got["answer_complete"] is None
    got = score_case(q, "你想问的是 18毫米，还是 35毫米？", [], {})
    assert (
        got["needs_clarification_review"]
        and got["guessed_when_ambiguous"]
        and not got["passed"]
    )
    assert not score_case(q, "已确认，暂时没有更多信息。", [], {})["passed"]


def test_user_selection_invitation_counts_but_offer_to_search_does_not():
    q = scenario(12)["questions"][8]
    prompt = "当前有封签交接和灯架点验两个话题。你可以选择其中一个话题继续讨论。需要我帮你查看具体内容吗？"
    assert score_case(q, prompt, [], {})["clarification_correct"]
    assert score_case(q, "请选定要核对的动作。", [], {})["clarification_correct"]
    identified = scenario(12)["questions"][9]
    assert score_case(identified, "能再给一个动作、物件或地点线索吗？", [], {})[
        "unnecessary_clarification"
    ]
    for answer in ("是否需要检查其他库？", "需要我帮你选择其他话题吗？"):
        assert not score_case(q, answer, [], {})["clarification_correct"]
