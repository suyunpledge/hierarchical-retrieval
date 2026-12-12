"""Regression checks for shared-memory history replacement in a real Keystone transaction."""

import copy
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("keystone.loop")
from keystone.compaction import ContextBudget
from keystone.context_transaction import compact_transaction, valid_tool_pairs

from hierarchical_retrieval.keystone_prefix import (
    align_keystone_identity,
    enable_memory_prefix,
)

HEAD = [{"role": "system", "content": "Work on the handover."}, {"role": "user", "content": "核对版本"}]


def user(text):
    return {"role": "user", "content": text}


def answer(text):
    return {"role": "assistant", "content": text}


def exchange(n, text, *, write=False, source="晚樱样机", topic="厂区", library="ops", version="current"):
    name = "topic_note" if write else "topic_recall"
    args = (
        {"topic": topic, "source": source, "text": text} if write else {"query": source, "version": version}
    )
    call = {
        "id": f"c{n}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }
    result = {"library": library, "topic": topic, "source": source, "revision": n}
    if not write:
        result.update(
            status="found",
            role="user",
            kind="note",
            version=version,
            message_id=n,
            topic_revision=n,
            content=text,
            chars=len(text),
        )
    return [
        user(f"登记 {text}" if write else f"核对 {source} 的{version}版本，第{n}次提问"),
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)},
        answer("已存" if write else text),
    ]


@pytest.fixture
def budget():
    agent = SimpleNamespace(compactor=ContextBudget(max_chars=4000))
    enable_memory_prefix(agent)
    original = agent.compactor
    enable_memory_prefix(agent)
    assert agent.compactor is original
    return agent.compactor


def compact(tmp_path, budget, messages, active, *, limit, extra_pins=()):
    previous = copy.deepcopy(messages)
    result, audit = compact_transaction(
        messages,
        budget,
        directory=tmp_path,
        max_chars=limit,
        pinned_contents=(HEAD[1]["content"], active[0]["content"], *extra_pins),
        prefix_messages=HEAD,
    )
    assert previous == messages
    assert audit["committed"] and audit["before"] > audit["after"]
    assert budget.size(result) <= limit and valid_tool_pairs(result)
    assert result[: len(HEAD)] == HEAD and result[-len(active) :] == active
    return result


def test_keeps_write_prefix_and_drops_wrong_current_from_compaction_summary(tmp_path, budget):
    opening = exchange(1, "配件在桃园站", write=True, source="配件")
    old = exchange(5, "兰亭阁|TW-823")
    unrelated = exchange(6, "紫藤在双鹭楼", write=True, source="紫藤")
    active = exchange(7, "金砂桥|GS-940")[:-1]
    messages = HEAD + opening + old + unrelated + active
    limit = budget.size(HEAD + opening + unrelated + active) + 60
    result = compact(tmp_path, budget, messages, active, limit=limit)
    assert result[:6] == HEAD + opening
    assert "兰亭阁" not in str(result) and "TW-823" not in str(result)
    assert all("GS-940" not in m["content"] for m in result if m["role"] == "user")
    assert "TW-823" in next(tmp_path.glob("*.json")).read_text("utf8")


def test_multiple_compactions_keep_an_intact_prefix_and_never_detach_answers(tmp_path, budget):
    opening = exchange(1, "配件最早登记", write=True, source="配件")
    transcript = HEAD + opening
    stable = None
    for n in range(2, 32, 3):
        a = exchange(n, f"old-{n}", source=f"仪表{n}")
        b = exchange(n + 1, f"next-{n}", source=f"设备{n}")
        active = exchange(n + 2, f"live-{n}", source=f"货物{n}")[:-1]
        messages = transcript + a + b + active
        # Only the opening and active exchange fit, not a detached previous answer.
        limit = budget.size(HEAD + opening + active) + 170
        result = compact(tmp_path, budget, messages, active, limit=limit)
        assert result[:6] == HEAD + opening
        assert f"next-{n}" not in str(result)
        if stable is None:
            stable = result[: -len(active)]
        assert result[: -len(active)] == stable
        transcript = result + [answer(f"live-{n}")]


def test_before_tool_selection_keeps_last_exchange_and_clarification(tmp_path, budget):
    opening = exchange(1, "配件在桃园站", write=True, source="配件")
    past = exchange(2, "早已读完的原话")
    clarify = [user("刚才那个呢？"), answer("请补充线索")]
    recent = exchange(3, "北岸|A-33")
    active = [user("沿用刚才那个版本。")]
    limit = budget.size(HEAD + clarify + recent + active) + 90
    messages = HEAD + opening + past + clarify + recent + active
    result = compact(tmp_path, budget, messages, active, limit=limit)
    assert result[-7:] == clarify + recent + active


def test_preserves_unrelated_opening_through_first_eviction(tmp_path, budget):
    initial = [user("Keep dates in UTC"), answer("Acknowledged.")]
    other = exchange(1, "本地文档回执")
    other[1]["tool_calls"][0]["function"]["name"] = "read_file"
    stable = HEAD + initial + other
    active = exchange(7, "本轮决定")[:-1]
    messages = stable + exchange(2, "过期记录") + exchange(5, "更正") + active
    result = compact(tmp_path, budget, messages, active, limit=budget.size(stable + active) + 70)
    assert result[:len(stable)] == stable


@pytest.mark.parametrize("kind", ["foreign", "unnamed", "failed", "partial", "pinned", "retained"])
def test_never_treats_non_retrievable_turn_as_replaceable(tmp_path, budget, kind):
    keep = exchange(1, "必须保留")
    payload = json.loads(keep[2]["content"])
    pins = ()
    if kind == "foreign":
        keep[1]["tool_calls"][0]["function"]["name"] = "write_file"
    elif kind == "unnamed":
        payload["source"] = ""
    elif kind == "failed":
        payload["status"] = "missing"
    elif kind == "partial":
        payload["chars"] += 1
    elif kind == "pinned":
        pins = (keep[0]["content"],)
    elif kind == "retained":
        payload["_retained"] = {"id": "a_" + "1" * 64}
    keep[2]["content"] = json.dumps(payload, ensure_ascii=False)
    active = exchange(5, "新的证据")[:-1]
    messages = HEAD + keep + exchange(2, "可以回查") + exchange(3, "允许归档") + active
    limit = budget.size(HEAD + keep + active) + 80
    result = compact(tmp_path, budget, messages, active, limit=limit, extra_pins=pins)
    assert all(m in result for m in keep)


def test_native_compaction_unchanged_when_no_hr_history_or_custom_summary(budget):
    ordinary = HEAD + [m for n in range(16) for m in (user(str(n)), answer(str(n) * 50))]
    for summariser in (None, lambda messages: "自定义摘要"):
        opts = {"max_chars": 500, "prefix_messages": HEAD, "pinned_contents": ("15",)}
        assert budget.compact(ordinary, summariser, **opts) == ContextBudget().compact(
            ordinary, summariser, **opts
        )
    with pytest.raises(TypeError):
        enable_memory_prefix(SimpleNamespace(compactor=object()))


def test_copying_and_tightening_the_host_budget_does_not_touch_other_sessions(budget):
    second = copy.deepcopy(budget)
    second.max_chars = 300
    second.keep_tail = 9
    assert second.should_compact([user("a" * 301)])
    assert not budget.should_compact([user("a" * 301)])
    assert second.native.keep_tail == 9 and budget.keep_tail == 6


def test_repeated_pinned_question_does_not_pin_its_old_answer(tmp_path, budget):
    active = exchange(7, "金砂桥")[:-1]
    old = exchange(5, "兰亭阁")
    old[0] = active[0]
    messages = HEAD + exchange(2, "不用重复") + old + active
    result = compact(tmp_path, budget, messages, active, limit=budget.size(HEAD + active + [old[0]]) + 80)
    assert result.count(active[0]) == 2
    assert "兰亭阁" not in str(result)


def test_later_write_invalidates_an_old_current_receipt_before_tool_selection(tmp_path, budget):
    old = exchange(5, "过期的决定")
    write = exchange(6, "当前决定", write=True)
    active = [user("刚才给谁了？")]
    messages = HEAD + exchange(1, "其他决定", source="旁支") + old + write + active
    result = compact(tmp_path, budget, messages, active, limit=budget.size(HEAD + old + write + active) + 50)
    assert "过期的决定" not in str(result)
    assert result[-5:] == write + active


@pytest.mark.parametrize("field", ["library", "topic", "source"])
def test_same_revision_number_across_scopes_is_not_an_implicit_link(tmp_path, budget, field):
    recent = exchange(5, "另一记录", **{field: "不同范围"})
    active = exchange(7, "本次记录")[:-1]
    messages = HEAD + exchange(3, "归档记录") + recent + active
    result = compact(tmp_path, budget, messages, active, limit=budget.size(HEAD + recent + active) + 50)
    assert result[-7:] == recent + active


def test_native_batch_and_concurrent_revision_stay_atomic(tmp_path, budget):
    first = exchange(7, "新决定")
    second = exchange(9, "另一项", source="明细")
    active = first[:3] + [second[2]]
    active[1]["tool_calls"].extend(second[1]["tool_calls"])
    old = exchange(5, "旧决定")
    messages = HEAD + exchange(3, "旧明细", source="明细") + old + active
    result = compact(tmp_path, budget, messages, active, limit=budget.size(HEAD + active) + 60)
    assert "旧决定" not in str(result) and "旧明细" not in str(result)
    original, audit = compact_transaction(
        messages,
        budget,
        directory=tmp_path,
        max_chars=1000,
        prefix_messages=HEAD,
        pinned_contents=(active[0]["content"],),
        cancelled=lambda: True,
    )
    assert original == messages and audit["reason"] == "cancelled"


def test_system_alignment_preserves_every_instruction_and_only_moves_default_identity():
    rules = "Operating rules:\n1. Read first.\n\nPermission limits still apply."
    identity = "You are Alpha, a local agent. Use the workspace specified in the run environment."
    source = identity + "\n\n" + rules
    assert align_keystone_identity(source, "Alpha") == rules + "\n\n" + identity
    assert align_keystone_identity(source, "Beta") == source
    assert align_keystone_identity("Custom " + source, "Alpha") == "Custom " + source
    custom = identity + "\n\nUser-defined policies"
    assert align_keystone_identity(custom, "Alpha") == custom
