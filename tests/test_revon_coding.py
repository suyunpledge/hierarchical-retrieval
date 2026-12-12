import copy
import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("revon.loop")

from revon.compaction import ContextBudget
from revon.context_transaction import compact_transaction, valid_tool_pairs
from revon.loop import Agent
from revon.policy import ToolEffect
from revon.tools import ToolRegistry

from bench import revon_coding
from bench.revon_coding import Project
from bench.revon_workload import HOLDOUT, MODULES, cases, decision, run_tests, scenario
from hierarchical_retrieval.keystone_prefix import enable_memory_prefix
from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.revon_coding import RULES, enable_coding_memory, project_coding


def test_real_registry_and_legacy_registry_can_coexist(tmp_path):
    class Local(ToolRegistry):
        pass

    revon = Local()
    register_memory_tools(revon, tmp_path, "parcel", library="ops", agent_id="A")
    assert revon.effect("topic_recall") is ToolEffect.READ
    assert revon.effect("topic_note") is ToolEffect.WRITE
    tools = {s.name: s for s in revon.visible()}
    assert (
        tools["topic_note"].handler({"topic": "配送", "text": "包裹运费为四元。", "source": "包裹"}, None).ok
    )
    reader = ToolRegistry()
    register_memory_tools(reader, tmp_path, "parcel", library="ops", agent_id="B")
    read = next(s for s in reader.visible() if s.name == "topic_recall")
    assert json.loads(read.handler({"query": "包裹"}, None).content)["content"] == "包裹运费为四元。"


def test_activating_coding_never_replaces_a_custom_policy_or_repeats_host_rules():
    agent = Agent.__new__(Agent)
    agent.extra_system = "保留宿主指令"
    agent.compactor = ContextBudget()
    enable_coding_memory(agent)
    enable_coding_memory(agent)
    assert agent.extra_system == "保留宿主指令\n\n" + RULES
    assert agent.compactor.coding
    with pytest.raises(TypeError):
        enable_coding_memory(SimpleNamespace())
    agent.compactor = object()
    with pytest.raises(TypeError):
        enable_coding_memory(agent)


def msg(role, text):
    return {"role": role, "content": text}


def group(key, tool, args, text):
    call = {"id": key, "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)}}
    return [dict(msg("assistant", ""), tool_calls=[call]), dict(msg("tool", text), tool_call_id=key)]


def history():
    head = [msg("system", "agent"), msg("user", "规则")]
    scope = {"library": "ops", "topic": "配送", "source": "交接"}
    saved = group(
        "a",
        "topic_note",
        {"topic": "配送", "source": "交接", "text": "开场登记"},
        json.dumps(dict(scope, revision=1)),
    )
    opening = [msg("user", "写入交接"), *saved, msg("assistant", "已存")]
    record = dict(
        scope,
        status="found",
        kind="note",
        role="user",
        version="current",
        message_id=2,
        revision=2,
        topic_revision=2,
        content="过期数据",
        chars=4,
    )
    past = [
        msg("user", "上一次配置"),
        *group("b", "read_file", {"path": "a.py"}, "old code " * 200),
        *group("c", "topic_recall", {"query": "交接"}, json.dumps(record, ensure_ascii=False)),
        *group("d", "run_tests", {}, "[error] old check failed"),
        msg("assistant", "旧说明"),
    ]
    latest = [msg("user", "本轮任务"), *group("e", "read_file", {"path": "a.py"}, "fresh evidence")]
    return head, opening, past, latest


def test_only_the_excerpt_loses_old_current_values_archive_and_active_are_exact(tmp_path):
    head, opening, past, active = history()
    full = head + opening + past + active
    prior = copy.deepcopy(full)
    agent = Agent.__new__(Agent)
    agent.extra_system = ""
    agent.compactor = ContextBudget()
    enable_coding_memory(agent)
    result, audit = compact_transaction(
        full,
        agent.compactor,
        directory=tmp_path,
        max_chars=1220,
        prefix_messages=head,
        pinned_contents=("规则", "本轮任务"),
        sent_messages=len(full) - 2,
        validate=lambda m: agent.compactor.size(m) <= 1220,
    )
    assert audit["committed"] and prior == full and valid_tool_pairs(result)
    assert result[:6] == head + opening and result[-len(active) :] == active
    assert "过期数据" not in str(result) and "archived_source" in str(result)
    assert "old check failed" in str(result)
    archived = json.loads(next(tmp_path.glob("*.json")).read_text("utf8"))
    assert "过期数据" in str(archived["messages"])


def test_revon_preserves_native_limits_and_unrelated_tasks():
    head, opening, past, active = history()
    guard = ContextBudget()
    agent = SimpleNamespace(compactor=guard)
    enable_memory_prefix(agent)
    source = head + opening + past + active
    assert not project_coding(guard, source, head, {"本轮任务"}, 1220, 0, valid_tool_pairs)
    assert not project_coding(guard, source, head, {"本轮任务"}, 12, 99, valid_tool_pairs)
    options = {
        "max_chars": 1200,
        "prefix_messages": head,
        "pinned_contents": ("规则", "本轮任务"),
        "sent_messages": 11,
        "layout_fits": lambda _: False,
    }
    agent.compactor.coding = True
    assert agent.compactor.compact(source, **options) == guard.compact(source, **options)
    options["layout_fits"] = lambda candidate: opening[1] not in candidate
    compacted = agent.compactor.compact(source, **options)
    assert compacted[-len(active) :] == active and opening[1] not in compacted
    assert "archived_source" in str(compacted) and "过期数据" not in str(compacted)
    past[1]["tool_calls"][0]["function"]["name"] = "external_action"
    assert not project_coding(guard, source, head, {"本轮任务"}, 1220, 99, valid_tool_pairs)


def test_streak_reminder_inside_completed_tool_turn_is_not_the_next_task():
    head, opening, past, active = history()
    reminder = (
        "<system-reminder>\n工具 topic_recall 在最近 8 次调用里占了 6 次："
        "检查已有结果是否足以作答，或是否还有新的输入需要处理。\n</system-reminder>"
    )
    past.insert(-1, msg("user", reminder))
    messages = head + opening + past + active

    def compact(*pins):
        return project_coding(
            ContextBudget(), messages, head, {"本轮任务", *pins}, 1220, 99, valid_tool_pairs
        )

    candidate = compact()
    assert candidate[-len(active) :] == active and "过期数据" not in str(candidate)
    assert not compact(reminder)
    past[-2]["content"] = "<system-reminder>\n用户追加约束\n</system-reminder>"
    assert not compact()


@pytest.mark.parametrize("versions", [("earliest", "current"), ("current", "earliest")])
def test_live_batch_in_either_order_prevents_anchoring_obsolete_registration(versions):
    head, opening, past, active = history()
    record = json.loads(past[4]["content"])
    calls, receipts = [], []
    for version in versions:
        old = version == "earliest"
        data = {
            **record,
            "version": version,
            "revision": 1 if old else 3,
            "topic_revision": 3,
            "message_id": 1 if old else 3,
            "content": "最早版本" if old else "最新版本",
        }
        request, result = group(
            version,
            "topic_recall",
            {"query": "交接", "version": version},
            json.dumps(data, ensure_ascii=False),
        )
        calls.extend(request["tool_calls"])
        receipts.append(result)
    active = active + [dict(msg("assistant", ""), tool_calls=calls), *receipts]
    result = project_coding(
        ContextBudget(), head + opening + past + active, head, {"本轮任务"}, 2250, 20, valid_tool_pairs
    )
    assert result and result[-len(active) :] == active
    assert "开场登记" not in str(result)
    assert all(x in str(result) for x in ("最早版本", "最新版本"))


def test_test_visibility_follows_ticket_release(tmp_path):
    project = Project(tmp_path / "repo")
    base = {"module": "freight", "kind": "implement", "phase": 0}
    task = {"module": "freight", "suite": "all"}
    assert not project.test(task, None).ok
    project.release(base)
    project.test(task, None)
    assert project.runs[-1]["suite"] == "base" and project.runs[-1]["count"] == 14
    project.release({**base, "kind": "feature"})
    project.test(task, None)
    assert project.runs[-1]["suite"] == "all" and project.runs[-1]["count"] > 14
    project.release({**base, "phase": 1})
    assert project.features["freight"] == 0 and project.base["freight"] == 1
    assert not project.test({"module": "../outside"}, None).ok
    bad = project.workspace / "freight.py"
    bad.write_text("import math\n", encoding="utf8")
    rejected = run_tests(project.workspace, "freight", 1)
    assert not rejected["ok"] and rejected["count"] == 0


def test_both_agents_receive_the_other_writers_rules_in_each_cycle():
    steps = list(scenario())
    assert len(steps) == 32
    for start in range(0, len(steps), 8):
        chunk = steps[start : start + 8]
        for module in MODULES:
            note, base, feature, audit = [s for s in chunk if s["module"] == module]
            assert note["actor"] != base["actor"] == audit["actor"] != feature["actor"]
            text = decision(module, note["phase"])
            assert note["prompt"].endswith(text)
            assert all(text not in s["prompt"] for s in (base, feature, audit))


def test_extended_project_is_fresh_and_alternates_integration_semantics(tmp_path):
    project = Project(tmp_path / "repo", extended=True)
    assert list(project.hashes()) == ["CONTRACT.md"]
    steps = list(scenario(True))
    assert len(steps) == 48 and steps[0]["phase"] == HOLDOUT
    assert all("更正，" not in s["prompt"] for s in steps[:2])
    assert "先列现行" in steps[-1]["prompt"] and "最早" in steps[-1]["prompt"]
    assert not any(s["prompt"] == steps[0]["prompt"] for s in scenario())

    def expect(module, phase, method, args, feature_phase=None):
        return next(
            cost
            for name, call, cost in cases(module, phase, True, False, feature_phase)
            if name == method and call == args
        )

    assert expect("freight", 4, "batch", (6, 1, False)) == 6 * (355 - 22)
    assert expect("freight", 5, "batch", (6, 1, False)) == 6 * 545 - 55
    assert expect("freight", 5, "batch", (6, 1, False), 4) == 6 * (545 - 22)
    assert expect("stock", 5, "forecast", (0, 3, 24, 0)) == 0
    assert expect("stock", 5, "forecast", (0, 3, 24, 0), 4) == 44


def test_miss_guidance_only_changes_empty_lookups(tmp_path):
    def tools(hint):
        registry = ToolRegistry()
        register_memory_tools(registry, tmp_path, "sample", library="ops", guide_misses=hint)
        return {t.name: t for t in registry.visible()}

    default, guided = tools(False), tools(True)
    assert list(default) == list(guided)
    default["topic_note"].handler({"topic": "部署", "source": "服务地址", "text": "部署在玉河路"}, None)
    for name in ("topic_recall", "topic_locate"):
        for query, missing in (("部署在玉河路", False), ("批量优惠", True)):
            old, new = [
                json.loads(t[name].handler({"query": query}, None).content) for t in (default, guided)
            ]
            assert (new["status"] == "missing") == missing
            assert ("next_step" in new) == missing
            new.pop("next_step", None)
            assert old == new


def test_paired_runs_balance_order_and_restore_host_paths(tmp_path, monkeypatch):
    journal = []

    class FakeWorker:
        def __init__(self, root, project, name, client, key, options):
            self.options, self.name = options, name
            revon_coding._scope(root / name)

        def run(self, task, project):
            journal.append((self.options.tag, self.name, self.options.context_chars))
            return {"checks": {"ok": True}, "requests": [{"cached": 5, "input": 10, "full": True}]}

    monkeypatch.setattr(revon_coding, "Worker", FakeWorker)
    monkeypatch.setenv("REVON_HOME", "previous")
    monkeypatch.delenv("KEYSTONE_HOME", raising=False)
    args = SimpleNamespace(
        root=tmp_path / "X",
        paired=tmp_path / "Y",
        tag="X",
        strategy="coding",
        context_chars=6000,
        paired_budget=4000,
        extended=False,
        turns=4,
    )
    revon_coding.run(args, "mock")
    assert "".join(t for t, _, _ in journal) == "XYYXYXXY"
    assert "".join(a for _, a, _ in journal) == "AABBAABB"
    assert all(chars == (6000 if tag == "X" else 4000) for tag, _, chars in journal)
    assert os.environ["REVON_HOME"] == "previous" and "KEYSTONE_HOME" not in os.environ
    with pytest.raises(ValueError, match="fresh"):
        revon_coding.run(args, "mock")
    assert len(journal) == 8
