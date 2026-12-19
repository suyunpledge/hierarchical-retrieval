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


def test_fallback_restores_only_the_whole_sent_first_read_batch_without_evicting_later_evidence():
    from hierarchical_retrieval.revon_coding import recover_first_lookup

    head, opening, past, latest = history()
    query, piece = past[3:5]
    finder, location = group("path", "find_files", {"pattern": "a.py"}, "src/a.py")
    query["tool_calls"] += finder["tool_calls"]
    first = [query, piece, location]
    task = latest[0]
    tail = latest[1:]
    lost = group("middle", "read_range", {"path": "a.py"}, "code " * 2500)
    plain = [*head, msg("user", "archive"), task, *tail]
    old = [*head, *opening, task, *first, *lost, *tail]
    budget = ContextBudget()
    cap = budget.size(plain) + budget.size(first)

    def restore(messages=old, result=plain, size=cap, fits=None, sent=len(old) - 2):
        return recover_first_lookup(
            budget, messages, result, {"本轮任务"}, sent, size, valid_tool_pairs, fits
        )

    snapshot = copy.deepcopy(old)
    upgraded = restore()
    assert upgraded == plain[:-2] + first + tail and valid_tool_pairs(upgraded)
    assert restore(result=upgraded, size=cap + 4000) is upgraded
    assert restore(size=cap - 1) is plain
    assert restore(fits=lambda _: False) is plain
    assert restore(sent=len(head + opening) + 3) is plain
    assert old == snapshot
    copied = copy.deepcopy(plain)
    assert restore(result=copied) is copied
    assert restore(messages=old + group("later", "topic_note", {}, "updated")) is plain
    location["content"] = "[error] denied"
    assert restore(size=cap + 200) is plain
    location["content"] = "found"
    piece["content"] = "{}"
    assert restore() is plain


def test_last_resort_packs_only_fresh_success_excerpts_not_errors_or_prior_messages():
    from hierarchical_retrieval.revon_coding import recover_first_lookup, _pack_successes
    from revon.compaction_notes import LABEL

    head, opening, past, latest = history()
    query, proof = past[3:5]
    locate, grep = group("locate", "grep", {"root": "src"}, "src/a.py")
    query["tool_calls"].extend(locate["tool_calls"])
    task = latest[0]
    batch = [query, proof, grep]
    full = head + opening + [task, *batch, *latest[1:]]
    write = {"tool": "write_file", "target": "test.py", "output": "wrote 500 characters to test.py"}
    counts = dict(ok=True, count=19, error=[], checks=dict(ok=True, count=6, failures=0))

    def note(**values):
        test = {"tool": "run_tests", "output": json.dumps({**counts, **values})}
        return (
            "[compacted history; unverified excerpts]\n"
            + LABEL
            + json.dumps([write, test], separators=(",", ":"))
        )

    summary = note()
    packed = _pack_successes(summary)
    assert packed.count("test.py") == 1 and "tests=19 checks=6" in packed and "unverified" in packed
    budget = ContextBudget()
    old = [*head, msg("user", summary), *latest]
    expected = [*head, msg("user", packed), task, *batch, *latest[1:]]
    original = copy.deepcopy((full, old))

    def recover(messages=full, proposed=old, limit=budget.size(expected), **overrides):
        opts = dict(
            pins={task["content"]},
            sent=len(messages) - 2,
            target=limit,
            validate=valid_tool_pairs,
            pack_successes=True,
        )
        return recover_first_lookup(budget, messages, proposed, **{**opts, **overrides})

    assert recover() == expected and (full, old) == original
    assert recover(pack_successes=False) is old
    assert recover(limit=budget.size(expected) - 1) is old
    assert recover(fits=lambda _: False) is old
    assert recover(pins={task["content"], summary}) is old
    assert recover(messages=[*head, msg("user", summary), *full[len(head) :]]) is old
    prior = summary.replace("wrote 500 characters to test.py", "wrote 500 chars")
    reference = "\nRetained outputs (unverified): a_" + "d" * 64
    assert _pack_successes(prior + reference) == packed + reference
    assert _pack_successes(prior + reference + "\n[error] failed") is None
    assert _pack_successes(prior + reference[:-2]) is None
    for text in [
        note(error=["failure"]),
        note(ok=False),
        note(count=True),
        note(checks={"ok": False}),
        note(_retained="handle"),
        summary + "\nextra",
        summary.replace("test.py", "new.py", 1),
    ]:
        assert _pack_successes(text) is None
    for change in [{"name": []}, {"arguments": None}]:
        wrong = copy.deepcopy(full)
        wrong[-5]["tool_calls"][0]["function"].update(change)
        assert recover(messages=wrong) is old


def test_dropped_failure_replay_never_inserts_an_obsolete_test_after_a_later_edit():
    from bench.openclaw_feedback import recover_test_failure

    head, _, _, active = history()
    budget = ContextBudget()
    task = active[0]
    patch = group("edit", "write_file", {"path": "a.py", "content": "x"}, "wrote 1 characters to a.py")
    red = group(
        "check", "run_tests", {}, "[error] " + json.dumps(dict(ok=False, error=["a.py:3: AssertionError"]))
    )
    plain = head + active
    limit = 10000

    def replay(*intervening, include=True, **kw):
        messages = [*head, task, *patch, *red, *intervening, *active[1:]]
        opts = dict(
            pins={"本轮任务"},
            sent=len(messages) - 2,
            target=limit,
            validate=valid_tool_pairs,
            include_edit=include,
        )
        return recover_test_failure(budget, messages, plain, **{**opts, **kw})

    expected = [*head, task, *red, *active[1:]]
    assert replay(include=False) == expected
    assert replay() == [*head, task, *patch, *red, *active[1:]]
    assert replay(target=budget.size(expected)) == expected
    assert replay(fits=lambda _: False) is plain and replay(sent=1) is plain
    for name in ("edit_file", "run_check", "topic_note", "unknown"):
        assert replay(*group("later", name, {}, "ok")) is plain
    for text in ("[error] bad", "[error] {}", "denied", '[error] {"ok":false,"error":["x"],"_retained":{}}'):
        red[1]["content"] = text
        assert replay() is plain


def test_dropped_locator_preview_keeps_the_original_untrusted_handle_and_recovery_hint():
    from hierarchical_retrieval.revon_coding import recover_first_lookup
    from revon.artifacts import summary

    head, opening, past, latest = history()
    query, piece = past[3:5]
    meta = {"id": "a_" + "b" * 64, "characters": 6500}
    locator = summary(meta, "src/file.ts\n" * 600, preview=2000)
    header = summary(meta, "").strip()
    finder, location = group("path", "find_files", {"pattern": "*.ts"}, locator)
    query["tool_calls"] += finder["tool_calls"]
    first = [query, piece, location]
    task = latest[0]
    plain = [*head, msg("user", "archive"), *latest]
    old = [*head, *opening, task, *first, *latest[1:]]
    native = ContextBudget()
    cap = native.size(plain + first) - len(locator) + len(header)

    def recover():
        return recover_first_lookup(native, old, plain, {"本轮任务"}, len(old) - 2, cap, valid_tool_pairs)

    result = recover()
    assert result[-3] == {**location, "content": header}
    assert result[-4] is piece and result[-2:] == latest[1:]
    assert native.size(result) == cap and location["content"] == locator
    location["content"] = locator.replace("untrusted", "trusted")
    assert recover() is plain
    location["content"] = locator
    finder["tool_calls"][0]["function"]["name"] = "read_file"
    assert recover() is plain


def test_preserving_evidence_only_deduplicates_exact_old_write_receipts():
    from hierarchical_retrieval.revon_coding import _deduplicate_paths
    from revon.compaction_notes import LABEL

    path = "src/time/current.contract.test.ts"
    head, opening, past, active = history()
    past[1:3] = group(
        "b", "write_file", {"path": path, "content": "x" * 600}, f"wrote 600 characters to {path}"
    )
    active[1:1] = past[3:5]
    del past[3:5]
    source = head + opening + past + active
    original = copy.deepcopy(source)
    native = ContextBudget()

    def project(limit, protect=False, fits=None):
        return project_coding(
            native,
            source,
            head,
            {"本轮任务"},
            limit,
            len(source) - 2,
            valid_tool_pairs,
            protect_evidence=protect,
            layout_fits=fits,
        )

    full = project(5000)
    assert full == project(5000, True)
    budget = native.size(full) - 1
    assert project(budget) is None
    saved = project(budget, True)
    assert native.size(saved) <= budget and valid_tool_pairs(saved)
    assert saved[-len(active) :] == active and original == source
    summary = saved[-len(active) - 1]["content"]
    assert summary.count(path) == 1 and "wrote 600 chars" in summary and "old check failed" in summary
    assert project(budget, True, lambda _: False) is None
    assert project(native.size(saved) - 1, True) is None
    for output in [f"wrote 600 characters to {path} (error)", "wrote 600 characters to other.ts"]:
        line = LABEL + json.dumps(
            [dict(tool="write_file", output=output, target=path)], separators=(",", ":")
        )
        assert _deduplicate_paths(line) == line
    assert _deduplicate_paths(LABEL + "invalid") == LABEL + "invalid"


def test_packed_writes_keep_relative_targets_failures_and_artifact_handles():
    from hierarchical_retrieval.revon_coding import _deduplicate_paths
    from revon.compaction_notes import LABEL

    path = "src/time/code.ts"
    artifact = "Retained outputs (unverified): a_" + "0" * 64
    edit = dict(tool="edit_file", target=path, output=r"edited D:\work\src\time\code.ts (2 replacement(s))")
    write = dict(tool="write_file", target="case.ts", output="wrote 1088 characters to case.ts")
    failed = dict(tool="run_tests", output="[error] expected 3, got 5")

    def note(*items):
        return "\n".join(
            [
                "[compacted history; unverified excerpts]",
                LABEL + json.dumps(items, ensure_ascii=False, separators=(",", ":")),
                artifact,
            ]
        )

    original = note(write, edit, failed, edit)
    result = _deduplicate_paths(original, compact_writes=True)
    assert len(result) < len(original)
    lines = result.splitlines()
    assert lines[1].startswith("Past write targets (unverified): ")
    assert json.loads(lines[1].split(": ", 1)[1]) == [["write_file", "case.ts"], ["edit_file", path]]
    assert json.loads(lines[2][len(LABEL) :]) == [failed, edit] and lines[-1] == artifact
    assert _deduplicate_paths(note(failed, edit), compact_writes=True) == note(failed, edit)
    for output in (
        "edited other.ts (1 replacement(s))",
        "[error] " + edit["output"],
        "edited /other/../src/time/code.ts (1 replacement(s))",
        "edited …/src/time/code.ts (1 replacement(s))",
    ):
        unrecognized = note(dict(edit, output=output))
        assert _deduplicate_paths(unrecognized, compact_writes=True) == unrecognized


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


def test_registration_guard_only_omits_stale_optional_turns_on_rebuild():
    from hierarchical_retrieval.revon_budget import enable_economy

    head, opening, past, active = history()
    agent = Agent.__new__(Agent)
    agent.compactor = ContextBudget()
    agent.extra_system = ""
    revisions = {("ops", "配送", "交接"): 1}

    def guard(key, rev):
        return revisions.get(key) == rev

    enable_economy(agent, adaptive=False, recover_lookup=True, current_note=guard)
    original = head + opening + past + active[:1]
    initial = copy.deepcopy(original)

    def compact(turns):
        return agent.compactor.compact(
            turns,
            max_chars=1700,
            prefix_messages=head,
            pinned_contents=("规则", "本轮任务"),
            sent_messages=len(turns) - 1,
            layout_fits=lambda _: True,
        )

    assert compact(original)[:6] == head + opening
    revisions[("ops", "配送", "交接")] = 3
    changed = compact(original)
    assert "开场登记" not in str(changed) and original == initial
    assert valid_tool_pairs(changed) and changed[-1] is active[0] and changed[:2] == head
    assert "开场登记" not in str(compact(head + past + opening + active[:1]))
    with pytest.raises(TypeError):
        enable_coding_memory(agent, current_note=True)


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
