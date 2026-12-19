import json
from collections import Counter
from pathlib import Path

import pytest

from bench.openclaw_checks import check_sources, failure_location
from bench.openclaw_mutations import _rollback
from bench.openclaw_workload import CHANGES, DATASETS, schedule, checks
from bench.openclaw_report import MODEL, _clean, compare, fees, stats, validate


@pytest.mark.parametrize("dataset", DATASETS)
def test_tasks_switch_author_and_first_version_without_leaking_future_requirements(dataset):
    tasks = list(schedule(dataset))
    assert len(tasks) == 48
    assert all(t["actor"] == "AB"[i % 2] for i, t in enumerate(tasks))
    assert Counter(t["kind"] for t in tasks) == {"implement": 12, "test": 12, "audit": 12, "note": 12}
    for name, change in CHANGES.items():
        cells = [t for t in tasks if t["module"] == name]
        assert [t["kind"] for t in cells] == ["note", "implement", "test", "audit"] * 3
        assert cells[0]["actor"] != cells[4]["actor"] == cells[1]["actor"]
        assert cells[3]["actor"] == cells[1]["actor"]
        for t in tasks:
            if t["kind"] != "note":
                assert all(change.note(i, dataset) not in t["prompt"] for i in range(3))
        for v in range(3):
            assert list(checks(change, v, dataset, hidden=True)) != list(
                checks(change, v, dataset, hidden=False)
            )
        assert len({change.numbers(v, key) for key in DATASETS for v in range(3)}) == 3 * len(DATASETS)
        if dataset == "transfer":
            assert cells[7]["first"] != cells[11]["first"]
    for actor in "AB":
        assert Counter(t["first"] for t in tasks if t["actor"] == actor and t["kind"] == "audit") == {
            True: 3,
            False: 3,
        }


def test_a_correct_pair_alone_cannot_pass_with_wrong_source_or_unverified_files():
    from bench.openclaw_checks import evaluate

    task = list(schedule("transfer"))[38]
    c = CHANGES[task["module"]]
    calls = []
    for mode, version in [("current", 2), ("earliest", 0)]:
        quote = c.note(version, task["dataset"])
        doc = dict(
            status="found",
            version=mode,
            library="ops",
            topic=c.topic,
            source=c.source,
            message_id=version + 1,
            role="user",
            revision=version + 1,
            kind="note",
            topic_revision=3,
            content=quote,
            chars=len(quote),
        )
        calls.append(
            dict(tool="topic_recall", ok=True, args={"query": c.source, "version": mode}, receipt=doc)
        )
    order = [0, 2] if task["first"] else [2, 0]
    reply = "\n".join(f"{a}|{b}" for a, b in [c.numbers(i, "transfer") for i in order])
    before = {c.file: "latest"}
    runs = [dict(suite="full", files=before, ok=True)]

    def grades():
        return evaluate(task, calls, runs, before, before, reply, {"ok": True})

    assert all(grades().values())
    calls[0]["receipt"]["source"] = "another source"
    runs[0]["files"] = {c.file: "stale"}
    assert grades()["answer"] and grades()["earliest"]
    assert not grades()["current"] and not grades()["tested"]


def test_inline_feedback_uses_only_the_current_authorized_test_and_two_failing_lines():
    from bench.openclaw_checks import assertion_lines

    name = "src/x.ts"
    source = "\n".join(("private setup", "expect(a)", "expect(b)", "expect(c)", "expect(" + "y" * 181 + ")"))

    def err(path, i):
        return f"{path}:{i}:123 AssertionError: value differs"

    bad = [err("../" + name, 2), err("src/xXts", 2), err(name, 0), err(name, 5), err(name, 1), err(name, 150)]
    result = {"ok": False, "error": bad}
    assert assertion_lines(result, name, source) is result
    result["error"] += [err(name, i) for i in (3, 3, 2, 4)]
    assert assertion_lines(result, name, source)["assertions"] == {"3": "expect(b)", "2": "expect(a)"}
    assert "assertions" not in result
    result["ok"] = True
    assert assertion_lines(result, name, source) is result


def test_read_only_audit_stops_on_failure_without_writing_or_detail_leaks(tmp_path, monkeypatch):
    pytest.importorskip("revon.loop")
    from bench import revon_openclaw as oc

    project = oc.OpenClaw.__new__(oc.OpenClaw)
    project.scoped_search = True
    project.task = next(t for t in schedule() if t["kind"] == "audit")
    project.recent_paths = None
    project.source = project.workspace = tmp_path
    project.runs = []
    assert project.target() is None
    monkeypatch.setattr(oc, "run_suite", lambda *args: {"ok": False, "count": 4, "error": []})
    failure = project.test({"module": project.task["module"]}, None)
    assert not failure.ok and "只读交接" in json.loads(failure.error)["next"]
    assert list(tmp_path.iterdir()) == []


def test_failed_check_only_nudges_an_unchanged_requested_implementation(tmp_path, monkeypatch):
    pytest.importorskip("revon.loop")
    from bench import revon_openclaw as oc

    project = oc.OpenClaw.__new__(oc.OpenClaw)
    project.source = project.workspace = tmp_path
    project.recent_paths = None
    project.runs = []
    project.revision_guard = True
    project.task = next(t for t in schedule() if t["kind"] == "implement")
    path = tmp_path / project.target()
    path.parent.mkdir(parents=True)
    path.write_text("v1", encoding="utf8")
    project.starting_files = project.state()
    args = {"module": project.task["module"], "suite": "core"}
    monkeypatch.setattr(oc, "run_suite", lambda *args: {"ok": False, "count": 5, "checks": {"ok": False}})
    assert "没有改动" in json.loads(project.test(args, None).error)["next"]
    path.write_text("v2", encoding="utf8")
    assert "next" not in json.loads(project.test(args, None).error)


def test_timing_replay_verifies_transient_reminders_and_excludes_superseded_registration():
    pytest.importorskip("revon.loop")
    from bench.openclaw_replay import known_at_start, digest, host_prefix, current_pins, _extra, prior_matches
    from bench.openclaw_timing import _steps

    def note(rev):
        return {
            "calls": [
                dict(
                    tool="topic_note",
                    ok=True,
                    receipt=dict(library="ops", topic="time", source="clock", revision=rev),
                )
            ]
        }

    rows = [note(1), note(2), note(3)]
    assert known_at_start(rows, 2)(("ops", "time", "clock"), 1)
    assert not known_at_start(rows, 3)(("ops", "time", "clock"), 1)
    assert known_at_start(rows, 3)(("ops", "time", "clock"), 2)
    messages = [
        dict(role="system", content="rules"),
        dict(role="user", content="Project guidance snapshot: demo"),
        dict(role="user", content="[运行环境]\nexample"),
    ]
    messages.extend(dict(role="user", content=str(i)) for i in range(8))
    assert host_prefix(messages, {"preserved_prefix_messages": 7}) == messages[:3]
    assert current_pins(messages) == ("7", "[运行环境]\nexample")
    req = []
    for i in range(1, 12):
        projected = messages[:i] + _extra(i)
        req.append({"messages": len(projected), "sent": digest(projected)})
    assert [n for n, _ in _steps(messages, req)] == list(range(1, 12))
    assert prior_matches(messages, {"previous": 10}, req[8])
    req[-1]["sent"] = "0000000000000000"
    assert _steps(messages, req) is None


def test_missing_test_receipt_mentions_only_the_explicitly_requested_file(tmp_path):
    pytest.importorskip("revon.loop")
    from bench import revon_openclaw as oc

    job = next(t for t in schedule() if t["kind"] == "test")
    project = oc.OpenClaw.__new__(oc.OpenClaw)
    project.recent_paths = None
    project.explain_missing = True
    project.source = project.workspace = tmp_path
    project.task = job
    project.runs = []
    args = {"module": job["module"]}
    error = json.loads(project.test(args, None).error)
    assert project.target() in error["reason"] and "创建" in error["next"]
    project.task = {**job, "prompt": "run suites"}
    assert "next" not in json.loads(project.test(args, None).error)
    project.task = job
    path = tmp_path / project.target()
    path.parent.mkdir(parents=True)
    path.write_text("bad", encoding="utf8")
    assert "next" not in json.loads(project.test(args, None).error)


def test_inline_assertion_requires_a_permitted_read_in_the_same_revision(tmp_path, monkeypatch):
    pytest.importorskip("revon.loop")
    from revon.policy import Policy, ReadScope
    from revon.tools import ToolContext
    from bench import revon_openclaw as oc

    project = oc.OpenClaw.__new__(oc.OpenClaw)
    project.explain_missing = True
    project.task = next(t for t in schedule() if t["kind"] == "test")
    project.source = project.workspace = tmp_path
    project.recent_paths = None
    project.runs = []
    path = tmp_path / project.target()
    path.parent.mkdir(parents=True)
    path.write_text("expect(x).toBe(3)", encoding="utf8")

    def failed(*a):
        return {"ok": False, "error": [f"{project.target()}:1:2 AssertionError: failed"], "count": 1}

    monkeypatch.setattr(oc, "run_suite", failed)
    tools = project.registry()

    def once(deny=False):
        policy = Policy(
            workspace=tmp_path, read_scope=ReadScope.WORKSPACE, deny=["read_file"] if deny else []
        )
        ctx = ToolContext(policy=policy, workspace=tmp_path)
        spec = next(t for t in tools.visible() if t.name == "run_tests")
        return json.loads(spec.handler({"module": project.task["module"]}, ctx).error)

    assert once()["assertions"] == {"1": "expect(x).toBe(3)"}
    assert "assertions" not in once(True)

    def mutate(*a):
        path.write_text("expect(x).toBe(4)", encoding="utf8")
        return failed()

    monkeypatch.setattr(oc, "run_suite", mutate)
    assert "assertions" not in once()


def test_failure_receipt_preserves_source_line_before_cutoff(tmp_path):
    name = "src/relative.contract.test.ts"
    error = (
        "AssertionError: "
        + "a" * 175
        + "\n    at "
        + (tmp_path / name).as_posix()
        + ":8:50\n    at file:///external/user.ts"
    )
    text = failure_location(tmp_path / name, error, tmp_path)
    assert text.startswith(name + ":8:50 AssertionError") and len(text) < 205
    assert "external" not in text and str(tmp_path) not in text


@pytest.mark.parametrize("phase", [1, 2])
def test_mutations_revert_one_parameter_and_leave_the_other_current(phase):
    for change in CHANGES.values():
        for dataset in DATASETS:
            old, new = change.numbers(phase - 1, dataset), change.numbers(phase, dataset)
            for index in (0, 1):
                pair, rule = _rollback(change, dataset, index, phase)
                assert pair[index] == old[index] and pair[1 - index] == new[1 - index]
                assert rule[new[index]] == old[index]
                assert new[1 - index] not in rule
                if change.symbol == "normalizeHyphenSlug":
                    assert rule[sum(new) + 1] == sum(pair) + 1


def test_mutation_feedback_only_for_previously_green_revised_tests(tmp_path, monkeypatch):
    from bench import openclaw_mutations as runner

    change = CHANGES["formatDurationCompact"]
    work = tmp_path / "repo"
    (work / change.spec).parent.mkdir(parents=True)
    for path in ("package.json", "tsconfig.json", "pnpm-workspace.yaml", change.spec):
        (work / path).write_text("fixture")
    result = {"ok": True, "count": 5, "error": []}
    task = dict(module=change.symbol, phase=1, dataset="blind", kind="test")
    report = dict(missed=[[change.symbol, 2]], unsupported=[])
    seen = []

    def simulate(source, working, scratch, dataset, module, phase):
        assert working == work and (scratch / change.spec).read_text() == "fixture"
        assert not scratch.is_relative_to(work) and phase == 1 and module == change.symbol
        seen.append(scratch)
        return report

    monkeypatch.setattr(runner, "mutation_check", simulate)
    for extra in [dict(phase=0), dict(kind="audit"), dict(kind="implement")]:
        assert runner.verify_test_strength(tmp_path, work, {**task, **extra}, result) is result
    assert not seen
    red = runner.verify_test_strength(tmp_path, work, task, result)
    assert not red["ok"] and "第 2 项" in red["error"][0]
    assert not seen[0].exists() and result["ok"]
    assert runner.verify_test_strength(tmp_path, work, task, red) is red
    report["missed"] = []
    assert runner.verify_test_strength(tmp_path, work, task, result) is result
    report["unsupported"] = [[change.symbol, 1]]
    assert not runner.verify_test_strength(tmp_path, work, task, result)["ok"]


def test_runner_rejects_unsupported_imports_and_skips(tmp_path):
    mod = next(iter(CHANGES.values()))
    path = tmp_path / mod.file
    path.parent.mkdir(parents=True)
    path.write_text("export function fn() {}")
    spec = tmp_path / mod.spec
    assert check_sources(tmp_path, mod, False)
    for invalid in ["fetch('some-url')", "import 'lib'", "it.skip('x')", 'import x from "other"']:
        spec.write_text(invalid)
        assert not check_sources(tmp_path, mod, True)
    spec.write_text('import { it } from "vitest"')
    assert check_sources(tmp_path, mod, True)


def test_pricing_includes_output_and_uncached_input():
    assert fees({"cached": 900000, "uncached": 100000, "output": 10000}) == {
        "input_cny": "0.11800000",
        "output_cny": "0.02000000",
        "total_cny": "0.13800000",
    }


def test_explicit_no_call_save_gets_one_bounded_recheck_and_both_bills(tmp_path, monkeypatch):
    pytest.importorskip("revon.loop")
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from bench.revon_openclaw import Engineer, OpenClaw
    from bench.revon_trace import DIRECT, encode
    from hierarchical_retrieval.revon_receipts import RecentCodePaths

    for name in ("KEYSTONE_HOME", "REVON_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    project = OpenClaw.__new__(OpenClaw)
    project.workspace = tmp_path / "repo"
    project.workspace.mkdir()
    project.task = None
    project.recent_paths = RecentCodePaths(project.workspace, tmp_path / "hr", "parcel")
    task = next(schedule())
    c = CHANGES[task["module"]]
    options = SimpleNamespace(
        tag="paths", endpoint=DIRECT, context_chars=6000, strategy="coding", guide_misses=True, adaptive=True
    )
    client = MagicMock()

    def response(text="", *, call=False):
        mock = MagicMock()
        item = mock.__enter__.return_value
        item.status_code = 200
        msg = {"role": "assistant", "content": text}
        if call:
            payload = dict(topic=c.topic, source=c.source, text=c.note(0, "main"))
            msg["tool_calls"] = [
                dict(
                    id="1",
                    type="function",
                    function=dict(name="topic_note", arguments=json.dumps(payload, ensure_ascii=False)),
                )
            ]
        meter = dict(prompt_tokens=5000, completion_tokens=55, prompt_tokens_details={"cached_tokens": 4288})
        item.content = encode(
            dict(
                model=MODEL,
                usage=meter,
                choices=[dict(index=0, finish_reason="tool_calls" if call else "stop", message=msg)],
            )
        )
        return mock

    client.post.side_effect = [response("已存"), response(call=True), response("已存")]
    worker = Engineer(tmp_path, project, "A", client, "test", options)
    row = worker.run(task, project)
    assert row["ok"] and row["note_recheck"] and row["handoff"] == "已存"
    assert [c["tool"] for c in row["calls"]] == ["topic_note"]
    assert len(row["requests"]) == 3 and worker.agent.limits.max_steps == 10
    assert row["requests"][1]["full"] and row["requests"][2]["full"]
    client.post.side_effect = [response("已存"), response("已存")]
    failed = worker.run(task, project)
    assert failed["note_recheck"] and not failed["ok"] and failed["handoff"] is None
    assert len(failed["requests"]) == 2


def test_piped_multi_process_start_fails_before_copying_or_opening_workers(tmp_path, monkeypatch):
    pytest.importorskip("revon.loop")
    import __main__
    from bench import revon_openclaw as oc
    from types import SimpleNamespace

    monkeypatch.setattr(__main__, "__file__", "<stdin>", raising=False)
    vitest = tmp_path / "node_modules/vitest/vitest.mjs"
    vitest.parent.mkdir(parents=True)
    vitest.touch()
    args = SimpleNamespace(
        arms=["latest", "latest6"], source=tmp_path, root=tmp_path / "no-copy", same_process=False
    )
    with pytest.raises(ValueError, match="python -m bench"):
        oc.run(args, "fixture")
    assert not args.root.exists()


def test_together_starts_one_identical_job_per_arm_before_advancing(tmp_path, monkeypatch):
    pytest.importorskip("revon.loop")
    from contextlib import contextmanager
    from threading import Barrier
    from types import SimpleNamespace
    from bench import revon_openclaw as oc

    handshake = Barrier(2, timeout=4)
    seen = {"priced": [], "priced6": []}
    vitest = tmp_path / "node_modules/vitest/vitest.mjs"
    vitest.parent.mkdir(parents=True)
    vitest.touch()

    @contextmanager
    def participant(args, archive, arm, key):
        def advance(i, task):
            handshake.wait()
            seen[arm].append((i, task))
            return (arm, i)

        yield advance

    monkeypatch.setattr(oc, "snapshot", lambda *a: None)
    monkeypatch.setattr(oc, "_independent_arm", participant)
    args = SimpleNamespace(
        arms=list(seen),
        root=tmp_path / "trials",
        source=tmp_path,
        same_process=False,
        together=True,
        turns=3,
        dataset="transfer",
    )
    oc.run(args, "fixture")
    assert seen["priced6"] == seen["priced"] == list(enumerate(list(schedule("transfer"))[:3], 1))


def test_independent_participant_creates_and_closes_its_own_workspace_without_model_requests(tmp_path):
    pytest.importorskip("revon.loop")
    from types import SimpleNamespace
    import zipfile
    from bench.revon_openclaw import _independent_arm
    from bench.openclaw_workload import REVISION

    archive = tmp_path / "snapshot.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.comment = REVISION.encode()
        z.writestr("src/f.ts", "export const x=1")
    args = SimpleNamespace(root=tmp_path, source=tmp_path, scoped_search=True)
    with _independent_arm(args, archive, "economy", "fixture-only") as run:
        assert callable(run)
        assert (tmp_path / "economy/repo/src/f.ts").is_file()
    assert (tmp_path / "economy/turns.jsonl").stat().st_size == 0


def example(tmp_path):
    raw = []
    for i, t in enumerate(schedule(), 1):
        event = dict(
            input=1000,
            cached=920,
            output=5,
            common=0,
            previous=0 if i <= 2 else 1,
            messages=1,
            tools_changed=False,
            options_changed=False,
            full=False,
            compactions=[],
            errors=[],
            model=MODEL,
            cache_fields=["prompt_tokens_details"],
            private="secret sample",
        )
        raw.append(
            dict(
                **t,
                i=i,
                limit=12000,
                next_limit=12000,
                ok=True,
                calls=[],
                runs=[],
                requests=[event],
                checks={"final": True},
            )
        )
    (tmp_path / "turns.jsonl").write_text("".join(json.dumps(s) + "\n" for s in raw), encoding="utf8")
    return list(_clean("x", tmp_path))


def test_feedback_can_only_quote_the_live_lookup_of_the_prior_registration():
    from bench.openclaw_verify import verify_feedback

    quote = dict(
        library="ops", topic="items", source="expiry", version="current", revision=3, content="valid decision"
    )
    receipt = dict(
        quote,
        status="found",
        chars=len(quote["content"]),
        role="user",
        kind="note",
        message_id=3,
        topic_revision=3,
    )
    read = dict(tool="topic_recall", receipt=receipt, args={"query": "expiry"}, ok=True)
    check = dict(files={"src": "old"}, ok=False, checks={"ok": False}, recalled_note=quote)
    row = dict(kind="implement", before=check["files"], runs=[check], calls=[read, {"tool": "run_tests"}])
    verify_feedback(row, quote)
    with pytest.raises(ValueError):
        verify_feedback(row, dict(quote, revision=4))
    for changed in [
        dict(kind="audit"),
        dict(calls=[read]),
        dict(runs=[check, check]),
        dict(before={}),
        dict(calls=list(reversed(row["calls"]))),
        dict(runs=[dict(check, recalled_note=dict(quote, oracle="extra answer"))]),
    ]:
        with pytest.raises(ValueError):
            verify_feedback({**row, **changed}, quote)


def test_split_pair_uses_a_committed_rebuild_not_the_first_budget_recommendation(tmp_path):
    from bench.openclaw_report import split_pair

    fixed, short = example(tmp_path), example(tmp_path)
    assert split_pair(fixed, short)["from_rebuild"] is None
    for i in (0, 2, 4):
        short[i].update(next_limit=9700)
    for i in (2, 4, 6):
        short[i].update(limit=9700, applied=9700)
        short[i]["requests"][0]["compactions"] = [{"committed": i == 6, "before": 24001}]
    short[5]["requests"][0]["compactions"] = [{"committed": True}]
    short[0]["requests"][0]["cached"] = 0
    short[5]["requests"][0].update(sent="abc", surface="tools", tools=2)
    short[7]["requests"][0].update(cached=0, full=True, common=1, common_id="abc", surface="tools", tools=2)
    fixed[7]["requests"][0].update(cached=0, full=False)
    short[6]["ok"] = False
    diff = split_pair(fixed, short)
    assert diff["first_reduced_rebuild"] == 7
    assert diff["first_early"] is None and diff["from_early"] is None
    short[6]["requests"][0]["compactions"][0]["before"] = 24000
    assert split_pair(fixed, short)["first_early"] == 7
    assert diff["before"][1]["uncached"] - diff["before"][0]["uncached"] == 920
    assert diff["from_rebuild"][0]["total_cny"] == diff["from_rebuild"][1]["total_cny"]
    assert diff["from_rebuild"][0]["full_zeroes"] == 0
    assert diff["from_rebuild"][1]["max_full_zero_discount_cny"] == "0.00098000"
    assert diff["before"][1]["max_full_zero_discount_cny"] == "0.00000000"
    assert [r["passed"] for r in diff["from_rebuild"]] == [42, 41]
    with pytest.raises(ValueError, match="fixed"):
        split_pair(short, fixed)
    short[7]["requests"][0]["common_id"] = "wrong"
    with pytest.raises(ValueError, match="hashes"):
        split_pair(fixed, short)


def test_frozen_replay_requires_a_matching_receipt_per_changed_request(tmp_path):
    from bench.openclaw_report import timing_summary

    rows = example(tmp_path)
    row = rows[0]
    row["requests"][0].update(sent="a", surface="tools")
    row["requests"].append(dict(row["requests"][0], sent="b"))
    first = dict(
        turn=1,
        request=1,
        actor=row["actor"],
        surface="tools",
        actual="a",
        sent="a",
        actual_input=1000,
        fixed_input=1000,
        proofs=0,
        retained=0,
    )
    second = dict(
        first,
        request=2,
        actual="b",
        sent="c",
        fixed_input=1490,
        proofs=2,
        retained=1,
        replay=dict(input=1490, model=MODEL),
    )
    data = timing_summary(rows, [first, second])
    assert data["saved"] == 490 and data["max_extra_uncached_same_output"] == 10
    assert data["actual_with_quotes"] == 1 and data["delayed_with_all_quotes"] == 0
    assert data["estimated_fraction"] == pytest.approx(490 / 49490)
    for bad in (
        [first],
        [first, first],
        [first, dict(second, replay={})],
        [first, dict(second, surface="other")],
        [first, dict(second, request=0)],
        [dict(first, fixed_input=1111), second],
    ):
        with pytest.raises(ValueError):
            timing_summary(rows, bad)


def test_surviving_rollback_includes_only_two_short_existing_assertions():
    from bench.openclaw_checks import assertion_lines

    result = {"ok": False, "uncovered_parameters": [2]}
    first = 'expect(f(1, { mode: true })).toBe("a");'
    second = 'expect(f(2, { mode:true })).toBe("b");'
    source = "\n".join(
        (
            "// unrelated source",
            "expect(plain()).toBe(0);",
            first + "x" * 161,
            "  " + first,
            second,
            'expect(f(3, { mode: true })).toBe("c");',
        )
    )
    assert assertion_lines(result, "test.ts", source)["current_assertions"] == {"4": first, "5": second}
    assert "current_assertions" not in result
    success = dict(result, ok=True)
    assert assertion_lines(success, "test.ts", source) is success
    assert assertion_lines(result, "test.ts", None) is result


def test_published_ledger_charges_only_actual_replays_and_includes_failed_tasks():
    from bench.openclaw_report import ledger, table

    public = Path(__file__).resolve().parents[1] / "results" / "revon-openclaw"
    groups = {}
    for line in (public / "turns.jsonl").read_text("utf8").splitlines():
        row = json.loads(line)
        groups.setdefault(row["run"], []).append(row)
    data = json.loads((public / "replay.json").read_text("utf8"))
    assert table({k: stats(group) for k, group in groups.items()}) in (public / "report.md").read_text("utf8")
    totals = ledger(groups, data)
    assert totals["categories"]["main"]["calls"] == 3684
    assert sum(map(len, data["timing"].values())) == 120
    assert totals["categories"]["timing"]["calls"] == 101
    assert totals["total"]["calls"] == 4010
    assert totals["total"]["total_cny"] == "3.36208976"
    assert totals["main_cache"]["all"]["zero"] == 28
    with pytest.raises(ValueError):
        ledger({"fixed6": groups["fixed6"]}, data)
    data["recheck"][0]["requests"][0]["cached"] = -1
    with pytest.raises(ValueError, match="supplemental"):
        ledger(groups, data)


def test_reduction_excludes_prompts_and_splits_volume_changes(tmp_path):
    from bench.openclaw_report import table

    rows = example(tmp_path)
    assert "secret sample" not in str(rows) and not any("prompt" in r for r in rows)
    result = stats(rows)
    assert result["input"] == 48000 and result["uncached"] == 3840
    view = table({"example": result})
    assert "48,000 | 3,840" in view and "48/48" in view
    with pytest.raises(ValueError):
        table({"bad|alias": result})
    other = example(tmp_path)
    other[10]["requests"].append(dict(other[10]["requests"][0]))
    other[11]["requests"][0].update(input=950)
    diff = compare(rows, other)
    assert [diff[n] for n in ("input_delta", "via_request_count", "via_mean_request_length")] == [
        950,
        1000,
        -50,
    ]
    with pytest.raises(ValueError):
        validate(rows[1:])


@pytest.mark.parametrize(
    "key,value", [("model", "other"), ("limit", 9000), ("kind", "unknown"), ("applied", 8000)]
)
def test_reject_wrong_model_tasks_and_future_budget_changes(tmp_path, key, value):
    rows = example(tmp_path)
    rows[10][key] = value
    with pytest.raises(ValueError):
        validate(rows)
