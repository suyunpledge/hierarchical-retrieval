"""Restart one revised test ticket from its actual pre-edit bytes and previously saved notes.

The fresh Agent sees its earlier user/assistant turns, never the expected answers,
future edits, a made-up tool history or the previous controller's cache state.
Use trusted local archives only. Live mode calls the ordinary MiMo API.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

import requests

from hierarchical_retrieval.core.topic_workspace import TopicWorkspaceStore
from hierarchical_retrieval.keystone_topics import library_root
from hierarchical_retrieval.revon_receipts import RecentCodePaths, verified_current_read
from .openclaw_checks import check_sources, run_suite
from .openclaw_feedback import _revisions, _invoke
from .openclaw_mutations import verify_test_strength
from .openclaw_workload import CHANGES, schedule
from .revon_openclaw import Engineer, OpenClaw, LATEST
from .revon_report import read
from .revon_trace import DIRECT, MODEL, fingerprint, encode


def _restore(project, root, prior, files, state, actor):
    paths = {name for change in CHANGES.values() for name in (change.file, change.spec)}
    if not set(state) <= paths:
        raise ValueError("Unexpected ticket files")
    for name, digest in state.items():
        path = project.workspace / name
        if path.resolve() != path:
            raise ValueError("Unexpected link")
        if project.state().get(name) != digest:
            path.write_bytes(files[name, digest])
    if project.state() != state:
        raise ValueError("Wrong pre-edit snapshot")
    store = TopicWorkspaceStore(library_root(root / "hr", "ops"))
    history = []
    for row in prior:
        if row["actor"] == actor:
            if row.get("note_recheck"):
                raise ValueError("Cannot infer the exact text history after a retry")
            history.extend(
                [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["reply"]}]
            )
        for call in row["calls"]:
            if call["tool"] != "topic_note" or not call["ok"]:
                continue
            args, doc = call["args"], call["receipt"]
            saved = store.add_note(
                "parcel",
                args["topic"],
                args["text"],
                source=args.get("source"),
                request_id=args.get("request_id"),
                include_messages=False,
            )
            if doc["library"] != "ops" or saved["revision"] != doc["revision"]:
                raise ValueError("Registration mismatch")
    return history


def _decision(folder, row, worker, project, files, live):
    """Match an actual pre-decision request and replace only the last tool reply."""
    from revon.tools import ToolContext
    from .openclaw_timing import _archives, _steps
    from .openclaw_replay import digest

    ctx = ToolContext(
        policy=worker.agent.policy, workspace=project.workspace, secret_scope=worker.agent.secret_scope
    )
    tools = worker.agent._tool_declarations()
    c = CHANGES[row["module"]]
    archive = next(m for m in _archives(folder / row["actor"]) if _steps(m, row["requests"]))
    missed = not row["checks"]["current"]
    if missed:
        # The first unsuccessful write. Never dispatch it while the lookup is missing.
        start = row["requests"][0]["messages"]
        q = next(
            q
            for q in row["requests"][1:]
            if archive[q["messages"] - 1]["role"] == "tool"
            and archive[q["messages"] - 1]["content"].startswith("[error]")
            and len(archive[q["messages"] - 2].get("tool_calls") or []) == 1
            and archive[q["messages"] - 2]["tool_calls"][0]["function"]["name"] in ("write_file", "edit_file")
        )
        if any(
            t["function"]["name"].startswith("topic_")
            for m in archive[start : q["messages"]]
            for t in m.get("tool_calls") or []
        ):
            raise ValueError("Lookup already attempted")
    else:
        q = row["requests"][-1]
    messages = archive[: q["messages"]]
    if (
        digest(messages) != q["sent"]
        or fingerprint(encode(tools)) != q["surface"]
        or messages[-1]["role"] != "tool"
    ):
        raise ValueError("Unmatched original decision")
    evidence = []

    def verified():
        return verified_current_read(
            evidence,
            run_id="local-replay",
            current_note=worker.current_note,
            library="ops",
            topic=c.topic,
            source=c.source,
        )

    worker.agent.file_guard.required_read = verified

    def lookup(args):
        proof = _invoke(worker, ctx, "topic_recall", args)
        evidence.append(
            dict(
                run_id="local-replay",
                type="tool_completed",
                tool="topic_recall",
                ok=proof.ok,
                args=args,
                result=proof.content,
            )
        )
        return verified() and json.loads(proof.content)["content"] == c.note(row["phase"], row["dataset"])

    if missed:
        fn = messages[-2]["tool_calls"][0]["function"]
        try:
            with worker.agent.file_guard.protect(fn["name"], json.loads(fn["arguments"]), ctx):
                raise ValueError("Missing guard failure")
        except ValueError as exc:
            if "topic_recall" not in str(exc):
                raise
            error = str(exc)
    else:
        previous = next(t for t in row["calls"] if t["tool"] == "topic_recall" and t["ok"])
        if not lookup(previous["args"]):
            raise ValueError("Archived lookup did not reproduce")
        (project.workspace / c.spec).write_bytes(files[c.spec, row["after"][c.spec]])
        if project.state() != row["after"]:
            raise ValueError("Test bytes changed")
        original = _invoke(worker, ctx, "read_file", {"path": c.spec})
        if not original.ok:
            raise ValueError("Checked test could not be read")
        baseline = run_suite(project.source, project.workspace, row, True)
        if not baseline["ok"] or json.loads(messages[-1]["content"]) != baseline:
            raise ValueError("Original green test failed to reproduce")
        failed = project.test({"module": c.symbol, "suite": "full"}, ctx, reader=worker.agent.registry)
        if failed.ok or "单独退回" not in failed.error:
            raise ValueError("No confirmed gap in the new test")
        error = failed.error
    messages = [*messages[:-1], {**messages[-1], "content": "[error] " + error}]
    result = dict(
        turn=row["i"],
        case="lookup" if missed else "rollback",
        original=q["sent"],
        surface=q["surface"],
        sent=digest(messages),
    )
    if not live:
        return result
    response = worker.agent.router.complete(messages, small=False, tools=tools)
    request = worker.trace.requests[-1]
    if (
        request["sent"] != result["sent"]
        or request["surface"] != result["surface"]
        or request["model"] != MODEL
        or not request["cache_fields"]
    ):
        raise ValueError("Replayed request changed")
    calls = (response.assistant_message or {}).get("tool_calls") or []
    actions = [call["function"]["name"] for call in calls]
    result.update(
        actions=actions, restored=False, **{k: request[k] for k in ("input", "cached", "output", "model")}
    )
    if missed:
        for call in calls:
            if call["function"]["name"] == "topic_recall":
                args = json.loads(call["function"]["arguments"])
                if isinstance(args, dict) and lookup(args):
                    result["restored"] = True
                    break
    elif actions and all(name in ("edit_file", "write_file") for name in actions):
        result["edit_status"] = "wrong_scope"
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            if (
                not isinstance(args, dict)
                or args.get("path") != c.spec
                or set(args) - {"path", "content", "old", "new", "replace_all", "start_line", "end_line"}
            ):
                return result
            try:
                result["edit_status"] = "rejected"
                if not _invoke(worker, ctx, fn["name"], args).ok:
                    return result
            except (ValueError, PermissionError):
                return result
        text = (project.workspace / c.spec).read_text("utf8")
        result["edit_status"] = "applied"
        result["assertion_delta"] = text.count("expect(") - original.content.count("expect(")
        outcome = project.test({"module": c.symbol, "suite": "full"}, ctx)
        result["strength_passed"] = outcome.ok
        if not outcome.ok:
            result["edit_status"] = "still_uncovered" if "单独退回" in outcome.error else "still_red"
        result["restored"] = result["strength_passed"] and result["assertion_delta"] >= 0
    return result


def replay(folder, source, turn, *, key=None, checked=True, decision=False):
    rows = list(read(folder / "turns.jsonl"))
    if folder.name not in LATEST or not 1 <= turn <= len(rows):
        raise ValueError("A latest run and an existing ticket are required")
    row = rows[turn - 1]
    task = list(schedule(row["dataset"]))[turn - 1]
    if (
        not row["scoped_search"]
        or task["kind"] != "test"
        or not task["phase"]
        or any(row[k] != v for k, v in task.items())
    ):
        raise ValueError("Requires a matching revised test ticket")
    files = _revisions(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp, requests.Session() as client:
        root = Path(tmp).resolve()
        p = OpenClaw(source, folder.parent / "source.zip", root)
        p.scoped_search = p.explicit_roots = p.explain_missing = p.revision_guard = True
        p.check_handoff = checked
        p.recent_paths = RecentCodePaths(p.workspace, root / "hr", "parcel", flag_revisions=True)
        history = _restore(p, root, rows[: turn - 1], files, row["before"], task["actor"])
        options = SimpleNamespace(
            tag=folder.name,
            strategy="coding",
            guide_misses=True,
            context_chars=6000,
            adaptive=folder.name == "latest",
            endpoint=DIRECT,
        )
        agent = Engineer(root, p, task["actor"], client, key or "offline", options)
        agent.history = history
        p.task = task
        if decision:
            if not checked:
                raise ValueError("Decision replay requires the additional checks")
            return _decision(folder, row, agent, p, files, bool(key))
        result = {"turn": turn, "checked": checked, "history_pairs": len(history) // 2}
        if not key:
            # Replay the proposed write locally without executing it.
            if checked:
                agent.require_lookup(task)
                try:
                    with agent.agent.file_guard.protect("edit_file", {"path": p.target()}, None):
                        raise ValueError("Unverified edit was not rejected")
                except ValueError as exc:
                    if "topic_recall" not in str(exc):
                        raise
                result["missing_lookup_blocked"] = True
            (p.workspace / p.target()).write_bytes(files[p.target(), row["after"][p.target()]])
            if p.state() != row["after"]:
                raise ValueError("Unexpected post-edit state")
            outcome = run_suite(source, p.workspace, task, True)
            result["ordinary"] = outcome["ok"]
            result["revision_test"] = verify_test_strength(source, p.workspace, task, outcome)["ok"]
            return result
        out = agent.run(task, p)
        c = CHANGES[task["module"]]
        summary = run_suite(source, p.workspace, task, True)
        strength = verify_test_strength(source, p.workspace, task, summary)
        if not check_sources(p.workspace, c, True) or out["before"] != row["before"]:
            raise ValueError("Unexpected replay scope")
        if any(q["model"] != MODEL or not q["cache_fields"] for q in out["requests"]):
            raise ValueError("Inconsistent model or receipts")
        result.update(
            checks=out["checks"],
            ok=out["ok"],
            test_strength=strength["ok"],
            calls=[c["tool"] for c in out["calls"]],
            failed=[n for n, c in enumerate(out["calls"], 1) if not c["ok"]],
            missing_lookup_blocked=any(
                "topic_recall" in c.get("error", "")
                for c in out["calls"]
                if c["tool"] in ("write_file", "edit_file")
            ),
            missed_rollback=any("单独退回" in str(r.get("error")) for r in out["runs"]),
            requests=[
                {k: q[k] for k in ("input", "cached", "output", "model", "sent", "surface")}
                for q in out["requests"]
            ],
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--turns", type=int, required=True, nargs="+")
    parser.add_argument("--live", action="store_true", help="Send each reconstructed task to MiMo")
    parser.add_argument("--control", action="store_true", help="Run without the new guards")
    parser.add_argument(
        "--decision", action="store_true", help="Replace the last receipt at a matched failure"
    )
    args = parser.parse_args()
    key = os.environ.pop("MIMO_API_KEY", None)
    if args.live and not key:
        parser.error("Set MIMO_API_KEY to use live mode")
    for turn in args.turns:
        result = replay(
            args.folder.resolve(),
            args.source.resolve(),
            turn,
            key=key if args.live else None,
            checked=not args.control,
            decision=args.decision,
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
