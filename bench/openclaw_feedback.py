"""Isolated one-decision replay of real failed Vitest assertions.

Use only trusted private trials from this benchmark. Live replay resends the
original authorized model context. No hidden examples or future turns enter it.
"""

import argparse
import base64
import json
import os
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import requests
from revon.tools import ToolContext

from .openclaw_checks import assertion_lines, check_sources, extract, oracle, vitest
from .openclaw_replay import digest, host_prefix
from .openclaw_workload import CHANGES, REVISION
from .revon_openclaw import Engineer, OpenClaw, PATHS, ECONOMY, PRICED
from .revon_report import read
from .revon_trace import DIRECT, fingerprint
from hierarchical_retrieval.revon_receipts import RecentCodePaths


def _revisions(folder):
    files = {}
    for agent in "AB":
        for f in (folder / agent / "changes").rglob("*.json"):
            data = json.loads(f.read_text("utf8"))
            for key in ("before", "after"):
                if data[key]:
                    code = base64.b64decode(data[key], validate=True)
                    files[data["path"], fingerprint(code)] = code
    return files


def _failures(folder):
    rows = list(read(folder / "turns.jsonl"))
    files = _revisions(folder)
    traces = {}
    for agent in "AB":
        home = folder / agent
        traces[agent] = [
            json.loads(p.read_text("utf8"))["messages"]
            for sub in ("context-archives", "conversation-prefixes")
            for p in (home / sub).glob("*.json")
        ]
    for row in rows:
        if row["phase"] or row["kind"] != "test" or not row["runs"]:
            continue
        result = row["runs"][0]
        if result["ok"] or not result.get("error"):
            continue
        c = CHANGES[row["module"]]
        revisions = [files.get((key, result["files"].get(key))) for key in (c.file, c.spec)]
        if not all(revisions):
            continue
        for request in row["requests"]:
            messages = next(
                (
                    m[: request["messages"]]
                    for m in traces[row["actor"]]
                    if len(m) >= request["messages"] and digest(m[: request["messages"]]) == request["sent"]
                ),
                None,
            )
            if not messages or messages[-1]["role"] != "tool":
                continue
            text = messages[-1]["content"]
            if text.startswith("[error] {") and "AssertionError:" in text:
                feedback = json.loads(text[len("[error] ") :])
                if feedback["error"] != result["error"]:
                    continue
                yield row, request, messages, feedback, revisions
                break


def _failed_checks(home):
    events = []
    for path in (home / "sessions/runtime").glob("*.jsonl"):
        log = list(read(path))
        for start, end in zip(log, log[1:]):
            if (
                end["type"] == "tool_completed"
                and end["tool"] == "run_tests"
                and not end["ok"]
                and start.get("tool_call_id")
                and end.get("action_id") == start.get("action_id")
            ):
                fn = {"arguments": json.dumps(end["args"], ensure_ascii=False), "name": "run_tests"}
                call = {"id": start["tool_call_id"], "function": fn, "type": "function"}
                events.append(
                    [
                        {"content": "", "role": "assistant", "tool_calls": [call]},
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": "[error] " + end["result"],
                        },
                    ]
                )
    return events


def _missing(folder):
    """Reproduce an aborted test creation only with three exact wire fingerprints."""
    from revon.compaction import ContextBudget
    from revon.context_transaction import valid_tool_pairs
    from hierarchical_retrieval.revon_coding import recover_first_lookup

    native = ContextBudget()
    files = _revisions(folder)
    for row in read(folder / "turns.jsonl"):
        if row["phase"] or row["kind"] != "test" or not row["runs"]:
            continue
        change = CHANGES[row["module"]]
        failed = row["runs"][0]
        impl = files.get((change.file, failed["files"].get(change.file)))
        if failed["suite"] != "full" or change.spec in failed["files"] or not impl:
            continue
        home = folder / row["actor"]
        events = _failed_checks(home)
        for q, after, original, old, pins, target in _compacted(row, home, native):
            extra = next((pair for pair in events if digest(old + pair) == after["sent"]), None)
            if not extra:
                continue
            new = recover_first_lookup(native, original, old, pins, q["previous"], target, valid_tool_pairs)
            if new != old:
                yield row, q, old, {"case": "lookup", "revision": new}, (impl, None)
            yield row, after, old + extra, {"case": "file", "revision": old + extra}, (impl, None)

            break


def _compacted(row, home, native):
    qs = row["requests"]
    for prior, q, after in zip(qs, qs[1:], qs[2:]):
        rebuilds = [e for e in q["compactions"] if e["committed"]]
        if len(rebuilds) != 1:
            continue
        e = rebuilds[0]
        for path in (home / "context-archives").glob("*.json"):
            original = json.loads(path.read_text("utf8"))["messages"]
            if native.size(original) != e["before"] or digest(original[: q["previous"]]) != prior["sent"]:
                continue
            prefix = host_prefix(original, e)
            if not prefix:
                continue
            pins = tuple(
                m["content"]
                for m in original
                if m["role"] == "user" and m["content"].startswith(("[运行环境]\n", row["prompt"]))
            )
            old = native.compact(
                original,
                max_chars=e["target_chars"],
                prefix_messages=prefix,
                pinned_contents=pins,
                sent_messages=q["previous"],
                layout_fits=lambda _: True,
            )
            if digest(old) != q["sent"] or native.size(old) != e["after"]:
                continue

            yield q, after, original, old, pins, e["target_chars"]
            break


def recover_test_failure(
    native, original, result, pins, sent, target, validate, fits=None, *, include_edit=False
):
    """Keep a current failing test intact only across intervening read-only tool batches."""
    from hierarchical_retrieval.revon_coding import _retained_task, _short_write

    task = _retained_task(original, result, pins, sent, validate)
    if not task:
        return result
    start, retained = task
    reads = {
        "read_file",
        "read_range",
        "grep",
        "list_dir",
        "find_files",
        "file_outline",
        "topic_recall",
        "topic_search",
        "topic_source",
        "topic_list",
        "topic_locate",
    }
    for i in range(len(original) - 1, start, -1):
        if original[i]["role"] == "tool":
            continue
        calls = original[i].get("tool_calls") or []
        if original[i]["role"] != "assistant" or not calls:
            return result
        names = [c["function"].get("name") for c in calls]
        if len(names) == 1 and names[0] in ("run_tests", "run_check"):
            break
        if not set(names) <= reads:
            return result
    else:
        return result
    if i + 2 > sent or i + 2 >= len(original):
        return result
    error = original[i + 1]
    if (
        error["role"] != "tool"
        or not error["content"].startswith("[error] ")
        or any(m.get("tool_call_id") == error["tool_call_id"] for m in result)
    ):
        return result
    try:
        receipt = json.loads(error["content"][8:])
    except (ValueError, RecursionError):
        return result
    if (
        not isinstance(receipt, dict)
        or receipt.get("ok") is not False
        or "_retained" in receipt
        or not isinstance(receipt.get("error"), list)
        or not receipt["error"]
    ):
        return result
    later = {id(m) for m in original[i + 2 :]}
    at = next((j for j in range(retained + 1, len(result)) if id(result[j]) in later), None)
    if at is None:
        return result
    positions = [i]
    if include_edit and i >= start + 3:
        action = original[i - 2]
        edits = action.get("tool_calls") or ()
        if len(edits) == 1 and action["role"] == "assistant":
            fn = edits[0]["function"]
            try:
                path = json.loads(fn["arguments"])["path"]
            except (KeyError, TypeError, ValueError, RecursionError):
                path = None
            success = original[i - 1]
            if (
                success["role"] == "tool"
                and _short_write({"tool": fn.get("name"), "target": path, "output": success["content"]})
                and any(isinstance(line, str) and line.startswith(path + ":") for line in receipt["error"])
                and not any(m.get("tool_call_id") == success["tool_call_id"] for m in result)
            ):
                positions.insert(0, i - 2)
    for first in positions:
        candidate = [*result[:at], *original[first : i + 2], *result[at:]]
        if native.size(candidate) <= target and validate(candidate) and (fits is None or fits(candidate)):
            return candidate
    return result


def _dropped(folder):
    """Inspect the last failed test only after matching both sides of compaction."""
    from revon.compaction import ContextBudget
    from revon.context_transaction import valid_tool_pairs

    native = ContextBudget()
    files = _revisions(folder)
    for row in read(folder / "turns.jsonl"):
        if row["kind"] != "test" or not row["runs"]:
            continue
        c = CHANGES[row["module"]]
        for q, _, original, old, pins, target in _compacted(row, folder / row["actor"], native):
            prev = old
            for include in [False, True]:
                new = recover_test_failure(
                    native, original, old, pins, q["previous"], target, valid_tool_pairs, include_edit=include
                )
                if new == prev:
                    continue
                prev = new
                failure = next(
                    (
                        m["content"]
                        for m in new
                        if m not in old and m["role"] == "tool" and m["content"].startswith("[error] ")
                    ),
                    None,
                )
                if not failure:
                    continue
                match = [r for r in row["runs"] if r.get("error") == json.loads(failure[8:]).get("error")]
                if len(match) != 1:
                    continue
                revisions = tuple(files.get((name, match[0]["files"].get(name))) for name in (c.file, c.spec))
                if all(revisions):
                    yield (
                        row,
                        q,
                        old,
                        {
                            **json.loads(failure[8:]),
                            "case": "with_edit" if include else "failure",
                            "revision": new,
                        },
                        revisions,
                    )


def _lost_lookup(folder):
    """Compare only when the historical fallback dropped an already confirmed decision."""
    from revon.compaction import ContextBudget
    from revon.context_transaction import valid_tool_pairs
    from hierarchical_retrieval.revon_coding import recover_first_lookup

    native = ContextBudget()
    revisions = _revisions(folder)
    for row in read(folder / "turns.jsonl"):
        if row["kind"] != "implement" or row["checks"].get("hidden") or not row["checks"].get("current"):
            continue
        if not all((name, value) in revisions for name, value in row["before"].items()):
            continue
        c = CHANGES[row["module"]]
        for q, _, original, old, pins, target in _compacted(row, folder / row["actor"], native):
            common = native, original, old, pins, q["previous"], target, valid_tool_pairs
            if recover_first_lookup(*common) != old:
                continue
            restored = recover_first_lookup(*common, pack_successes=True)
            if restored == old or original[-1]["role"] != "tool":
                continue
            files = {name: revisions[name, value] for name, value in row["before"].items()}
            if c.file not in files or original[-1]["content"] != files[c.file].decode("utf8").replace(
                "\r\n", "\n"
            ).removesuffix("\n"):
                continue
            yield (
                row,
                q,
                old,
                {"case": "restore", "revision": restored, "files": files},
                (files[c.file], None),
            )


def _pending(folder):
    """Check the first failed core run on an unchanged implementation."""
    for row, q, messages, feedback, revs in _lost_lookup(folder):
        i = row["requests"].index(q)
        if i + 1 >= len(row["requests"]):
            continue
        after = row["requests"][i + 1]
        extra = next(
            (
                pair
                for pair in _failed_checks(folder / row["actor"])
                if digest(messages + pair) == after["sent"]
            ),
            None,
        )
        if not extra or not row["runs"] or row["runs"][0]["files"] != row["before"]:
            continue
        args = json.loads(extra[0]["tool_calls"][0]["function"]["arguments"])
        if args != {"module": row["module"], "suite": "core"}:
            continue
        for case, variant in (("pending", messages), ("both", feedback["revision"]), ("quote", messages)):
            yield (
                row,
                after,
                messages + extra,
                {**feedback, "case": case, "revision": variant + extra, "restored": feedback["revision"]},
                revs,
            )


def _stale(folder):
    """Remove only a superseded opening, keeping a complete lookup and actual file read."""
    from .openclaw_replay import known_at_start, policy, valid_tool_pairs
    from .openclaw_timing import _archives
    from .revon_report import continuity

    rows = list(read(folder / "turns.jsonl"))
    revisions = _revisions(folder)
    b = policy(folder.name)
    for i, j, prior, q in continuity(rows):
        row = rows[i - 1]
        if (
            j != 1
            or not prior
            or row["kind"] != "implement"
            or row["checks"]["hidden"]
            or not row["checks"]["current"]
        ):
            continue
        event = next(
            (e for e in q["compactions"] if e["committed"] and e["preserved_prefix_messages"] > 3), None
        )
        if not event or not all((name, value) in revisions for name, value in row["before"].items()):
            continue
        archives = list(_archives(folder / row["actor"]))
        m = next(
            (
                z
                for z in archives
                if b.size(z) == event["before"]
                and digest(z[: q["previous"]]) == prior["sent"]
                and z[-1]["content"].startswith(row["prompt"])
            ),
            None,
        )
        if not m:
            continue
        prefix = host_prefix(m, event)
        if not prefix:
            continue

        def project(guard):
            b.current_note = guard
            return b.compact(
                m,
                max_chars=event["target_chars"],
                prefix_messages=prefix,
                pinned_contents=(prefix[-1]["content"], m[-1]["content"]),
                sent_messages=q["previous"],
                layout_fits=lambda _: True,
            )

        old = project(None)
        corrected = project(known_at_start(rows, i))
        if (
            digest(old) != q["sent"]
            or len(old) <= len(corrected)
            or corrected != prefix + old[event["preserved_prefix_messages"] :]
        ):
            continue
        files = {name: revisions[name, value] for name, value in row["before"].items()}
        c = CHANGES[row["module"]]
        code = files[c.file].decode("utf8").replace("\r\n", "\n").removesuffix("\n")
        for k, w in enumerate(row["requests"][1:], 1):
            if not w["full"]:
                break
            messages = next(
                (
                    z[: w["messages"]]
                    for z in archives
                    if all(
                        digest(z[: prior_q["messages"]]) == prior_q["sent"]
                        for prior_q in row["requests"][: k + 1]
                    )
                ),
                None,
            )
            if not messages or messages[-1]["role"] != "tool" or messages[-1]["content"] != code:
                continue
            changed = corrected + messages[len(old) :]
            if valid_tool_pairs(changed) and any(
                c.note(row["phase"], row["dataset"]) in t["content"]
                for t in messages[len(old) :]
                if t["role"] == "tool"
            ):
                yield (
                    row,
                    w,
                    messages,
                    {"case": "stale", "revision": changed, "files": files},
                    (files[c.file], None),
                )
            break


def _invoke(worker, ctx, name, args):
    guard = worker.agent.file_guard
    with guard.protect(name, args, ctx) as verified:
        receipt = worker.agent.registry.invoke(name, verified, ctx)
        guard.record(name, args, receipt)
        return receipt


def _try_patch(worker, project, ctx, c, calls, original, previous):
    """Only accept edits of this checked test. Other decisions are observations."""
    allowed_path = project.target()
    target = project.workspace / allowed_path
    if not calls or any(d["function"]["name"] not in ("edit_file", "write_file") for d in calls):
        return "no_direct_patch"
    batch = []
    try:
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            allowed = (
                {"path", "content"}
                if fn["name"] == "write_file"
                else {"path", "old", "new", "replace_all", "start_line", "end_line"}
            )
            if not isinstance(args, dict) or args.get("path") != allowed_path or set(args) - allowed:
                return "out_of_scope"
            batch.append((fn["name"], args))
        for name, args in batch:
            if not _invoke(worker, ctx, name, args).ok:
                return "edit_rejected"
    except (ValueError, PermissionError, RuntimeError, TypeError, KeyError):
        return "edit_error"
    if project.task["kind"] == "implement":
        if not check_sources(project.workspace, c, False):
            return "source_check"
        if not project.test({"module": c.symbol, "suite": "core"}, ctx).ok:
            return "still_red"
        return "verified" if oracle(project.workspace, project.task, hidden=True)["ok"] else "behavior_failed"
    if not check_sources(project.workspace, c, True):
        return "source_check"
    if target.read_text("utf8").count("expect(") < previous:
        return "assertions_removed"
    if not vitest(project.source, project.workspace, [c.spec])["ok"]:
        return "still_red"
    (project.workspace / c.file).write_bytes(original)
    negative = vitest(project.source, project.workspace, [c.spec], details=True)
    return "verified" if negative.get("failures", {}).get(c.spec, 0) > 0 else "negative_failed"


def probe(folder, source, sample, *, inline, key):
    row, q, messages, feedback, revisions = sample
    c = CHANGES[row["module"]]
    with zipfile.ZipFile(folder.parent / "source.zip") as z:
        if z.comment.decode() != REVISION:
            raise ValueError("Unsupported checkout")
        original = z.read(c.file)
        manifests = {name: z.read(name) for name in ("package.json", "tsconfig.json", "pnpm-workspace.yaml")}
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp, requests.Session() as client:
        root = Path(tmp).resolve()
        project = OpenClaw.__new__(OpenClaw)
        project.source = source
        project.workspace = root / "repo"
        implementation = feedback.get("case") in ("restore", "stale", "pending", "both", "quote")
        if implementation:
            extract(folder.parent / "source.zip", project.workspace)
            for name, data in feedback["files"].items():
                if name not in {p for change in CHANGES.values() for p in (change.file, change.spec)}:
                    raise ValueError("Unexpected path in generated snapshot")
                (project.workspace / name).write_bytes(data)
        else:
            project.workspace.mkdir()
        for name, data in manifests.items():
            (project.workspace / name).write_bytes(data)
        project.task = row
        project.scoped_search = row.get("scoped_search", False)
        project.explicit_roots = folder.name in PRICED
        project.explain_missing = True
        project.runs = []
        project.recent_paths = (
            RecentCodePaths(project.workspace, root / "hr", "parcel")
            if folder.name in (*PATHS, *ECONOMY)
            else None
        )
        for name, data in zip((c.file, c.spec), revisions):
            if data is None:
                continue
            path = project.workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        opts = SimpleNamespace(
            tag=folder.name,
            endpoint=DIRECT,
            context_chars=6000,
            strategy="coding",
            guide_misses=True,
            adaptive=False,
        )
        worker = Engineer(root, project, row["actor"], client, key or "local-test", opts)
        ctx = ToolContext(
            policy=worker.agent.policy, workspace=project.workspace, secret_scope=worker.agent.secret_scope
        )
        tools = worker.agent._tool_declarations()
        if fingerprint(json.dumps(tools, ensure_ascii=False).encode()) != q["surface"]:
            raise ValueError("Tool definitions changed")
        missing = revisions[1] is None
        receipt = _invoke(worker, ctx, "read_file", {"path": c.file if missing else c.spec})
        if not receipt.ok or not check_sources(project.workspace, c, not missing):
            raise ValueError("Test revision unavailable")
        if digest(messages) != q["sent"]:
            raise ValueError("Unmatched pre-intervention messages")
        if implementation:
            if project.state() != row["before"] or oracle(project.workspace, row, hidden=True)["ok"]:
                raise ValueError("Lost task no longer reproducible")
            annotated = {"assertions": {}}
            if inline:
                messages = feedback["revision"]
            if feedback["case"] in ("pending", "both", "quote"):
                project.starting_files = project.state()
                project.revision_guard = inline
                if feedback["case"] == "quote" and inline:
                    from .openclaw_replay import known_at_start
                    from hierarchical_retrieval.revon_receipts import checked_current_quote

                    known = known_at_start(list(read(folder / "turns.jsonl")), row["i"])
                    events = []
                    for call in row["calls"]:
                        if call["tool"] == "run_tests":
                            break
                        events.append(
                            dict(
                                **call,
                                type="tool_completed",
                                run_id="snapshot",
                                result=json.dumps(call.get("receipt"), ensure_ascii=False),
                            )
                        )
                    quote = checked_current_quote(events, run_id="snapshot", current_note=known)
                    if not quote or not any(
                        quote["content"] in m["content"] for m in feedback["restored"] if m["role"] == "tool"
                    ):
                        raise ValueError("No verified current note in the pre-compaction trace")
                    project.quote = lambda: quote
                result = project.test({"module": row["module"], "suite": "core"}, ctx)
                if result.ok:
                    raise ValueError("Expected to reproduce a failing core test")
                content = "[error] " + result.error

                def details(value):
                    d = json.loads(value.removeprefix("[error] "))
                    d.pop("next", None)
                    d.pop("recalled_note", None)
                    return d

                if details(content) != details(messages[-1]["content"]) or (
                    not inline and content != messages[-1]["content"]
                ):
                    raise ValueError("Core receipt changed")
                messages = [*messages[:-1], {**messages[-1], "content": content}]
        elif missing:
            annotated = {"assertions": {}}
            if inline:
                messages = feedback["revision"]
                if feedback["case"] == "file":
                    answer = project.test({"module": row["module"], "suite": "full"}, ctx)
                    if answer.ok or c.spec not in answer.error:
                        raise ValueError("Missing file not diagnosed")
                    messages = [*messages[:-1], {**messages[-1], "content": "[error] " + answer.error}]
        elif feedback.get("case") in ("failure", "with_edit"):
            annotated = {"assertions": feedback.get("assertions", {})}
            if inline:
                messages = feedback["revision"]
        else:
            annotated = assertion_lines(feedback, c.spec, receipt.content)
            if annotated == feedback:
                raise ValueError("Missing failing source line")
            if inline:
                content = "[error] " + json.dumps(annotated, ensure_ascii=False, separators=(",", ":"))
                messages = [*messages[:-1], {**messages[-1], "content": content}]
        info = {
            "turn": row["i"],
            "inline": inline,
            "original": q["sent"],
            "sent": digest(messages),
            "surface": q["surface"],
            "lines": len(annotated["assertions"]),
            "case": feedback.get("case", "assertion"),
        }
        if not key:
            if missing:
                return info
            check = vitest(source, project.workspace, [c.spec], details=True)
            if check.get("failures", {}).get(c.spec, 0) == 0 or check["error"] != feedback["error"]:
                raise ValueError("The failure did not reproduce")
            return info
        result = worker.agent.router.complete(messages, small=False, tools=tools)
        req = worker.trace.requests[-1]
        if req["sent"] != info["sent"] or req["surface"] != q["surface"]:
            raise ValueError("Replay request changed")
        calls = (result.assistant_message or {}).get("tool_calls") or []
        status = _try_patch(
            worker, project, ctx, c, calls, original, 2 if missing else receipt.content.count("expect(")
        )
        return {
            **info,
            **{k: req[k] for k in ("input", "cached", "output", "model")},
            "tools": [x["function"]["name"] for x in calls],
            "status": status,
            "fixed": status == "verified",
        }


def measure(
    folders, source, key=None, *, missing=False, dropped=False, lost_lookup=False, stale=False, pending=False
):
    n = 0
    samples = next(
        (
            select
            for flag, select in (
                (pending, _pending),
                (stale, _stale),
                (lost_lookup, _lost_lookup),
                (missing, _missing),
                (dropped, _dropped),
            )
            if flag
        ),
        _failures,
    )
    for folder in folders:
        for sample in samples(folder):
            for inline in ((False, True) if n % 2 == 0 else (True, False)) if key else (True,):
                yield {"arm": folder.name, **probe(folder, source, sample, inline=inline, key=key)}
            n += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("arms", nargs="+", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--pending", action="store_true", help="Replay a failing check before any implementation change"
    )
    mode.add_argument(
        "--stale", action="store_true", help="Compare a superseded opening with the same turn without it"
    )
    mode.add_argument(
        "--lost-lookup",
        action="store_true",
        help="Verify a restored implementation decision against the original files",
    )
    mode.add_argument("--dropped", action="store_true", help="Replay test failures dropped during compaction")
    mode.add_argument(
        "--missing",
        action="store_true",
        help="Replay interrupted test creation instead of assertion failures",
    )
    p.add_argument(
        "--live", action="store_true", help="Resend private test contexts to the original MiMo API"
    )
    args = p.parse_args()
    key = os.environ.pop("MIMO_API_KEY", None)
    if args.live and not key:
        p.error("Set MIMO_API_KEY for live replay")
    for row in measure(
        [f.resolve() for f in args.arms],
        args.source.resolve(),
        key if args.live else None,
        missing=args.missing,
        dropped=args.dropped,
        lost_lookup=args.lost_lookup,
        stale=args.stale,
        pending=args.pending,
    ):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
