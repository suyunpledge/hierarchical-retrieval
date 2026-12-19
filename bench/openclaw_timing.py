"""Hold the tool trace fixed when comparing early and late history rebuilds.

Trusted private OpenClaw runs only. The optional live mode measures prompt
tokens for changed requests. Model replies are discarded and never executed.
A replay does not reproduce the original provider cache or a second live Agent.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import requests

from .openclaw_replay import (
    boundaries,
    digest,
    policy,
    valid_tool_pairs,
    _active_proofs,
    host_prefix,
    known_at_start,
)
from .revon_openclaw import Engineer, OpenClaw
from .revon_report import continuity, read
from .revon_trace import DIRECT, encode, fingerprint
from hierarchical_retrieval.revon_receipts import RecentCodePaths


def _archives(home):
    for sub in ("context-archives", "conversation-prefixes"):
        for p in (home / sub).glob("*.json"):
            yield json.loads(p.read_text("utf8"))["messages"]


def _steps(messages, requests):
    from .openclaw_replay import _extra

    steps = []
    prior = 0
    for k, q in enumerate(requests, 1):
        for extra in ([], _extra(k)) if k >= 9 else ([],):
            end = q["messages"] - len(extra)
            if prior < end <= len(messages) and digest(messages[:end] + extra) == q["sent"]:
                steps.append((end, extra))
                prior = end
                break
        else:
            return None
    return steps


def frozen(folder):
    from .openclaw_replay import prior_matches, current_pins

    if folder.name not in ("priced", "stable", "latest"):
        raise ValueError("Requires an adaptive price-aware run")
    known = {b["turn"]: b for b in boundaries(folder) if b["early"]}
    rows = list(read(folder / "turns.jsonl"))
    b = policy(folder.name)
    for i, j, prior, q in continuity(rows):
        if i not in known or j != 1 or not prior:
            continue
        row = rows[i - 1]
        qs = row["requests"]
        if not row.get("scoped_search") or any(w["options_changed"] or w["tools_changed"] for w in qs[1:]):
            continue
        archives = list(_archives(folder / row["actor"]))
        event = next(e for e in q["compactions"] if e["committed"])
        before = next(
            (
                m
                for m in archives
                if b.size(m) == event["before"]
                and prior_matches(m, q, prior)
                and m[-1]["role"] == "user"
                and m[-1]["content"].startswith(row["prompt"])
            ),
            None,
        )
        after, steps = next(((m, pairs) for m in archives if (pairs := _steps(m, qs))), (None, None))
        if not after or not before or before[-1] != after[q["messages"] - 1]:
            continue
        pins = current_pins(before)
        prefix = host_prefix(before, event)
        if not prefix or after[: len(prefix)] != prefix:
            continue
        fixed = before
        if folder.name == "latest":
            b.current_note = known_at_start(rows, i)
        start = q["messages"]
        sent = q["previous"]
        for k, w in enumerate(qs, 1):
            end, extra = steps[k - 1]
            active = after[start - 1 : end]
            if k > 1:
                fixed = fixed + after[steps[k - 2][0] : end]
            # Assume Revon defers through 24k under warm, low-pressure conditions.
            size = b.size(fixed)
            if size > 24000:
                fixed = b.compact(
                    fixed,
                    max_chars=7800,
                    pinned_contents=pins,
                    prefix_messages=prefix,
                    sent_messages=sent,
                    layout_fits=lambda _: True,
                )
            if not valid_tool_pairs(fixed) or not any(m == before[-1] for m in fixed):
                raise ValueError("Invalid fixed-path reconstruction")
            sent = len(fixed)
            evidence = list(_active_proofs(active))
            yield (
                fixed + extra,
                dict(
                    turn=i,
                    request=k,
                    actor=row["actor"],
                    sent=digest(fixed + extra),
                    actual=w["sent"],
                    surface=w["surface"],
                    actual_input=w["input"],
                    before=size,
                    fixed_chars=b.size(fixed + extra),
                    actual_chars=b.size(after[:end] + extra),
                    proofs=len(evidence),
                    retained=sum(p in fixed for p in evidence),
                ),
            )


def measure(folder, key=None):
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp, requests.Session() as client:
        root = Path(tmp)
        project = OpenClaw.__new__(OpenClaw)
        project.workspace = root / "repo"
        project.workspace.mkdir()
        project.task = None
        project.scoped_search = project.explicit_roots = project.explain_missing = True
        project.recent_paths = RecentCodePaths(project.workspace, root / "hr", "parcel")
        options = SimpleNamespace(
            tag=folder.name,
            endpoint=DIRECT,
            context_chars=6000,
            strategy="coding",
            guide_misses=True,
            adaptive=True,
        )
        worker = Engineer(root, project, "A", client, key or "offline", options)
        tools = worker.agent._tool_declarations()
        for messages, record in frozen(folder):
            if fingerprint(encode(tools)) != record["surface"]:
                raise ValueError("Tool declarations changed")
            if record["sent"] == record["actual"]:
                record["fixed_input"] = record["actual_input"]
            elif key:
                worker.agent.router.complete(messages, small=False, tools=tools)
                receipt = worker.trace.requests[-1]
                if any(receipt[k] != record[k] for k in ("surface", "sent")):
                    raise ValueError("Replayed prefix changed")
                record["fixed_input"] = receipt["input"]
                record["replay"] = {k: receipt[k] for k in ("input", "cached", "output", "model")}
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    parser.add_argument(
        "--live", action="store_true", help="Resend altered contexts for paid token measurement"
    )
    args = parser.parse_args()
    key = os.environ.pop("MIMO_API_KEY", None)
    if args.live and not key:
        parser.error("Set MIMO_API_KEY for live measurements")
    for row in measure(args.arm.resolve(), key if args.live else None):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
