"""Replay mid-task Revon compactions locally and verify the exact sent message hash."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from revon.compaction import ContextBudget
from revon.context_transaction import valid_tool_pairs
from revon.model import sanitize_messages

from hierarchical_retrieval.keystone_prefix import _MemoryBudget, _receipt
from hierarchical_retrieval.revon_coding import project_coding, recover_first_lookup

from .revon_report import continuity, read
from .revon_trace import encode, fingerprint


def digest(messages):
    return fingerprint(b", ".join(map(encode, sanitize_messages(messages, "openai"))))


def host_prefix(messages, event):
    """A common prefix in the result can include optional opening exchanges.

    The pinned Revon setup starts with system and project rules. A newly
    created conversation also pins its environment at the front. A resumed
    text-only history can have the environment after those old turns.
    Never pin the optional registration just because it survived in the run.
    """
    shared = event["preserved_prefix_messages"]
    if (
        shared < 2
        or len(messages) < 3
        or messages[0].get("role") != "system"
        or messages[1].get("role") != "user"
        or not messages[1]["content"].startswith("Project guidance snapshot:")
    ):
        return []
    envelope = messages[2]["role"] == "user" and messages[2]["content"].startswith("[运行环境]\n")
    return messages[:3] if envelope and shared >= 3 else messages[:2]


def _extra(step):
    # Revon's last two turns and final wrap-up use transient messages, absent
    # from the checkpoint. Match each against the actual wire before using it.
    from revon.loop import Agent

    state = SimpleNamespace(
        _step_ceiling=10,
        limits=SimpleNamespace(wrap_up_on_limit=True, max_steps=10),
        _STEP_BUDGET_MIN=Agent._STEP_BUDGET_MIN,
    )
    hint = Agent._STEP_BUDGET_SUMMARY if step == 11 else Agent._step_budget_reminder(state, step)
    return [{"role": "user", "content": hint}] if hint else []


def prior_matches(messages, q, prior):
    count = q["previous"]
    if count != prior["messages"] or count <= 0 or count > len(messages):
        return False
    return digest(messages[:count]) == prior["sent"] or any(
        digest(messages[: count - 1] + _extra(k)) == prior["sent"] for k in (9, 10, 11)
    )


def current_pins(messages):
    # The same words can occur in an older, plain text-only history item.
    # The host pins the new task *including* its current contract.
    envelope = next(
        (
            m["content"]
            for m in reversed(messages)
            if m["role"] == "user" and m["content"].startswith("[运行环境]\n")
        ),
        None,
    )
    return (messages[-1]["content"], envelope) if envelope else (messages[-1]["content"],)


def known_at_start(rows, turn):
    """Reconstruct only named library revisions acknowledged before this turn."""
    revisions = {}
    for r in rows[: turn - 1]:
        for call in r["calls"]:
            if call["tool"] == "topic_note" and call["ok"]:
                doc = call["receipt"]
                key = doc["library"], doc["topic"], doc["source"]
                revisions[key] = max(revisions.get(key, 0), doc["revision"])
    return lambda key, revision: revisions.get(key) == revision


def _active_proofs(active):
    calls = {}
    for msg in active:
        for fn in msg.get("tool_calls") or ():
            calls[fn["id"]] = fn
        if msg["role"] == "tool":
            proof = _receipt(calls.get(msg["tool_call_id"]), msg)
            if proof and proof[0] in ("current", "earliest"):
                yield msg


def _description(native, messages, active, proofs):
    return dict(
        messages=len(messages),
        chars=native.size(messages),
        sent=digest(messages),
        pairs=valid_tool_pairs(messages),
        whole=messages[-len(active) :] == active,
        receipts=sum(p in messages for p in proofs),
    )


def inspect(native, messages, task, prior, q, event, *, scoped, current_note=None):
    prefix = host_prefix(messages, event)
    n = len(prefix)
    if not n or not prior_matches(messages, q, prior):
        return
    user = next(
        (
            i
            for i in range(len(messages) - 1, n - 1, -1)
            if messages[i]["role"] == "user" and messages[i]["content"].startswith(task["prompt"])
        ),
        None,
    )
    if user is None:
        return
    active = messages[user:]
    proofs = list(_active_proofs(active))
    if not proofs:
        return
    target = event["target_chars"]
    # A stalled run can invalidate the previous conversation checkpoint. The
    # host then appends a fresh task envelope *after* the text-only history.
    envelopes = [
        m["content"]
        for m in messages[:user]
        if m["role"] == "user" and m["content"].startswith("[运行环境]\n")
    ]
    pins = {active[0]["content"], envelopes[-1] if envelopes else prefix[-1]["content"]}
    variants = {}
    for name, protect in [("standard", False), ("preserve", True), ("economy", True)]:
        proposed = project_coding(
            native,
            messages,
            prefix,
            pins,
            target,
            q["previous"],
            valid_tool_pairs,
            scoped_checks=scoped,
            protect_evidence=protect,
            compact_writes=name == "economy",
        )
        if proposed is None:
            proposed = native.compact(
                messages,
                max_chars=target,
                prefix_messages=prefix,
                sent_messages=q["previous"],
                pinned_contents=tuple(pins),
                layout_fits=lambda _: True,
            )
        variants[name] = _description(native, proposed, active, proofs)
        if name == "economy":
            recovered = recover_first_lookup(
                native, messages, proposed, pins, q["previous"], target, valid_tool_pairs
            )
            variants["recover"] = _description(native, recovered, active, proofs)
            packed = recover_first_lookup(
                native, messages, proposed, pins, q["previous"], target, valid_tool_pairs, pack_successes=True
            )
            variants["pack"] = _description(native, packed, active, proofs)
    if current_note:
        guard = policy("latest")
        guard.current_note = current_note
        guarded = guard.compact(
            messages,
            max_chars=target,
            pinned_contents=tuple(pins),
            prefix_messages=prefix,
            sent_messages=q["previous"],
            layout_fits=lambda _: True,
        )
        variants["latest"] = _description(native, guarded, active, proofs)
    matches = [k for k, v in variants.items() if v["sent"] == q["sent"] and v["chars"] == event["after"]]
    if matches:
        return dict(
            target=target,
            base_chars=native.size(prefix + [m for m in messages[n:user] if m["content"] in pins] + active),
            active=len(active),
            proofs=len(proofs),
            matched=matches,
            prior=prior["sent"],
            sent=q["sent"],
            **variants,
        )


def replay(folder):
    native = ContextBudget()
    archives = defaultdict(list)
    for actor in "AB":
        for path in (folder / actor / "context-archives").glob("*.json"):
            messages = json.loads(path.read_text("utf8"))["messages"]
            archives[actor, native.size(messages)].append(messages)
    scoped = folder.name in (
        "focused",
        "focused6",
        "paths",
        "paths6",
        "economy",
        "economy6",
        "priced",
        "priced6",
        "stable",
        "stable6",
        "latest",
        "latest6",
    )
    rows = list(read(folder / "turns.jsonl"))
    for task in rows:
        qs = task["requests"]
        for j, q in enumerate(qs[1:], 1):
            for event in q["compactions"]:
                if not event["committed"]:
                    continue
                for messages in archives[task["actor"], event["before"]]:
                    hit = inspect(
                        native,
                        messages,
                        task,
                        qs[j - 1],
                        q,
                        event,
                        scoped=scoped,
                        current_note=known_at_start(rows, task["i"]),
                    )
                    if hit:
                        yield dict(turn=task["i"], request=j + 1, **hit)
                        break


def boundaries(folder):
    """Distinguish timing changes from changes to a compressed request.

    This comparison holds the *instant of compaction* fixed. It cannot
    determine what the provider would have charged for a different request.
    """
    if folder.name not in ("dynamic", "guarded", "focused", "paths", "economy", "priced", "stable", "latest"):
        return
    rows = list(read(folder / "turns.jsonl"))
    b = policy(folder.name)
    native = b.native
    for i, j, prior, q in continuity(rows):
        r = rows[i - 1]
        applied = r.get("applied", r["limit"])
        if j != 1 or not prior or not applied or applied >= 12000:
            continue
        if folder.name == "latest":
            b.current_note = known_at_start(rows, i)
        for e in q["compactions"]:
            if not e["committed"]:
                continue
            for path in (folder / r["actor"] / "context-archives").glob("*.json"):
                m = json.loads(path.read_text("utf8"))["messages"]
                if (
                    native.size(m) != e["before"]
                    or not prior_matches(m, q, prior)
                    or m[-1]["role"] != "user"
                    or not m[-1]["content"].startswith(r["prompt"])
                ):
                    continue
                pins = current_pins(m)
                prefix = host_prefix(m, e)
                if not prefix:
                    continue
                variants = [
                    b.compact(
                        m,
                        max_chars=limit,
                        pinned_contents=pins,
                        prefix_messages=prefix,
                        sent_messages=q["previous"],
                        layout_fits=lambda _: True,
                    )
                    for limit in (e["target_chars"], 7800)
                ]
                selected, fixed = variants
                if native.size(selected) != e["after"] or digest(selected) != q["sent"]:
                    continue
                yield dict(
                    turn=i,
                    before=e["before"],
                    target=e["target_chars"],
                    after=e["after"],
                    early=e["before"] <= 24000,
                    sent=q["sent"],
                    fixed_chars=native.size(fixed),
                    fixed_sent=digest(fixed),
                    same=digest(fixed) == q["sent"],
                )
                break


def policy(name):
    if name == "latest":
        name = "stable"
    b = _MemoryBudget(ContextBudget(max_chars=12000), valid_tool_pairs)
    b.coding = True
    b.scoped_checks = name in ("focused", "paths", "economy", "priced", "stable")
    b.protect_evidence = name in ("paths", "economy", "priced", "stable")
    b.compact_writes = name in ("economy", "priced", "stable")
    b.recover_lookup = name in ("priced", "stable")
    b.pack_successes = name == "stable"
    return b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", action="store_true", help="Match first requests of new tasks")
    parser.add_argument("arm", type=Path, nargs="+")
    args = parser.parse_args()
    for arm in args.arm:
        for row in (boundaries if args.boundaries else replay)(arm):
            print(json.dumps(dict(arm=arm.name, **row)))


if __name__ == "__main__":
    main()
