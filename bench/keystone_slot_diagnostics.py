"""Read-only analysis of real, interleaved Keystone turn and llama.cpp request receipts.

Run: python -m bench.keystone_slot_diagnostics RESULTS.json [MORE_RESULTS.json ...]
First-request groups compare consecutive logical turns globally, on either slot.
The access signature is the ordered list of exposed tools and the default library
used by the host session, independent of any library chosen within a tool call.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from bench.keystone_routing_cases import scenario, scenario_digest
from bench.score_keystone_routing import summarize


def chronological_turns(run):
    plan = scenario(run["length"])
    if scenario_digest(run["length"]) != run["scenario_sha256"]:
        raise ValueError("Run and fixture digests differ")
    writes, questions = run["writes"], run["questions"]
    if len(writes) != len(plan["writes"]) or len(questions) != len(plan["questions"]):
        raise ValueError("Incomplete run")
    written = 0
    for spec, row in zip(plan["questions"], questions, strict=True):
        for i in range(written, spec["after_writes"]):
            source, actual = plan["writes"][i], writes[i]
            if (source["id"], source["agent"], source["library"]) != (
                actual["id"],
                actual["agent"],
                actual["library"],
            ):
                raise ValueError("Write order/binding changed")
            yield actual
        written = spec["after_writes"]
        if (spec["id"], spec["agent"]) != (row["id"], row["agent"]):
            raise ValueError("Question order/actor changed")
        yield row
    if written != len(writes):
        raise ValueError("Writes after final question")


def _count(bucket, request):
    tokens, cached, prefill, output = (
        request[k]
        for k in ("input_tokens", "cached_tokens", "prefill_tokens", "output_tokens")
    )
    if (
        any(type(v) is not int or v < 0 for v in (tokens, cached, prefill, output))
        or not tokens
        or tokens != cached + prefill
    ):
        raise ValueError("Invalid provider and runner KV telemetry")
    bucket.update(
        requests=1,
        input=tokens,
        cached=cached,
        uncached=tokens - cached,
        prefill=prefill,
        output=output,
    )


def _stat(bucket):
    return {
        **bucket,
        "cached_input_share": bucket["cached"] / bucket["input"]
        if bucket["input"]
        else None,
    }


def profile(turns, default, server):
    groups, changes, inside, slots = (defaultdict(Counter) for _ in range(4))
    total = Counter()
    finishes, stops = Counter(), Counter()
    elapsed = 0.0
    previous = None
    first_slot_requests = {}
    reasoning_seen = reasoning_tokens = 0
    trunc_seen = trunc_count = tool_fails = max_input = max_total = 0
    failed_writes = repeat_lookups = 0
    ids_seen = set()
    slot_assignment_errors = 0
    for turn in turns:
        requests = turn["requests"]
        if not requests:
            raise ValueError(f"{turn['id']}: missing requests")
        access = (tuple(turn["tools"]), turn.get("library", default))
        repaired_at = [
            attempt["previous_request_count"]
            for attempt in turn.get("repair_attempts", ())
        ]
        followed_at = [turn["first_request_count"]] if turn.get("read_followup") else []
        split_at = [*repaired_at, *followed_at]
        if any(
            type(i) is not int or not 0 < i < len(requests) for i in split_at
        ) or len(set(split_at)) != len(split_at):
            raise ValueError(f"{turn['id']}: invalid model-invocation boundaries")
        for i, req in enumerate(requests):
            if i:
                group = "within_turn"
                boundary = (
                    "repair_first"
                    if i in repaired_at
                    else "verification_first"
                    if i in followed_at
                    else "same_agent_run"
                )
                _count(inside[boundary], req)
            elif previous is None:
                group = "run_first"
            elif previous == access:
                group = "first_same_access"
            else:
                group = "first_changed_access"
                different = [
                    name
                    for name, a, b in zip(
                        ("tools", "default_library"), previous, access, strict=True
                    )
                    if a != b
                ]
                _count(changes["+".join(different)], req)
            _count(total, req)
            _count(groups[group], req)
            finishes[req["finish"]] += 1
            max_input = max(max_input, req["input_tokens"])
            max_total = max(max_total, req["input_tokens"] + req["output_tokens"])
            if "truncated" in req:
                if type(req["truncated"]) is not bool:
                    raise ValueError("Invalid context truncation flag")
                trunc_seen += 1
                trunc_count += req["truncated"]
            if "id_slot" in req:
                observed = req["id_slot"]
                first_slot_requests.setdefault(
                    observed,
                    {
                        "turn": turn["id"],
                        "request_position": i + 1,
                        "input": req["input_tokens"],
                        "cached": req["cached_tokens"],
                        "global_group": group,
                    },
                )
                role = "can_write" if "topic_note" in access[0] else "read_only"
                if (
                    server.get("slot_assignment")
                    and server["slot_assignment"][role] != observed
                ):
                    slot_assignment_errors += 1
                _count(slots[observed], req)
            if "reasoning_tokens" in req:
                if (
                    type(req["reasoning_tokens"]) is not int
                    or not 0 <= req["reasoning_tokens"] <= req["output_tokens"]
                ):
                    raise ValueError("Invalid reasoning token telemetry")
                reasoning_tokens += req["reasoning_tokens"]
                reasoning_seen += 1
            if "runner_task" in req:
                if req["runner_task"] in ids_seen:
                    raise ValueError("Duplicate runner task receipt")
                ids_seen.add(req["runner_task"])
        previous = access
        stops[turn["stop"]] += 1
        elapsed += turn["seconds"]
        tool_fails += sum(not c["ok"] for c in turn["calls"])
        failed_writes += len(repaired_at)
        repeat_lookups += len(followed_at)
    if sum(b["requests"] for b in groups.values()) != total["requests"]:
        raise ValueError("Request groups must partition the run")
    return {
        "overall": _stat(total),
        "request_groups": {k: _stat(v) for k, v in groups.items()},
        "changed_access_breakdown": {k: _stat(v) for k, v in changes.items()},
        "within_turn_breakdown": {k: _stat(v) for k, v in inside.items()},
        "recorded_slots": {k: _stat(v) for k, v in slots.items()},
        "first_request_by_recorded_slot": first_slot_requests,
        "reported_reasoning_tokens": {
            "requests_with_counter": reasoning_seen,
            "tokens": reasoning_tokens if reasoning_seen else None,
        },
        "request_finish_reasons": dict(finishes),
        "turn_stop_reasons": dict(stops),
        "tool_call_errors": tool_fails,
        "write_repair_runs": failed_writes,
        "read_followup_runs": repeat_lookups,
        "slot_assignment_mismatches": slot_assignment_errors,
        "runner_task_receipts": len(ids_seen),
        "context_truncation": {
            "observed": trunc_seen,
            "truncated": trunc_count if trunc_seen else None,
            "unobserved": total["requests"] - trunc_seen,
        },
        "largest_input": max_input,
        "largest_input_plus_output": max_total,
        "turn_seconds": round(elapsed, 3),
    }


def diagnose(run):
    result = profile(chronological_turns(run), run["libraries"][0], run["server"])
    score = summarize(run)
    for key in (
        "grounded_and_complete",
        "answer_fields_complete",
        "asked_when_ambiguous",
        "grounded_after_clarification",
        "used_old_value",
        "used_other_record",
    ):
        result.setdefault("quality", {})[key] = score[key]
    result["length"] = run["length"]
    result["server"] = run["server"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", nargs="+", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            {p.name: diagnose(json.loads(p.read_text("utf8"))) for p in args.files},
            indent=2,
            ensure_ascii=False,
        )
    )
