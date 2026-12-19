"""Offline comparison of OpenClaw receipts. Only compact, validated fields leave a run."""

import argparse
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from .openclaw_workload import schedule, dataset_name
from .revon_report import compressed, continuity, diagnostics, flatten, read, reduce_run, summary, volume
from .revon_trace import MODEL


def fees(usage):
    """CNY list rates for MiMo-V2.6-Flash. Include output and all misses."""
    cached = usage["cached"]
    input_fee = Decimal(usage["uncached"] * 100 + 2 * cached) / 100_000_000
    output_fee = Decimal(2 * usage["output"]) / 1_000_000
    return {
        "input_cny": f"{input_fee:.8f}",
        "output_cny": f"{output_fee:.8f}",
        "total_cny": f"{input_fee + output_fee:.8f}",
    }


def _clean(tag, path):
    if not re.fullmatch("[a-zA-Z0-9_-]+", tag):
        raise ValueError("Use a short public label")
    for raw in read(path / "turns.jsonl"):
        row = next(reduce_run([raw], tag))
        row["dataset"] = dataset_name(raw)
        for k in ("first", "next_limit"):
            row[k] = raw[k]
        row["applied"] = raw.get("applied", row["limit"])
        row["held"] = raw.get("held", False)
        row["path_hints"] = sum(bool(c.get("receipt", {}).get("prior_edits")) for c in raw["calls"])
        row["older_path_hints"] = sum(bool(c.get("receipt", {}).get("change")) for c in raw["calls"])
        row["test_quote_revisions"] = [
            r["recalled_note"]["revision"] for r in raw["runs"] if r.get("recalled_note")
        ]
        row["hidden_failures"] = (raw.get("audit") or {}).get("failures")
        row["note_recheck"] = bool(raw.get("note_recheck"))
        row["scoped_search"] = bool(raw.get("scoped_search"))
        errors = [str(c.get("error", "")) for c in raw["calls"] if not c.get("ok")]
        row["guard_denials"] = sum("Protected configuration requires edit_config" in e for e in errors)
        row["scope_rejections"] = sum("Search only inside the assigned directory" in e for e in errors)
        if row["kind"] in ("audit", "note") and "handoff" in raw:
            if row["kind"] == "audit" or "note_recheck" in raw:
                row["released"] = raw["handoff"] is not None
        row["suite_ok"] = [r["ok"] for r in raw["runs"]]
        if row["kind"] in ("test", "implement"):
            # A deliberate red test against the old file is not an incorrect edit.
            row["after_edit"] = next((r["ok"] for r in raw["runs"] if r["files"] != raw["before"]), None)
        row["model"] = MODEL
        if any(q["model"] != MODEL or not q.get("cache_fields") for q in raw["requests"]):
            raise ValueError("Missing cache receipt or unsupported pricing model")
        yield row


def validate(rows):
    if len(rows) != 48:
        raise ValueError("Expected all 48 turns, including failures")
    limits = {}
    for i, (r, task) in enumerate(zip(rows, schedule(rows[0]["dataset"])), 1):
        if r["i"] != i or any(r[k] != v for k, v in task.items() if k != "prompt"):
            raise ValueError(f"Unexpected task {i}")
        if r["model"] != MODEL or not r["requests"]:
            raise ValueError("No priced observation")
        agent = r["actor"]
        if (
            limits.get(agent, r["limit"]) != r["limit"]
            or r["applied"] not in (None, r["limit"])
            or (r["held"] and r["applied"] is not None)
            or any(type(r[k]) is not int or not 8000 <= r[k] <= 12000 for k in ("limit", "next_limit"))
        ):
            raise ValueError("Inconsistent budget within a conversation")
        limits[agent] = r["next_limit"]
        for q in r["requests"]:
            if (
                any(type(q[k]) is not int for k in ("input", "cached", "output"))
                or not 0 <= q["cached"] <= q["input"]
                or q["input"] == 0
                or q["output"] < 0
            ):
                raise ValueError("Invalid usage receipt")


def priced(requests):
    usage = volume(requests)
    return {**usage, **fees(usage)}


def _early_rebuild(row):
    return bool(
        row["applied"]
        and row["applied"] < 12000
        and any(c["committed"] and c["before"] <= 24000 for c in row["requests"][0]["compactions"])
    )


def stats(rows):
    validate(rows)
    result = summary(rows)
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["kind"]].extend(r["requests"])
    short = [r for r in rows if r["applied"] and r["applied"] < 12000]
    changed = [r for r in rows if r["phase"] > 0]
    notes = [r for r in rows if r["kind"] == "note"]
    audits = [r for r in rows if r["kind"] == "audit"]
    reqs = flatten(rows)
    cold = [q for q in reqs if q["cached"] == 0]
    cost = fees(result)
    result.update(
        **cost,
        per_pass_cny=(f"{Decimal(cost['total_cny']) / result['passed']:.8f}" if result["passed"] else None),
        zero_inputs=volume(cold)["input"],
        zero_after_compaction=sum(compressed(q) for q in cold),
        by_task={k: priced(qs) for k, qs in tasks.items()},
        applied_below_12k=len(short),
        held_brief=[r["i"] for r in rows if r["held"]],
        path_hints=sum(r["path_hints"] for r in rows),
        older_path_hints=sum(r.get("older_path_hints", 0) for r in rows),
        test_quote_turns=[r["i"] for r in rows if r.get("test_quote_revisions")],
        guard_denials=sum(r.get("guard_denials", 0) for r in rows),
        scope_rejections=sum(r.get("scope_rejections", 0) for r in rows),
        note_rechecks=[r["i"] for r in rows if r.get("note_recheck")],
        withheld=[r["i"] for r in rows if r.get("released") is False],
        first_note_passed=sum(r["ok"] and not r.get("note_recheck") for r in notes),
        final_note_passed=sum(r["ok"] for r in notes),
        verified_handoffs=sum(r["ok"] for r in audits),
        both_quotes=sum(all(r["checks"].get(k) for k in ("current", "earliest")) for r in audits),
        checked_answer=sum(bool(r["checks"].get("answer")) for r in audits if r["checks"].get("tested")),
        checked_audits=sum(bool(r["checks"].get("tested")) for r in audits),
        success_on_red=[
            r["i"] for r in audits if not r["checks"].get("tested") and r["checks"].get("answer")
        ],
        confirmed_versions=sum(
            all(r["checks"].get(k) for k in ("current", "earliest", "answer")) for r in audits
        ),
        handoffs_after_correction=sum(r["ok"] and r["phase"] > 0 for r in audits),
        lookup_tools=sum(
            r["calls"].count(k) for r in rows for k in ("find_files", "grep", "list_dir", "file_outline")
        ),
        early_compaction=[r["i"] for r in short if _early_rebuild(r)],
        after_corrections={
            k: [sum(r["checks"].get(k, False) for r in changed), sum(k in r["checks"] for r in changed)]
            for k in ("current", "earliest", "answer", "hidden")
        },
        attempts=sum(len(r["tests"]) for r in rows),
        first_run_passed=sum(bool(r["suite_ok"] and r["suite_ok"][0]) for r in rows),
        first_edited_test_passed=sum(r["kind"] == "test" and r.get("after_edit") is True for r in rows),
        first_implementation_passed=sum(
            r["kind"] == "implement" and r.get("after_edit") is True for r in rows
        ),
        transient_errors=sum(q["transient_errors"] for q in reqs),
    )
    return result


def compare(left, right):
    """Separate volume changes from number of model calls, at each identical ticket."""
    validate(left)
    validate(right)
    if left[0]["dataset"] != right[0]["dataset"]:
        raise ValueError("Do not pair different decisions")
    before, after = priced(flatten(left)), priced(flatten(right))
    calls = Decimal(0)
    for a, b in zip(left, right):
        old, new = a["requests"], b["requests"]
        calls += (len(new) - len(old)) * Decimal(volume(old)["input"]) / len(old)
    delta = after["input"] - before["input"]
    output_delta = after["output"] - before["output"]
    return {
        "input_delta": delta,
        "via_request_count": round(calls),
        "via_mean_request_length": delta - round(calls),
        "uncached_delta": after["uncached"] - before["uncached"],
        "output_delta": output_delta,
        # With P total, U uncached and O output, fee in 1e-8 CNY is 2P+98U+200O.
        "max_extra_uncached_for_equal_or_lower_cost": (-2 * delta - 200 * output_delta) // 98,
        "total_delta_cny": str(Decimal(after["total_cny"]) - Decimal(before["total_cny"])),
    }


def split_pair(fixed, adaptive):
    """Charge both arms from the first actual rebuild at a reduced budget.

    This separates pre-existing differences without claiming that the later
    agent decisions, wait times or provider cache were controlled.
    """
    result = compare(fixed, adaptive)
    for group in (fixed, adaptive):
        # The discount bound depends on the full prefix flag and tool hashes.
        for _ in continuity(group):
            pass
    if any(t["limit"] != 12000 for t in fixed):
        raise ValueError("Expected a fixed 12k reference")
    cut = next(
        (
            i
            for i, row in enumerate(adaptive)
            if row["applied"] and row["applied"] < 12000 and compressed(row["requests"][0])
        ),
        len(adaptive),
    )

    def section(lo, hi):
        summaries = []
        for g in (fixed, adaptive):
            subset = g[lo:hi]
            requests = flatten(subset)
            misses = [q["input"] for q in requests if q["full"] and not q["cached"]]
            # An upper bound, deliberately including even the newly appended
            # tokens. This discount is never applied to reported charges.
            potential = Decimal(98 * sum(misses)) / 100_000_000
            summaries.append(
                dict(
                    **priced(requests),
                    passed=sum(t["ok"] for t in subset),
                    full_zeroes=len(misses),
                    full_zero_inputs=sum(misses),
                    max_full_zero_discount_cny=f"{potential:.8f}",
                )
            )
        return summaries

    result["first_reduced_rebuild"] = cut + 1 if cut < len(adaptive) else None
    result["before"] = section(0, cut) if cut else None
    result["from_rebuild"] = section(cut, len(adaptive)) if cut < len(adaptive) else None
    # A smaller target may yield the same messages after a necessary
    # compaction. Report the first move *inside* the 24k hot limit too.
    early = next((i for i, row in enumerate(adaptive) if _early_rebuild(row)), len(adaptive))
    result["first_early"] = early + 1 if early < len(adaptive) else None
    result["before_early"] = section(0, early) if early else None
    result["from_early"] = section(early, len(adaptive)) if early < len(adaptive) else None
    result["all"] = section(0, len(adaptive))
    return result


def timing_summary(rows, measured):
    """Reconcile a complete frozen replay with the live arm. Never mix its cache receipts into fees."""
    validate(rows)
    seen = set()
    actual = delayed = proofs = retained = 0
    for sample in measured:
        i, j = sample["turn"], sample["request"]
        if (
            type(i) is not int
            or not 1 <= i <= len(rows)
            or type(j) is not int
            or not 1 <= j <= len(rows[i - 1]["requests"])
            or (i, j) in seen
        ):
            raise ValueError("Duplicate or unknown request in replay")
        row = rows[i - 1]
        q = row["requests"][j - 1]
        if (sample["actual"], sample["actual_input"], sample["surface"], sample["actor"]) != (
            q["sent"],
            q["input"],
            q["surface"],
            row["actor"],
        ):
            raise ValueError("Replay does not match the live request")
        fixed = sample["fixed_input"]
        receipt = sample.get("replay", {})
        if (
            type(fixed) is not int
            or fixed < 1
            or (sample["sent"] == q["sent"] and (fixed != q["input"] or receipt))
            or (
                sample["sent"] != q["sent"]
                and (receipt.get("input") != fixed or receipt.get("model") != MODEL)
            )
        ):
            raise ValueError("Missing or incompatible delayed measurement")
        if not 0 <= sample["retained"] <= sample["proofs"]:
            raise ValueError("Invalid evidence count")
        seen.add((i, j))
        actual += q["input"]
        delayed += fixed
        proofs += sample["proofs"] > 0
        retained += 0 < sample["proofs"] == sample["retained"]
    turns = sorted({i for i, j in seen})
    if not seen or len(seen) != sum(len(rows[i - 1]["requests"]) for i in turns):
        raise ValueError("Incomplete frozen turn")
    saved = delayed - actual
    return dict(
        turns=turns,
        requests=len(seen),
        delayed_input=delayed,
        actual_input=actual,
        saved=saved,
        delayed_with_all_quotes=retained,
        actual_with_quotes=proofs,
        estimated_fraction=saved / (volume(flatten(rows))["input"] + saved),
        max_extra_uncached_same_output=saved // 49,
    )


def ledger(groups, archive):
    """Reconcile live arms and paid probes separately, never charging an unchanged replay twice."""
    if set(groups) != set(archive["routing"]) or not set(archive["timing"]) <= set(groups):
        raise ValueError("Supply all experiment arms for this replay archive")
    for group in groups.values():
        validate(group)
    for name, samples in archive["timing"].items():
        timing_summary(groups[name], samples)
    probes = (
        "decision",
        "decision44",
        "feedback",
        "missing",
        "dropped",
        "restore",
        "stale",
        "restore43",
        "pending",
        "quote",
    )
    categories = {
        "development": archive["development_requests"],
        "decisions": [q for name in probes for q in archive[name]],
        "timing": [s["replay"] for samples in archive["timing"].values() for s in samples if s.get("replay")],
        "recheck": flatten(archive["recheck"]),
        "handoff": [q for batch in archive["handoff_decisions"].values() for q in batch],
    }
    for receipts in categories.values():
        for q in receipts:
            if (
                q.get("model") != MODEL
                or any(type(q.get(k)) is not int for k in ("input", "cached", "output"))
                or not 0 <= q["cached"] <= q["input"]
                or q["input"] < 1
                or q["output"] < 0
            ):
                raise ValueError("Invalid supplemental usage receipt")
    if priced(categories["development"]) != archive["development_usage"]:
        raise ValueError("Development receipts disagree with the recorded subtotal")
    # Validate full-prefix flags per Agent before aggregating unrelated runs.
    cache = diagnostics(groups.values())
    categories["main"] = [q for group in groups.values() for q in flatten(group)]
    return {
        "categories": {k: priced(batch) for k, batch in categories.items()},
        "total": priced([q for batch in categories.values() for q in batch]),
        "main_cache": cache,
    }


def table(summaries):
    """Keep the price denominator, zeroes and failed turns visible together."""
    lines = [
        "| 组别 | 请求 | 总输入 | 未缓存 | 输出 | 命中率 | 8 轮最低 | 达 90% 窗口 | 输入费 ¥ | 总费 ¥ | 每道严格通过 ¥ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    grades = [
        "| 组别 | 现行原话 | 最早原话 | 两版数值均对 | 测试通过且交接正确 | 首次改实现通过 | 首次改测试通过 | 严格通过 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError("Use simple run labels for Markdown output")
        w = s["windows"][8]
        per_pass = f"{Decimal(s['per_pass_cny']):.6f}" if s["per_pass_cny"] else "—"
        lines.append(
            f"| `{name}` | {s['calls']} | {s['input']:,} | {s['uncached']:,} | {s['output']:,} | "
            f"{s['rate']:.2%} | {w['minimum']:.2%} | {w['at90']}/{w['count']} | "
            f"{Decimal(s['input_cny']):.6f} | {Decimal(s['total_cny']):.6f} | {per_pass} |"
        )
        current, earliest = ("/".join(map(str, s["checks"].get(k, (0, 0)))) for k in ("current", "earliest"))
        grades.append(
            f"| `{name}` | {current} | {earliest} | {s['confirmed_versions']}/12 | "
            f"{s['verified_handoffs']}/12 | {s['first_implementation_passed']}/12 | "
            f"{s['first_edited_test_passed']}/12 | {s['passed']}/48 |"
        )
    return "\n".join([*lines, "", *grades])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="NAME=private-directory or a reduced JSONL")
    parser.add_argument("--save", type=Path, help="New file for reduced private runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--table", action="store_true", help="Print Markdown tables instead of full JSON")
    mode.add_argument("--timing", type=Path, help="Verify matched replay records in replay.json")
    mode.add_argument("--ledger", type=Path, help="Recalculate live and supplemental costs from replay.json")
    mode.add_argument(
        "--pair",
        nargs=2,
        metavar=("FIXED", "ADAPTIVE"),
        help="Compare two runs before and from the first smaller rebuild",
    )
    args = parser.parse_args()
    groups = defaultdict(list)
    for arg in args.runs:
        if "=" in arg:
            name, path = arg.split("=", 1)
            groups[name].extend(_clean(name, Path(path)))
        else:
            if args.save:
                parser.error("Only private runs can be reduced")
            for row in read(Path(arg)):
                groups[row["run"]].append(row)
    if not groups:
        parser.error("No receipts")
    summaries = {name: stats(group) for name, group in groups.items()}
    if args.pair:
        if not set(args.pair) <= set(groups) or len(set(args.pair)) != 2:
            parser.error("Specify two distinct run labels from the supplied receipts")
        print(json.dumps(split_pair(*(groups[k] for k in args.pair)), indent=2))
    elif args.ledger:
        print(json.dumps(ledger(groups, json.loads(args.ledger.read_text(encoding="utf8"))), indent=2))
    elif args.timing:
        entries = json.loads(args.timing.read_text(encoding="utf8"))["timing"]
        if not entries or not set(entries) <= set(groups):
            parser.error("Supply the timing records and their corresponding live arms")
        for name, points in entries.items():
            print(name, json.dumps(timing_summary(groups[name], points)))
    elif args.table:
        print(table(summaries))
    else:
        references = {}
        for name, group in groups.items():
            print(name, json.dumps(summaries[name], ensure_ascii=False))
            ref = references.setdefault(group[0]["dataset"], name)
            if ref != name:
                print(f"{name} vs {ref}", json.dumps(compare(groups[ref], group), ensure_ascii=False))
    if args.save:
        with args.save.open("x", encoding="utf8") as out:
            for group in groups.values():
                for row in group:
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
