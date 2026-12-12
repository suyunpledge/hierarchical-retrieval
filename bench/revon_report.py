"""Offline summaries for private Revon logs and the published, reduced receipts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REQUEST_FIELDS = (
    "input",
    "cached",
    "output",
    "common",
    "messages",
    "previous",
    "common_bytes",
    "sent",
    "common_id",
    "tools",
    "surface",
    "tools_changed",
    "options_changed",
    "tail",
    "full",
    "gap_ms",
    "same_socket",
    "elapsed_ms",
)


def reduce_run(rows, tag):
    """Keep numeric observations and tool names only, never messages, paths or test output."""
    for row in rows:
        item = {k: row[k] for k in ("i", "actor", "phase", "kind", "module", "checks", "ok", "limit")}
        item["run"] = tag
        item["calls"] = [c["tool"] for c in row["calls"]]
        item["failed_tools"] = [i + 1 for i, c in enumerate(row["calls"]) if not c["ok"]]
        item["tests"] = [c["count"] for c in row["runs"]]
        item["hidden"] = (row.get("audit") or {}).get("count")
        item["requests"] = []
        for req in row["requests"]:
            event = {k: req[k] for k in REQUEST_FIELDS if k in req}
            event["transient_errors"] = len(req["errors"])
            event["compactions"] = [
                {k: c[k] for k in ("before", "after", "target_chars", "committed")}
                for c in req["compactions"]
            ]
            item["requests"].append(event)
        yield item


def volume(reqs):
    total = sum(q["input"] for q in reqs)
    hits = sum(q["cached"] for q in reqs)
    return {
        "calls": len(reqs),
        "input": total,
        "cached": hits,
        "uncached": total - hits,
        "output": sum(q["output"] for q in reqs),
        "rate": hits / total if total else None,
    }


def flatten(rows):
    return [q for row in rows for q in row["requests"]]


def rolling(rows, width):
    rates = [volume(flatten(rows[i : i + width]))["rate"] for i in range(len(rows) - width + 1)]
    if not rates:
        return None
    return {
        "count": len(rates),
        "minimum": min(rates),
        "start": rows[rates.index(min(rates))]["i"],
        "at80": sum(v >= 0.8 for v in rates),
        "at90": sum(v >= 0.9 for v in rates),
    }


def continuity(rows):
    """Match each request to the previous one from the same Agent, including across tasks."""
    prev = {}
    for idx, row in enumerate(rows, 1):
        if row["i"] != idx or not row["requests"] or row["actor"] != "AB"[(idx - 1) % 2]:
            raise ValueError("Missing, repeated or reordered turn")
        actor = row["actor"]
        for j, q in enumerate(row["requests"], 1):
            old = prev.get(actor)
            if (
                type(q.get("cached")) is not int
                or not 0 <= q["cached"] <= q["input"]
                or not 0 <= q["common"] <= min(q["messages"], q["previous"])
            ):
                raise ValueError("Invalid receipt")
            same = q["common"] == q["previous"] > 0 and not q["tools_changed"] and not q["options_changed"]
            if same != q["full"] or q["previous"] != (old["messages"] if old else 0):
                raise ValueError("Inconsistent prefix evidence")
            if same and (
                not old.get("sent")
                or old["sent"] != q.get("common_id")
                or old["surface"] != q["surface"]
                or old["tools"] != q["tools"]
            ):
                raise ValueError("Mismatched message or tool hashes")
            yield row["i"], j, old, q
            prev[actor] = q


def compressed(q):
    return any(c["committed"] for c in q["compactions"])


def diagnostics(groups):
    """Do not join the last request of one run to the first of another."""
    buckets = defaultdict(list)
    last_zero = recovered = 0
    for rows in groups:
        pending = set()
        for i, _, old, q in continuity(rows):
            actor = rows[i - 1]["actor"]
            if actor in pending:
                recovered += int(q["cached"] > 0)
                pending.remove(actor)
            if not q["full"]:
                continue
            if not q["cached"]:
                pending.add(actor)
            buckets["all"].append(q)
            buckets["short" if q["input"] < 4000 else "long"].append(q)
            buckets["previous_lt4096" if old["input"] < 4096 else "previous_ge4096"].append(q)
            buckets["after_compaction" if compressed(old) else "ordinary"].append(q)
            buckets["under_200ms" if q["gap_ms"] < 200 else "longer_gap"].append(q)
        last_zero += len(pending)
    result = {}
    for name, reqs in buckets.items():
        zero = [q for q in reqs if q["cached"] == 0]
        result[name] = {
            "full": len(reqs),
            "zero": len(zero),
            "zero_tokens": sum(q["input"] for q in zero),
            "same_socket_zero": sum(q["same_socket"] is True for q in zero),
        }
    return {**result, "next_hit": recovered, "no_next": last_zero}


def summary(rows):
    reqs = flatten(rows)
    by_actor = {actor: [r for r in rows if r["actor"] == actor] for actor in "AB"}
    zeros = []
    pending = {}
    full = []
    for i, j, old, q in continuity(rows):
        actor = rows[i - 1]["actor"]
        if actor in pending:
            pending.pop(actor)["next_cached"] = q["cached"]
        if q["full"]:
            full.append(q)
            if q["cached"] == 0:
                event = {
                    "i": i,
                    "j": j,
                    "input": q["input"],
                    "previous_input": old["input"],
                    "common": q["common"],
                    "gap_ms": q["gap_ms"],
                    "same_socket": q["same_socket"],
                    "after_compaction": compressed(old),
                    "next_cached": None,
                }
                zeros.append(event)
                pending[actor] = event
    failed = {r["i"]: [k for k, v in r["checks"].items() if not v] for r in rows if not r["ok"]}
    if any(all(r["checks"].values()) != r["ok"] for r in rows):
        raise ValueError("Inconsistent task grade")
    calls = Counter(c for r in rows for c in r["calls"])
    return {
        **volume(reqs),
        "turns": len(rows),
        "passed": len(rows) - len(failed),
        "passed_except_ack": len(rows) - len(failed) + sum(keys == ["ack"] for keys in failed.values()),
        "checks": {
            key: [sum(r["checks"].get(key, False) for r in rows), sum(key in r["checks"] for r in rows)]
            for key in sorted({k for r in rows for k in r["checks"]})
        },
        "failures": failed,
        "tools": calls,
        "verified_code": sum(r["checks"].get("tested", False) and r["checks"]["hidden"] for r in rows),
        "audit_answers": sum(r["checks"].get("answer", False) for r in rows),
        "actors": {k: {"usage": volume(flatten(v)), "7": rolling(v, 7)} for k, v in by_actor.items()},
        "windows": {size: rolling(rows, size) for size in (1, 8, 12, 14, 24)},
        "compressed": volume([q for q in reqs if compressed(q)]),
        "full": volume(full),
        "zero_full": zeros,
        "other_zero": sum(not q["cached"] and not q["full"] for q in reqs),
    }


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", type=Path, nargs="+", help="Fresh run directories, or one reduced JSONL file"
    )
    parser.add_argument("--save", type=Path, help="New local file for reduced receipts")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in args.paths:
        if path.is_dir():
            rows = reduce_run(read(path / "turns.jsonl"), path.name)
        else:
            rows = read(path)
        for item in rows:
            groups[item["run"]].append(item)
    for tag, rows in groups.items():
        print(tag, json.dumps(summary(rows), ensure_ascii=False))
    print("complete_prefixes", json.dumps(diagnostics(groups.values())))
    if args.save:
        if not all(path.is_dir() for path in args.paths):
            parser.error("--save expects raw run directories")
        with args.save.open("x", encoding="utf8") as stream:
            for rows in groups.values():
                for row in rows:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
