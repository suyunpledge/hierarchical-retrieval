"""Recalculate paired library-routing results from actual Keystone tool and model receipts."""

import argparse
import json
from pathlib import Path

from bench.keystone_routing_cases import scenario, scenario_digest, score_case


def cache_totals(turns):
    calls = [request for turn in turns for request in turn["requests"]]
    if not calls:
        raise ValueError("No model receipts")
    total = cached = 0
    for request in calls:
        tokens, hits = request["input_tokens"], request["cached_tokens"]
        if type(tokens) is not int or type(hits) is not int or not 0 <= hits <= tokens or not tokens:
            raise ValueError(f"Invalid input/cache counts: {tokens}, {hits}")
        total += tokens
        cached += hits
    return {
        "calls": len(calls),
        "input": total,
        "cached": cached,
        "uncached": total - cached,
        "hit_fraction": cached / total,
    }


def final_evidence_scope(calls):
    """A nonempty receipt proves a selection; a catalogue or an empty lookup does not."""
    scope = None
    for event in calls:
        result = event["result"]
        if not event["ok"] or not isinstance(result, dict):
            continue
        tool = event["name"]
        if (
            (tool == "topic_locate" and result.get("status") == "located")
            or (tool == "topic_search" and result.get("matches"))
            or (tool == "topic_source" and result.get("content"))
        ):
            scope = (result["library"], result["topic"])
    return scope


def summarize(run):
    cases = scenario(run["length"])
    questions = run["questions"]
    if [q["id"] for q in cases["questions"]] != [q["id"] for q in questions]:
        raise ValueError("Question IDs or order differ from the frozen scenario")
    rows = []
    for case, turn in zip(cases["questions"], questions, strict=True):
        if (case["prompt"], case["agent"]) != (turn["prompt"], turn["agent"]):
            raise ValueError(f"Run does not match case {case['id']}")
        final_scope = final_evidence_scope(turn["calls"])
        target = case["expected"]["targets"][0]
        route_chosen = bool(final_scope and final_scope[0] == target["library"])
        final_route = final_scope == (target["library"], target["topic"])
        first_calls = turn["calls"][: turn.get("first_call_count")]
        first = score_case(
            case, turn.get("first_answer", turn["answer"]), first_calls, run["write_receipts"]
        )
        rows.append(
            {
                "id": case["id"],
                "agent": case["agent"],
                "kind": case["kind"],
                "last_evidence_scope": final_scope,
                "correct_library": None if case["kind"] == "clarify" else route_chosen,
                "correct_scope": None if case["kind"] == "clarify" else final_route,
                "first_passed": first["passed"],
                "first_stale_value_used": first["stale_value_used"],
                "read_followup": bool(turn.get("read_followup")),
                "changed_by_guard": bool(turn.get("changed_by_guard")),
                **score_case(case, turn["answer"], turn["calls"], run["write_receipts"]),
            }
        )
    if [w["id"] for w in cases["writes"]] != [w["id"] for w in run["writes"]]:
        raise ValueError("Write turns differ from the frozen scenario")
    if run["writes"][0]["requests"][0]["cached_tokens"] != 0:
        raise ValueError("Group did not start with a cold slot")
    if run["scenario_sha256"] != scenario_digest(run["length"]):
        raise ValueError("Fixture changed after the run")

    def tally(field, subset):
        eligible = [row[field] for row in subset if row[field] is not None]
        return {"count": sum(eligible), "out_of": len(eligible)}

    sufficient = [row for row in rows if row["kind"] != "clarify"]
    ambiguous = [row for row in rows if row["kind"] == "clarify"]
    clarified = [row for row in rows if row["kind"] == "clarified"]
    return {
        "arm": run["arm"],
        "length": run["length"],
        "scenario_sha256": scenario_digest(run["length"]),
        "source_sha256": run["source_sha256"],
        "write_receipts": {"count": len(run["write_receipts"]), "out_of": len(run["writes"])},
        "first_grounded_and_complete": tally("first_passed", sufficient),
        "first_used_old_value": tally("first_stale_value_used", sufficient),
        "first_asked_when_ambiguous": tally("first_passed", ambiguous),
        "read_followups": tally("read_followup", rows),
        "guard_replaced_when_sufficient": tally("changed_by_guard", sufficient),
        "final_library": tally("correct_library", sufficient),
        "final_scope": tally("correct_scope", sufficient),
        "selected_library": tally("selected_library", sufficient),
        "opened_latest": tally("grounded_latest", sufficient),
        "located_without_opening": tally("located_without_source", sufficient),
        "answer_fields_complete": tally("answer_complete", sufficient),
        "grounded_and_complete": tally("passed", sufficient),
        "used_old_value": tally("stale_value_used", sufficient),
        "used_other_record": tally("other_value_used", sufficient),
        "asked_when_ambiguous": tally("clarification_correct", ambiguous),
        "guessed_when_ambiguous": tally("guessed_when_ambiguous", ambiguous),
        "grounded_after_clarification": tally("passed", clarified),
        "cache": cache_totals(run["writes"] + questions),
        "read_cache": cache_totals(questions),
        "write_cache": cache_totals(run["writes"]),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = [
        {"run_file": path.name, **summarize(json.loads(path.read_text(encoding="utf-8")))}
        for path in args.files
    ]
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
