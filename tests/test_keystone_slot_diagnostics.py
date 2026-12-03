import pytest

from bench.keystone_routing_cases import scenario, scenario_digest
from bench.keystone_slot_diagnostics import chronological_turns, profile


def row(name, tools, library=None, calls=1):
    result = {
        "id": name,
        "tools": tools,
        "requests": [
            {
                "input_tokens": 20,
                "cached_tokens": i,
                "prefill_tokens": 20 - i,
                "output_tokens": 2,
                "finish": "stop",
            }
            for i in range(calls)
        ],
        "calls": [],
        "seconds": 0.1,
        "stop": "final",
    }
    if library is not None:
        result["library"] = library
    return result


def test_turn_order_includes_interleaved_writes():
    s = scenario(12)
    run = {
        "length": 12,
        "scenario_sha256": scenario_digest(12),
        "writes": s["writes"],
        "questions": s["questions"],
    }
    order = [i["id"] for i in chronological_turns(run)]
    assert order[:10] == [*[f"w{i:02d}" for i in range(1, 9)], "q01", "q02"]
    assert order[order.index("q05") - 1] == "w09"
    assert order[order.index("q08") - 1] == "w10"
    assert len(order) == len(set(order)) == 22


def test_partition_records_initial_followups_and_access_changes():
    write = ["topic_search", "topic_note"]
    read = ["topic_search"]
    a = row("a", write, "default", 3)
    a["repair_attempts"] = [{"previous_request_count": 2}]
    b = row("b", write, "default", 1)
    c = row("c", write, "custom", 2)
    d = row("d", read, calls=3)
    d["first_request_count"] = 1
    d["read_followup"] = {"prompt": "verify"}
    e = row("e", write, "default")
    stats = profile([a, b, c, d, e], "default", {})
    assert stats["overall"]["requests"] == 10
    assert {k: v["requests"] for k, v in stats["request_groups"].items()} == {
        "run_first": 1,
        "first_same_access": 1,
        "first_changed_access": 3,
        "within_turn": 5,
    }
    assert {k: v["requests"] for k, v in stats["changed_access_breakdown"].items()} == {
        "default_library": 1,
        "tools+default_library": 1,
        "tools": 1,
    }
    assert {k: v["requests"] for k, v in stats["within_turn_breakdown"].items()} == {
        "same_agent_run": 3,
        "verification_first": 1,
        "repair_first": 1,
    }
    assert stats["context_truncation"] == {
        "observed": 0,
        "truncated": None,
        "unobserved": 10,
    }


def test_bad_counter_or_boundary_is_rejected():
    a = row("a", ["read"], calls=2)
    a["requests"][0]["prefill_tokens"] = 2
    with pytest.raises(ValueError, match="KV telemetry"):
        profile([a], "default", {})
    a["requests"][0]["prefill_tokens"] = 20
    a["repair_attempts"] = [{"previous_request_count": 2}]
    with pytest.raises(ValueError, match="boundaries"):
        profile([a], "default", {})


def test_slot_receipts_and_truncation():
    a = row("a", ["read"], calls=2)
    for i, r in enumerate(a["requests"]):
        r.update(id_slot=1, runner_task=10 + i, truncated=bool(i))
    stats = profile([a], "x", {"slot_assignment": {"read_only": 1}})
    assert stats["recorded_slots"][1]["requests"] == 2
    assert (
        stats["runner_task_receipts"] == 2 and stats["slot_assignment_mismatches"] == 0
    )
    assert stats["context_truncation"] == {
        "observed": 2,
        "truncated": 1,
        "unobserved": 0,
    }
