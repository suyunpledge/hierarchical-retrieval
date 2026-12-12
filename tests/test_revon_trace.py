import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.request import Request

import pytest

from bench.revon_report import diagnostics, reduce_run, summary
from bench.revon_trace import DIRECT, MODEL, Wire, compare, encode, signature


def wire(messages, **updates):
    fields = {
        "model": MODEL,
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "temperature": 0,
    }
    return signature(encode({**fields, **updates}))


def test_full_prefix_requires_exact_message_bytes_tools_and_options():
    start = [{"role": "user", "content": "核对配置"}]
    grew = start + [{"role": "assistant", "content": "OK"}]
    a, b = wire(start), wire(grew)
    first = compare(None, a)
    assert not first["full"]
    assert compare(a, b)["common_id"] == first["sent"]
    assert compare(a, b)["full"]
    same_fields = [{"content": "核对配置", "role": "user"}]
    assert start == same_fields
    assert not compare(a, wire(same_fields))["full"]
    assert not compare(a, wire(grew, temperature=0.1))["full"]
    changed = wire(grew, tools=[{"type": "function", "function": {"name": "edit_file"}}])
    assert compare(a, changed)["tools_changed"] and not compare(a, changed)["full"]
    assert not compare(b, a)["full"]


def test_encoder_or_forced_tool_choice_cannot_be_a_confirmed_hit():
    messages = [{"role": "user", "content": "确认"}]
    with pytest.raises(ValueError, match="encoder"):
        signature(json.dumps({"messages": messages}).encode())
    with pytest.raises(ValueError, match="autonomous"):
        wire(messages, tool_choice="required")


def interleaved():
    history = {"A": [], "B": []}
    raw = []
    for i, hits in enumerate((90, 70, 0, 80, 0, 50, 95), 1):
        actor = "AB"[(i - 1) % 2]
        previous = wire(history[actor]) if history[actor] else None
        history[actor].append({"role": "user", "content": str(i)})
        event = compare(previous, wire(history[actor]))
        req = dict(
            event,
            input=100,
            output=2,
            cached=hits,
            errors=[],
            compactions=[],
            gap_ms=50,
            same_socket=True,
            private="not published",
        )
        raw.append(
            {
                "i": i,
                "actor": actor,
                "requests": [req],
                "phase": 1,
                "kind": "note",
                "module": "freight",
                "checks": {"ack": i != 2, "saved": True},
                "ok": i != 2,
                "calls": [],
                "runs": [],
                "limit": 8000,
            }
        )
    return list(reduce_run(raw, "mock"))


def test_summary_tracks_the_same_agent_across_interleaving_and_successive_misses():
    rows = interleaved()
    assert "not published" not in str(rows)
    stats = summary(rows)
    assert stats["full"]["calls"] == 5
    assert stats["passed"] == 6 and stats["passed_except_ack"] == 7
    assert stats["checks"]["ack"] == [6, 7]
    assert [(q["i"], q["next_cached"]) for q in stats["zero_full"]] == [(3, 0), (5, 95)]
    assert stats["windows"][8] is None
    counts = diagnostics([rows[:3], rows])
    assert counts["all"] == {"full": 6, "zero": 3, "zero_tokens": 300, "same_socket_zero": 3}
    assert counts["next_hit"] == counts["no_next"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("common_id", "wrong"),
        ("previous", 2),
        ("messages", 0),
        ("surface", "other"),
        ("tools", 99),
        ("cached", None),
        ("cached", 101),
    ],
)
def test_inconsistent_receipts_are_rejected(field, value):
    rows = interleaved()
    rows[2]["requests"][0][field] = value
    with pytest.raises(ValueError):
        summary(rows)


def test_prefix_risk_groups_use_preceding_input_not_new_tokens_or_another_agent():
    rows = interleaved()[:3]
    rows[0]["requests"][0]["input"] = 4096
    stats = diagnostics([rows])
    assert stats["previous_ge4096"]["zero"] == 1
    assert stats["short"]["zero"] == 1
    assert summary(rows)["windows"][1]["minimum"] == 0


def test_transport_distinguishes_zero_from_missing_and_does_not_resend_or_log_bodies():
    session = MagicMock()
    response = session.post.return_value.__enter__.return_value
    response.status_code = 200
    response.raw = SimpleNamespace(connection=SimpleNamespace(sock=object()))
    wiretap = Wire(session, DIRECT)

    def send(messages, detail):
        req = Request(
            DIRECT + "/chat/completions",
            data=encode(
                {
                    "model": MODEL,
                    "messages": messages,
                    "tools": [{"type": "function", "function": {"name": "read_file"}}],
                }
            ),
            headers={"Authorization": "private header"},
        )
        response.content = encode(
            {
                "usage": {"prompt_tokens": 256, "completion_tokens": 5, "prompt_tokens_details": detail},
                "model": MODEL,
                "choices": [{"finish_reason": "stop"}],
            }
        )
        with wiretap.send(req, 2) as result:
            assert result.read() == response.content

    messages = [{"role": "user", "content": "private request"}]
    send(messages, {"cached_tokens": 128})
    messages.append({"role": "assistant", "content": "done"})
    with pytest.raises(ValueError, match="cache receipt"):
        send(messages, {})
    send(messages, {"cached_tokens": 0})
    assert session.post.call_count == 3
    assert len(wiretap.requests) == 2
    zero = wiretap.requests[1]
    assert zero["full"] and zero["previous"] == 1 and zero["cached"] == 0
    assert zero["same_socket"] and "private" not in str(wiretap.requests)
