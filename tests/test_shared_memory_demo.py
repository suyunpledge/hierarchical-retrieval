import pytest

from examples.keystone_shared_memory import TOPIC, pending_source, verify

OLD, NEW = "218304", "632071"


@pytest.fixture
def traces():
    def event(name, args, library, **result):
        return {
            "tool": name,
            "ok": True,
            "args": {"topic": TOPIC, **args},
            "result": {"topic": TOPIC, "library": library, **result},
        }

    hit = {"message_id": 7, "revision": 2, "quote": f"更正为 {NEW}"}
    return {
        "writer": [
            {"events": [event("topic_note", {"text": code}, "ops", revision=n)]}
            for n, code in enumerate((OLD, NEW), 1)
        ],
        "shared": [
            {
                "history_messages": 0,
                "answer": NEW,
                "events": [
                    event("topic_search", {"library": "ops"}, "ops", matches=[hit]),
                    event(
                        "topic_source",
                        {"library": "ops", "message_id": 7},
                        "ops",
                        message_id=7,
                        revision=2,
                        content=f"更正为 {NEW}",
                    ),
                ],
            }
        ],
        "isolated": [
            {
                "history_messages": 0,
                "answer": "NO_RECORD",
                "events": [event("topic_search", {}, "lab", matches=[])],
            }
        ],
    }


def test_fresh_reader_searches_then_opens_current_source(traces):
    assert all(verify(traces, OLD, NEW).values())


def test_correct_answer_does_not_validate_a_source_read_before_search(traces):
    traces["shared"][0]["events"].reverse()
    checks = verify(traces, OLD, NEW)
    assert checks["shared_search_selected_library"] and checks["shared_answer_used_only_latest_code"]
    assert not checks["shared_reader_opened_corrected_source"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("library", "lab"),
        ("topic", "另一个话题"),
        ("message_id", 8),
        ("revision", 1),
        ("content", OLD),
    ],
)
def test_opened_source_must_agree_with_the_current_search_hit(traces, field, value):
    traces["shared"][0]["events"][1]["result"][field] = value
    assert not verify(traces, OLD, NEW)["shared_reader_opened_corrected_source"]


def test_failed_search_does_not_count_as_evidence(traces):
    traces["shared"][0]["events"][0]["ok"] = False
    checks = verify(traces, OLD, NEW)
    assert (
        not checks["shared_search_selected_library"] and not checks["shared_reader_opened_corrected_source"]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("library", "ops"),
        ("matches", [{"message_id": 11}]),
        ("topic", "另一个话题"),
    ],
)
def test_no_record_requires_an_empty_search_in_the_isolated_library(traces, field, value):
    traces["isolated"][0]["events"][0]["result"][field] = value
    assert not verify(traces, OLD, NEW)["isolated_reader_got_no_records"]


def test_isolated_agent_must_not_have_the_code_in_its_prompt(traces):
    traces["isolated"][0]["prompt"] = f"查找柜台 {NEW}"
    assert not verify(traces, OLD, NEW)["isolated_reader_got_no_records"]


def test_summarized_hit_triggers_only_the_latest_unread_source(traces):
    search, source = traces["shared"][0]["events"]
    search["result"]["matches"].append({"message_id": 3, "revision": 1, "quote": OLD})
    assert pending_source([search]) == 7
    assert pending_source([source, search]) == 7
    assert pending_source([search, source]) is None


def test_empty_or_wrong_library_hits_never_trigger_a_followup(traces):
    search = traces["shared"][0]["events"][0]
    search["result"]["library"] = "lab"
    assert pending_source([search]) is None
    assert pending_source(traces["isolated"][0]["events"]) is None
