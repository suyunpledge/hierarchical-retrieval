"""Offline checks for the live benchmark. No provider calls or credentials."""

from types import SimpleNamespace

import pytest

pytest.importorskip("keystone.loop")

from bench.keystone_mimo_memory import HOLDOUT, Session, grade, record, scenario


def test_concrete_unverified_reply_gets_one_autonomous_check(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_HOME", str(tmp_path))
    session = Session.__new__(Session)
    session.home = tmp_path
    session.trace = SimpleNamespace()
    session.history = []
    prompts = []

    def run(prompt, history):
        prompts.append(prompt)
        session.trace.requests.append({"input": len(prompt)})
        return SimpleNamespace(stopped="done", text="旧址|旧码" if len(prompts) == 1 else "新址|新码")

    session.agent = SimpleNamespace(run=run)
    question = "刚才我指的是梧桐样机，给我目前那两项。"
    row = session.run(question, verify=True)
    assert len(prompts) == len(row["requests"]) == 2
    assert question in prompts[1] and "topic_" not in prompts[1]
    assert row["first_answer"] == "旧址|旧码" and row["answer"] == "新址|新码"
    # A plausible pair alone is still not evidence.
    assert not grade(row | {"kind": "resolved"}, HOLDOUT, 0, 1)["verified"]


def test_graded_interleaving_separates_current_from_earliest_and_ungrounded():
    turns = list(scenario(HOLDOUT))
    assert len(turns) == 56
    kind, subject, version, _ = turns[26]
    assert (kind, subject, version) == ("resolved", 0, 1)
    _, _, _, latest = record(HOLDOUT, subject, version)
    _, _, _, earliest = record(HOLDOUT, subject, 0)
    row = {"kind": kind, "answer": latest, "calls": []}
    result = grade(row, HOLDOUT, subject, version)
    assert result["correct"] and not result["stale"] and not result["verified"]
    row["answer"] = earliest
    result = grade(row, HOLDOUT, subject, version)
    assert result["stale"] and not result["correct"]
