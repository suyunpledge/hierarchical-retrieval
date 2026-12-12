"""Offline checks for the live benchmark. No provider calls or credentials."""

import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("keystone.loop")

from bench import keystone_mimo_memory as bench
from bench.keystone_mimo_memory import HOLDOUT, Session, grade, record, scenario


@pytest.mark.parametrize("draft", ["旧址|旧码", "最早登记的是旧址，签收码是旧码。"])
def test_concrete_unverified_reply_gets_one_autonomous_check(tmp_path, monkeypatch, draft):
    monkeypatch.setenv("KEYSTONE_HOME", str(tmp_path))
    session = Session.__new__(Session)
    session.home = tmp_path
    session.trace = SimpleNamespace()
    session.history = []
    prompts = []

    def run(prompt, history):
        prompts.append(prompt)
        session.trace.requests.append({"input": len(prompt)})
        return SimpleNamespace(stopped="done", text=draft if len(prompts) == 1 else "新址|新码")

    session.agent = SimpleNamespace(run=run)
    question = "刚才我指的是梧桐样机，给我目前那两项。"
    row = session.run(question, verify=True)
    assert len(prompts) == len(row["requests"]) == 2
    assert question in prompts[1] and "topic_" not in prompts[1]
    assert row["first_answer"] == draft and row["answer"] == "新址|新码"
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


def test_paired_replay_isolates_the_two_libraries_and_balances_order(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_HOME", "original")
    created = []
    order = []

    class StubSession:
        def __init__(self, root, actor, tag, key, limit, *, shared_rules, link_revisions):
            assert link_revisions == shared_rules
            created.append((root, actor, tag, limit, shared_rules))
            self.actor, self.tag = actor, tag
            self.trace = SimpleNamespace(client=SimpleNamespace(close=lambda: None))
            self.agent = tag

        def run(self, prompt, verify):
            assert verify
            order.append(self.tag + self.actor)
            os.environ["KEYSTONE_HOME"] = self.tag
            return {
                "prompt": prompt,
                "answer": "已存",
                "calls": [],
                "requests": [{"input": 50, "cached": 13}],
            }

    enabled = []
    monkeypatch.setattr(bench, "Session", StubSession)
    monkeypatch.setattr(bench, "enable_memory_prefix", enabled.append)
    args = SimpleNamespace(
        output=tmp_path / "test.json",
        paired_baseline=tmp_path / "baseline.json",
        tag="P",
        turns=4,
        shared_rules=True,
        link_revisions=True,
        context_chars=2000,
        keep_prefix=True,
        verify=True,
    )
    bench._run(args, bench.VALIDATION, "offline")
    assert os.environ["KEYSTONE_HOME"] == "original"
    assert created[0][0] == created[1][0] != created[2][0] == created[3][0]
    assert [s[-1] for s in created] == [True, True, False, False]
    assert order == ["PXA", "PYA", "PYB", "PXB", "PYA", "PXA", "PXB", "PYB"]
    assert enabled == ["PX", "PX"]
    assert json.loads(args.output.read_text("utf8")) == json.loads(args.paired_baseline.read_text("utf8"))
    with pytest.raises(FileExistsError):
        bench._run(args, bench.VALIDATION, "offline")
    args.paired_baseline = args.output
    with pytest.raises(ValueError):
        bench._run(args, bench.VALIDATION, "offline")
