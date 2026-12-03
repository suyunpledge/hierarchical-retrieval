"""Check SQLite crash recovery and acknowledgements returned after a different agent writes."""

import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context

import pytest

from hierarchical_retrieval.core.topic_workspace import (
    TopicConflict,
    TopicWorkspaceStore,
)


def _exit_during_write(path, committed):
    store = TopicWorkspaceStore(path, agent_id="writer")
    if not committed:
        # _append builds its answer after updating the events, head and quote index,
        # but still inside the write transaction.
        store._snapshot = lambda *args, **kwargs: os._exit(41)
    store.add_note("team", "shipment", "old-A14", request_id="change", include_messages=False)
    os._exit(42)


@pytest.mark.parametrize("committed", [False, True])
def test_process_exit_and_retry_preserves_one_event_and_its_receipt(tmp_path, committed):
    peer = TopicWorkspaceStore(tmp_path, agent_id="reviewer")
    process = get_context("spawn").Process(target=_exit_during_write, args=(tmp_path, committed))
    process.start()
    try:
        process.join(timeout=30)
        assert process.exitcode == (42 if committed else 41)
    finally:
        if process.is_alive():
            process.terminate()
            process.join()

    assert peer.snapshot("team", "shipment")["revision"] == int(committed)
    assert bool(peer.search("team", "shipment", "old-A14")) is committed
    writer = TopicWorkspaceStore(tmp_path, agent_id="writer")
    if not committed:
        assert writer.add_note("team", "shipment", "old-A14", request_id="change")["revision"] == 1
    peer.add_note("team", "shipment", "new-B29", request_id="change")
    retry = writer.add_note("team", "shipment", "old-A14", request_id="change")
    assert retry["revision"] == 1
    assert retry["head_revision"] == 2
    assert [m["content"] for m in retry["messages"]] == ["old-A14"]
    receipt = writer.add_note("team", "shipment", "old-A14", request_id="change", include_messages=False)
    assert receipt["revision"] == 1
    head = peer.snapshot("team", "shipment")
    assert [m["content"] for m in head["messages"]] == ["old-A14", "new-B29"]
    hits = peer.search("team", "shipment", "new-B29")
    assert peer.source_message("team", "shipment", hits[0]["message_id"])["revision"] == 2


@pytest.mark.parametrize("actor", [None, "writer"])
def test_idempotency_key_cannot_confirm_a_different_operation(tmp_path, actor):
    store = TopicWorkspaceStore(tmp_path, agent_id=actor)
    store.add_note("w", "t", "same", request_id="id")
    with pytest.raises(TopicConflict, match="operation"):
        store.append_turn("w", "t", "same", "reply", expected_revision=1, request_id="id")
    assert store.snapshot("w", "t")["revision"] == 1
    assert store.add_note("w", "t", "same", request_id="id")["revision"] == 1


@pytest.mark.parametrize("updated", [{"source": "other-file"}, {"wire_content": "Friday"}])
def test_retry_cannot_replace_the_resolved_correction_or_its_provenance(tmp_path, updated):
    store = TopicWorkspaceStore(tmp_path, agent_id="writer")
    initial = {"request_id": "id", "source": "file", "wire_content": "Monday"}
    store.add_note("w", "t", "Yes, that one.", **initial)
    with pytest.raises(TopicConflict, match="note input"):
        store.add_note("w", "t", "Yes, that one.", **(initial | updated))
    assert store.add_note("w", "t", "Yes, that one.", **initial)["messages"][0]["content"] == "Monday"


def test_retry_does_not_attribute_later_file_or_bookmark_to_the_prior_event(tmp_path):
    store = TopicWorkspaceStore(tmp_path, agent_id="writer")
    store.add_note("w", "t", "first", source="file A", request_id="a")
    store.open_topic("w", "t", source="different open file", position="new desk")
    before_peer_write = store.add_note("w", "t", "first", source="file A", request_id="a")
    assert (before_peer_write["revision"], before_peer_write["source"]) == (1, "file A")
    assert "new desk" not in before_peer_write["breadcrumb"]
    store.add_note("w", "t", "updated", source="file B", request_id="b")
    old = store.add_note("w", "t", "first", source="file A", request_id="a")
    assert (old["source"], old["revision"], old["head_revision"]) == ("file A", 1, 2)
    assert "new desk" not in old["breadcrumb"]
    head = store.snapshot("w", "t")
    assert (head["source"], head["position"]) == ("file B", "new desk")


@pytest.mark.parametrize("key", [None, "attach"])
def test_shared_attachment_retry_acknowledges_its_source_revision(tmp_path, key):
    a, b = (TopicWorkspaceStore(tmp_path, agent_id=name) for name in ("a", "b"))
    a.attach_source("w", "t", "manual", source="handbook", request_id=key)
    b.add_note("w", "t", "updated")
    receipt = b.attach_source("w", "t", "manual", source="handbook", request_id=key)
    assert receipt["revision"] == 1
    assert receipt["head_revision"] == 2
    assert b.snapshot("w", "t")["revision"] == 2


def _retry_response(path, finish_reason):
    store = TopicWorkspaceStore(path, agent_id="operator")
    answer = "partial" if finish_reason == "length" else "complete"
    store.append_turn(
        "w",
        "t",
        "new question",
        answer,
        request_id="shared-key",
        finish_reason=finish_reason,
        expected_revision=1,
        include_messages=False,
    )
    return store.replay("w", "shared-key", "new question")


def test_concurrent_migration_and_first_response_retry_preserve_finish_reason(tmp_path):
    # Original schema and a real pre-migration answer. The old database never
    # recorded whether the provider sent stop or length.
    with closing(sqlite3.connect(tmp_path / "topic_workspaces.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE topic_events(workspace TEXT NOT NULL, topic TEXT NOT NULL, revision INTEGER NOT NULL,
                kind TEXT NOT NULL, user TEXT NOT NULL, assistant TEXT, wire_content TEXT, source TEXT,
                request_id TEXT, fingerprint TEXT, PRIMARY KEY(workspace,topic,revision), UNIQUE(workspace,request_id));
            CREATE TABLE topic_branches(workspace TEXT NOT NULL, topic TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 0, position TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '',
                PRIMARY KEY(workspace,topic));
            INSERT INTO topic_branches(workspace,topic,revision) VALUES ('w','t',1);
            INSERT INTO topic_events(workspace,topic,revision,kind,user,assistant,request_id)
                VALUES ('w','t',1,'turn','old question','old answer','old-key');
        """)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        retries = [pool.submit(_retry_response, tmp_path, reason) for reason in ("length", "stop")]
        first, second = (f.result(timeout=45) for f in retries)
    assert first == second
    assert (first["assistant"], first["finish_reason"]) in {("partial", "length"), ("complete", "stop")}
    assert first["revision"] == 2
    reopened = TopicWorkspaceStore(tmp_path, agent_id="operator")
    assert reopened.replay("w", "shared-key", "new question") == first
    old = TopicWorkspaceStore(tmp_path).replay("w", "old-key", "old question")
    assert old["assistant"] == "old answer" and old.get("finish_reason") is None


@pytest.mark.parametrize("actor", [None, "writer"])
def test_truncated_response_survives_restart_and_retry_under_the_same_key(tmp_path, actor):
    store = TopicWorkspaceStore(tmp_path, agent_id=actor)
    store.append_turn("w", "t", "q", "part", expected_revision=0, finish_reason="length", request_id="id")
    reopened = TopicWorkspaceStore(tmp_path, agent_id=actor)
    reopened.append_turn(
        "w", "t", "q", "part two", expected_revision=0, finish_reason="stop", request_id="id"
    )
    replay = reopened.replay("w", "id", "q")
    assert (replay["assistant"], replay["finish_reason"], replay["revision"]) == ("part", "length", 1)
