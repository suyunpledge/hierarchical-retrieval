from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest
from hierarchical_retrieval.core import implicit_followup, scene_evidence
from hierarchical_retrieval.core.implicit_followup import _focus
from hierarchical_retrieval.core.topic_workspace import TopicConflict, TopicWorkspaceStore


def _commit_from_process(root, agent, topic, revision, cursor_revision):
    store = TopicWorkspaceStore(root, agent_id=agent)
    try:
        store.append_turn(
            "team",
            topic,
            agent,
            "完成",
            expected_revision=revision,
            expected_workspace_revision=cursor_revision,
            include_messages=False,
        )
        return "committed"
    except TopicConflict:
        return "conflict"


def test_independent_processes_commit_disjoint_topics_and_reject_stale_shared_turn(tmp_path):
    a = TopicWorkspaceStore(tmp_path, agent_id="a")
    b = TopicWorkspaceStore(tmp_path, agent_id="b")
    a.open_topic("team", "校对", position="第二节")
    b.open_topic("team", "编译", position="验收")
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        writes = [
            pool.submit(_commit_from_process, tmp_path, member, topic, 0, 1)
            for member, topic in (("a", "校对"), ("b", "编译"))
        ]
        assert [job.result(timeout=45) for job in writes] == ["committed", "committed"]
        assert a.route("team", "继续当前内容。")["topic"] == "校对"
        assert b.route("team", "继续当前内容。")["topic"] == "编译"

        a_version = a.list_topics("team")["workspace_revision"]
        b_version = b.open_topic("team", "校对")["workspace_revision"]
        writes = [
            pool.submit(_commit_from_process, tmp_path, member, "校对", 1, version)
            for member, version in (("a", a_version), ("b", b_version))
        ]
        assert sorted(job.result(timeout=45) for job in writes) == ["committed", "conflict"]
    assert a.snapshot("team", "校对")["revision"] == b.snapshot("team", "校对")["revision"] == 2
    assert a.snapshot("team", "校对")["position"] == "第二节"
    assert b.snapshot("team", "校对")["position"] == ""
    b.add_note("team", "校对", "截止日更正为周六。")
    with pytest.raises(TopicConflict, match="topic changed"):
        a.append_turn("team", "校对", "截止日？", "周五。", expected_revision=2)
    assert a.snapshot("team", "校对")["messages"][-1]["content"] == "截止日更正为周六。"


def test_request_ids_and_unresolved_questions_are_scoped_to_each_cursor(tmp_path):
    stores = [TopicWorkspaceStore(tmp_path, agent_id=member) for member in (None, "a", "b")]
    default, a, b = stores
    for name in ("论文", "工具", "展览"):
        a.open_topic("team", name, position="审稿表 / 第二节")
    question = "回到之前那个审稿表，接下来核什么？"
    assert a.route("team", question, request_id="1", fingerprint="A")["status"] == "clarify"
    for other, marker in ((default, "D"), (b, "B")):
        assert other.list_topics("team")["pending"] is None
        assert other.replay("team", "1", question, fingerprint="A") is None
        other.add_note("team", "工具", marker, request_id="1", fingerprint=marker)
        assert other.route("team", marker, request_id="1", fingerprint=marker)["status"] == "replay"
    reopened = TopicWorkspaceStore(tmp_path, agent_id="a")
    assert reopened.replay("team", "1", question, fingerprint="A")["status"] == "clarify"
    assert reopened.list_topics("team")["pending"]["question"] == question
    assert [m["content"] for m in reopened.snapshot("team", "工具")["messages"]] == ["D", "B"]


def test_agent_reading_focus_tracks_own_last_turn_with_shared_source_and_corrections(tmp_path):
    default, a, b = [TopicWorkspaceStore(tmp_path, agent_id=member) for member in (None, "a", "b")]
    text = "第8章\n她走向门口。\n他走向窗口。"
    default.attach_source("team", "书", text, source="读本")
    fact = "这个人随后又去了哪里"
    for rev, (store, scene, edition) in enumerate(
        (
            (default, "她走向门口。", "original"),
            (a, "他走向窗口。", "original"),
            (b, "她走向门口。", "latest"),
        ),
        1,
    ):
        store.append_turn(
            "team",
            "书",
            "刚才那一幕。" + fact + "？",
            "已答。",
            expected_revision=rev,
            reading_focus={"scene": scene, "edition": edition, "source_revision": 1},
        )
    b.add_note("team", "书", "最新稿把门口更正为前厅。")
    for store, scene, edition in (
        (default, "她走向门口。", "original"),
        (a, "他走向窗口。", "original"),
        (b, "她走向门口。", "latest"),
    ):
        with store._session() as db:
            assert _focus(db, "team", "书", 1, store.agent_id) == (scene, edition)
            assert scene_evidence.question_bookmark(db, "team", fact, agent_id=store.agent_id) == (
                text,
                scene,
            )
    a.append_turn("team", "书", "另一个普通问题", "已答。", expected_revision=5)
    with a._session() as db:
        assert _focus(db, "team", "书", 1, "a") == ("", "")
        assert _focus(db, "team", "书", 1, "b") == ("她走向门口。", "latest")


def test_semantic_anchor_rechecks_shared_sources_after_a_concurrent_upload(tmp_path, monkeypatch):
    a = TopicWorkspaceStore(tmp_path, agent_id="reader")
    b = TopicWorkspaceStore(tmp_path, agent_id="editor")
    b.attach_source("team", "甲", "第1章\n她推开门口的木箱。", source="甲")
    a.open_topic("team", "甲")
    observed = []

    def embedding_finished(*args, **kwargs):
        b.attach_source("team", "乙", "第2章\n她推开门口的木箱。", source="乙")
        return "她推开门口的木箱"

    def capture(*args, **kwargs):
        observed.append(kwargs["semantic_anchor"])
        return None

    monkeypatch.setattr(scene_evidence, "paraphrase_anchor", embedding_finished)
    monkeypatch.setattr(implicit_followup, "resolve", capture)
    a.route("team", "回到推开木箱的那一幕。后来做了什么？", hot_prefix=True)
    assert observed == [""]


@pytest.mark.parametrize("request_id", [None, "source:topic-and-entry"])
def test_shared_attachment_is_idempotent_across_agents_and_default_store(tmp_path, request_id):
    readers = [TopicWorkspaceStore(tmp_path, agent_id=name) for name in ("writer", "reviewer", None)]
    for reader in readers:
        added = reader.attach_source(
            "team", "归档", "第1章\n档案编号 HARBOR-292。", source="cc_123456789abc", request_id=request_id
        )
        assert added["revision"] == 1
    snapshot = readers[1].snapshot("team", "归档", include_events=True)
    assert len(snapshot["events"]) == 1
    assert all(r.list_topics("team")["current"] is None for r in readers)
    if request_id is not None:
        with pytest.raises(TopicConflict):
            readers[1].attach_source(
                "team", "归档", "正文被替换", source="cc_123456789abc", request_id=request_id
            )
