import json
from types import SimpleNamespace

import pytest

from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.revon_receipts import (
    RecentCodePaths,
    checked_handoff,
    checked_note,
    missing_note_followup,
)


def event(name, args, result, ok=True):
    return dict(type="tool_completed", tool=name, ok=ok, run_id="id", args=args, result=json.dumps(result))


def run(*events):
    return SimpleNamespace(events=list(events), run_id="id", stopped="final", text="verified")


def check(**overrides):
    return event("run_tests", dict(module="format", suite="full"), {"ok": True, "count": 5, **overrides})


def write(path="src/time.ts"):
    return event("edit_file", {"path": path}, "changed")


def test_acknowledge_exactly_one_confirmed_save_for_the_requested_scope_and_text():
    expected = dict(library="team", topic="clock", source="style", text="  keep this exact")
    args = {k: expected[k] for k in ("topic", "source", "text")}
    doc = dict(library="team", topic="clock", source="style", revision=2)
    saved = event("topic_note", args, doc)
    assert checked_note(run(saved), **expected) == "verified"
    assert checked_note(run(saved, saved), **expected) is None
    assert checked_note(run(), **expected) is None
    for change in [
        dict(text="keep this exact"),
        dict(library="ops"),
        dict(source="size"),
        dict(topic="time"),
    ]:
        assert checked_note(run(saved), **{**expected, **change}) is None
    for change in [dict(only=1, error=False), dict(revision=True), dict(topic="date"), dict(_retained={})]:
        assert checked_note(run(event("topic_note", args, {**doc, **change})), **expected) is None
    assert checked_note(run(dict(saved, ok=False)), **expected) is None
    assert checked_note(run(dict(saved, run_id="peer")), **expected) is None


def test_only_an_explicit_save_without_any_tool_attempt_can_request_a_receipt():
    usage = {"type": "usage", "run_id": "id"}
    final = run(usage)
    assert missing_note_followup(final, requested=True) is None
    final.steps = []
    assert missing_note_followup(final) is None
    assert missing_note_followup(final, requested=True)
    for rejected in [
        [],
        [dict(usage, run_id="other")],
        [usage, write()],
        [usage, event("topic_note", {}, "", False)],
        [usage, dict(usage, type="tool_blocked")],
        [usage, dict(usage, type="tool_call")],
    ]:
        final.events = rejected
        assert missing_note_followup(final, requested=True) is None
    final.events = [usage]
    final.steps = [SimpleNamespace(tool="topic_note")]
    assert missing_note_followup(final, requested=True) is None
    final.steps = []
    final.stopped = "unknown_outcome"
    assert missing_note_followup(final, requested=True) is None


def test_test_gated_reply_rejects_missing_failed_foreign_or_stale_receipts():
    good = check()
    assert checked_handoff(run(write(), good), "format") == "verified"
    assert checked_handoff(run(good, write()), "format") is None
    assert checked_handoff(run(good, check(ok=False)), "format") is None
    assert checked_handoff(run(check(ok=False), good), "format") == "verified"
    assert checked_handoff(run(good), "other") is None
    assert checked_handoff(run(good), "format", "other") is None
    for e in [
        dict(good, run_id="other"),
        dict(good, ok=False),
        dict(good, result="ok"),
        check(count=0),
        check(count=True),
        check(checks={"ok": False}),
        check(checks={"ok": True, "error": "unexpected failure"}),
        check(checks={"ok": True, "failures": False}),
        check(checks={"ok": True, "count": 0}),
        check(errors=["failed"]),
        dict(good, result='{"ok":false,"ok":true,"count":1}'),
        dict(good, result='{"ok":true,"count":1,"checks":{"ok":false,"ok":true}}'),
        check(_retained={}),
    ]:
        assert checked_handoff(run(e), "format") is None
    unfinished = run(good)
    unfinished.stopped = "max_steps"
    assert checked_handoff(unfinished, "format") is None


@pytest.fixture
def team(tmp_path):
    pytest.importorskip("revon.loop")
    from revon.policy import Policy, ReadScope
    from revon.tools import ToolContext, build_builtin_registry

    work = tmp_path / "repo"
    (work / "src").mkdir(parents=True)
    for name in ("src/time.ts", "src/other.ts", ".private.ts"):
        (work / name).write_text("export const n=1", encoding="utf8")
    store = tmp_path / "store"
    paths = RecentCodePaths(work, store, "tasks")

    def make(name, *, index=paths, library="ops", deny=False):
        reg = build_builtin_registry(expose=("read_file", "topic_*"))
        register_memory_tools(reg, store, "tasks", library=library, agent_id=name, recent_paths=index)
        policy = Policy(workspace=work, read_scope=ReadScope.WORKSPACE, deny=["read_file"] if deny else [])
        ctx = ToolContext(workspace=work, policy=policy)
        tools = {s.name: s.handler for s in reg.visible()}

        def call(tool, **kwargs):
            result = tools[tool](kwargs, ctx)
            assert result.ok
            return json.loads(result.content)

        return SimpleNamespace(registry=reg.clone(), workspace=work, _run_id="id", call=call)

    author = make("A")
    author.call("topic_note", text="紧凑时长切到三秒", topic="计时", source="紧凑时长")
    args = {"query": "紧凑时长"}
    quote = author.call("topic_recall", **args)
    assert quote["status"] == "found"
    return paths, author, make, event("topic_recall", args, quote)


def test_peer_sees_only_the_prior_relative_path_on_a_fresh_current_lookup(team):
    paths, author, make, lookup = team
    peer = make("B")
    paths.observe(author, run(lookup, write(), check()))
    peer.call("topic_note", text="紧凑时长改为六秒", topic="计时", source="紧凑时长")
    result = peer.call("topic_recall", query="紧凑时长")
    assert result["prior_edits"] == ["src/time.ts"]
    assert result["content"] == "紧凑时长改为六秒" and "三秒" not in str(result)
    old = peer.call("topic_recall", query="紧凑时长", version="earliest")
    assert old["content"] == "紧凑时长切到三秒" and "prior_edits" not in old
    denied = make("C", deny=True)
    assert "prior_edits" not in denied.call("topic_recall", query="紧凑时长")
    other = make("D", library="private")
    other.call("topic_note", text="紧凑时长十秒", topic="计时", source="紧凑时长")
    assert "prior_edits" not in other.call("topic_recall", query="紧凑时长")
    (author.workspace / "src/time.ts").unlink()
    assert "prior_edits" not in peer.call("topic_recall", query="紧凑时长")


def test_revision_hint_requires_a_verified_older_edit_and_authorized_path(team):
    paths, author, make, lookup = team
    paths.flag_revisions = True
    peer = make("B")
    paths.observe(author, run(lookup, write(), check()))
    assert "change" not in peer.call("topic_recall", query="紧凑时长")
    peer.call("topic_note", topic="计时", source="另一来源", text="另加一条")
    assert "change" not in peer.call("topic_recall", query="紧凑时长")
    peer.call("topic_note", topic="计时", source="紧凑时长", text="紧凑时长改成九秒")
    doc = peer.call("topic_recall", query="紧凑时长")
    assert "更正" in doc["change"] and "三秒" not in str(doc)
    assert "change" not in peer.call("topic_recall", query="紧凑时长", version="earliest")
    assert "change" not in make("C", deny=True).call("topic_recall", query="紧凑时长")


def test_failed_test_evidence_is_exactly_one_revalidated_current_quote(team):
    from hierarchical_retrieval.revon_receipts import checked_current_quote

    _, author, _, lookup = team
    doc = json.loads(lookup["result"])

    def still_current(key, rev):
        return key == ("ops", "计时", "紧凑时长") and rev == doc["revision"]

    def quote(*events, current=still_current):
        return checked_current_quote(events, run_id="id", current_note=current)

    evidence = quote(lookup, event("grep", {}, "src"))
    assert evidence == {k: doc[k] for k in ("library", "topic", "source", "version", "revision", "content")}
    assert quote(lookup, current=lambda *_: False) is None
    assert quote(lookup, lookup) == evidence
    assert quote(dict(lookup, result='{"revision":0,' + lookup["result"][1:])) is None
    assert quote(lookup, write()) is None and quote(lookup, check()) is None
    for key, value in (
        ("ok", False),
        ("run_id", "other"),
        ("result", "null"),
        ("args", {"version": "earliest"}),
    ):
        assert quote(dict(lookup, **{key: value})) is None
    for extra in (dict(source="其他"), dict(chars=481, content="z" * 481), dict(_retained="truncated")):
        assert quote(lookup, event("topic_recall", lookup["args"], {**doc, **extra})) is None
    version = author.call("topic_recall", query="紧凑时长", version="earliest")
    assert quote(event("topic_recall", {"version": "earliest"}, version)) is None


@pytest.mark.parametrize("extra", ({"error": "failed"}, {"_retained": "partial"}))
def test_conflicting_or_retained_read_cannot_authorize_an_edit_hint_or_quote(team, extra):
    from hierarchical_retrieval.revon_receipts import checked_current_quote, verified_current_read

    paths, author, make, lookup = team
    doc = json.loads(lookup["result"])
    failed = event("topic_recall", lookup["args"], {**doc, **extra})
    opts = dict(run_id="id", current_note=lambda *_: True)
    assert checked_current_quote([failed], **opts) is None
    assert not verified_current_read(
        [failed], library=doc["library"], topic=doc["topic"], source=doc["source"], **opts
    )
    paths.observe(author, run(failed, write(), check()))
    assert "prior_edits" not in make("B").call("topic_recall", query="紧凑时长")


def test_explicit_pre_edit_read_is_scoped_to_a_live_source_in_this_run(team):
    from hierarchical_retrieval.revon_receipts import verified_current_read

    _, author, _, lookup = team
    doc = json.loads(lookup["result"])
    key = ("ops", "计时", "紧凑时长")

    def check_read(*events, **overrides):
        args = dict(
            run_id="id",
            library=key[0],
            topic=key[1],
            source=key[2],
            current_note=lambda k, r: k == key and r == doc["revision"],
        )
        return verified_current_read(events, **{**args, **overrides})

    assert check_read(lookup, write())
    assert not check_read(event("read_file", {}, doc["content"]))
    assert not check_read(lookup, source="other")
    assert not check_read(lookup, topic="other")
    assert not check_read(lookup, library="other")
    assert not check_read(lookup, current_note=lambda *args: False)
    assert not check_read(lookup, event("topic_note", {}, {}))
    assert not check_read(lookup, dict(lookup, run_id="past"))
    assert not check_read(dict(lookup, result=json.dumps({**doc, "_retained": True})))
    assert not check_read(lookup, dict(lookup, ok=False))
    assert check_read(dict(lookup, ok=False), lookup)
    old = author.call("topic_recall", query="紧凑时长", version="earliest")
    assert not check_read(event("topic_recall", {"version": "earliest"}, old))


def test_reopening_an_old_library_indexes_its_existing_notes_without_changing_them(tmp_path):
    import sqlite3
    from contextlib import closing
    from hierarchical_retrieval.core.topic_workspace import TopicWorkspaceStore

    store = TopicWorkspaceStore(tmp_path / "旧库 #1")
    store.add_note("team", "时长", "先用 5 秒", source="阈值")
    store.add_note("team", "时长", "现改为 6 秒", source="阈值")
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("DROP INDEX topic_named_note_revisions")
        db.commit()
        before = db.execute("SELECT * FROM topic_events ORDER BY revision").fetchall()
    assert store.is_current_note("team", "时长", "阈值", 2)
    reopened = TopicWorkspaceStore(store.path.parent)
    with closing(sqlite3.connect(reopened.path)) as db:
        names = [c[2] for c in db.execute("PRAGMA index_info(topic_named_note_revisions)")]
        assert names == ["workspace", "topic", "source", "revision"]
        assert db.execute("SELECT * FROM topic_events ORDER BY revision").fetchall() == before
    assert not reopened.is_current_note("team", "时长", "阈值", 1)
    assert reopened.is_current_note("team", "时长", "阈值", 2)


def test_guard_reads_live_library_without_revealing_other_sources_or_using_future_changes(tmp_path):
    pytest.importorskip("revon.loop")
    from revon.tools import ToolRegistry
    from hierarchical_retrieval.core.topic_workspace import TopicWorkspaceStore
    from hierarchical_retrieval.keystone_topics import library_root
    import sqlite3
    from contextlib import closing

    reg = ToolRegistry()
    guard = register_memory_tools(
        reg, tmp_path, "parcel", library="ops", agent_id="reader", revision_guard=True
    )
    lookup = next(t.handler for t in reg.visible() if t.name == "topic_recall")
    other = TopicWorkspaceStore(library_root(tmp_path, "ops"), agent_id="peer")
    key = ("ops", "时间", "短时")
    assert not guard(key, 1)
    other.add_note("parcel", "时间", "短时为 5", source="短时")
    other.add_note("parcel", "时间", "长时为 6", source="长时")
    other.add_note("elsewhere", "时间", "短时为 7", source="短时")
    assert guard(key, 1) and not guard(key, True) and not guard(key, 2)
    assert not guard(("elsewhere", "时间", "短时"), 1)
    assert not guard(("ops", "不同话题", "短时"), 1)
    with closing(sqlite3.connect(other.path)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        assert not guard(key, 1)
        writer.rollback()
    assert guard(key, 1)
    other.add_note("parcel", "时间", "短时更正为 9", source="短时")
    assert not guard(key, 1) and guard(key, 3)
    assert json.loads(lookup({"query": "短时", "version": "earliest"}, None).content)["content"] == "短时为 5"
    assert json.loads(lookup({"query": "短时"}, None).content)["content"] == "短时更正为 9"


def test_search_scope_rejects_broad_roots_without_changing_policy_or_search_results(tmp_path):
    pytest.importorskip("revon.loop")
    from revon.policy import Policy, ReadScope
    from revon.tools import ToolContext, build_builtin_registry
    from hierarchical_retrieval.revon_receipts import scope_code_search

    work = tmp_path / "repo"
    (work / "src" / "pkg").mkdir(parents=True)
    (work / "src" / "pkg" / "code.ts").write_text("export function example() {}", encoding="utf8")
    (work / "src" / "sibling.ts").write_text("export function example() {}", encoding="utf8")
    tools = build_builtin_registry(expose=("grep", "find_files"))
    ctx = ToolContext(policy=Policy(workspace=work, read_scope=ReadScope.WORKSPACE), workspace=work)
    context = {"parent": "src/pkg"}
    call = {"root": "src/pkg", "pattern": "example"}
    original = tools.invoke("grep", call, ctx)
    assert original.ok
    scope_code_search(tools, lambda: context["parent"])
    scoped = tools.clone()
    assert scoped.invoke("grep", call, ctx).content == original.content
    for tool in ("grep", "find_files"):
        for root in (".", "src", "src/pkg/..", "src/sibling.ts"):
            result = scoped.invoke(tool, dict(call, root=root), ctx)
            assert not result.ok and "root=src/pkg" in result.error
    assert scoped.invoke("grep", dict(call, root="src/pkg/code.ts"), ctx).ok
    denied = ToolContext(policy=Policy(workspace=work, deny=["grep"]), workspace=work)
    assert not scoped.invoke("grep", call, denied).ok
    context["parent"] = None
    result = scoped.invoke("grep", dict(call, root="src"), ctx)
    assert result.ok and "sibling.ts" in result.content


def test_declaring_an_explicit_search_root_is_static_and_local_to_one_registry():
    pytest.importorskip("revon.loop")
    from revon.tools import build_builtin_registry
    from hierarchical_retrieval.revon_receipts import scope_code_search

    tools = build_builtin_registry(expose=("grep", "find_files"))
    other = build_builtin_registry(expose=("grep", "find_files"))
    scope = {"root": "my-private-task"}
    scope_code_search(tools, lambda: scope["root"], explicit_root=True)
    original = [(t.required, json.dumps(t.schema)) for t in tools.visible()]
    assert all("root" in req and "my-private-task" not in data for req, data in original)
    scope["root"] = None
    assert original == [(t.required, json.dumps(t.schema)) for t in tools.clone().visible()]
    assert all("root" not in t.required for t in other.visible())


def test_navigation_hints_survive_late_reports_without_stale_path_promotion(team):
    paths, author, make, lookup = team
    peer = make("B")
    paths.observe(author, run(lookup, write(), check()))
    args = {"query": "紧凑时长"}
    peer.call("topic_note", text="紧凑时长改为九秒", topic="计时", source="紧凑时长")
    latest = peer.call("topic_recall", **args)
    fresh = event("topic_recall", args, latest)
    paths.observe(peer, run(fresh, write("src/other.ts"), check()))
    paths.observe(author, run(lookup, write(), check()))
    result = author.call("topic_recall", **args)
    assert result["prior_edits"] == ["src/other.ts", "src/time.ts"]
    assert result["content"] == "紧凑时长改为九秒"
    # An unavailable permission context must keep the note and omit all paths.
    recall = next(s.handler for s in peer.registry.visible() if s.name == "topic_recall")
    limited = recall(args, SimpleNamespace(workspace=peer.workspace))
    assert limited.ok
    doc = json.loads(limited.content)
    assert doc["content"] == result["content"] and "prior_edits" not in doc


def test_no_hint_for_incomplete_unrelated_unverified_or_cross_workspace_edits(team, tmp_path):
    paths, author, make, lookup = team
    peer = make("B")
    foreign = make("C", index=None)
    paths.observe(foreign, run(lookup, write(), check()))
    assert not paths._recent
    for events in [
        (write(), check()),
        (lookup, write()),
        (lookup, write(), check(ok=False)),
        (lookup, check(), write()),
        (lookup, write(), write("src/other.ts"), check()),
        (lookup, write("src/../src/time.ts"), check()),
        (lookup, write(".private.ts"), check()),
        (lookup, write(str(author.workspace / "src/time.ts")), check()),
        (lookup, write(), check(), write()),
        (lookup, write(), event("external", {}, ""), check()),
    ]:
        paths.observe(author, run(*events))
        assert "prior_edits" not in peer.call("topic_recall", query="紧凑时长")
    with pytest.raises(ValueError):
        paths.bind(peer.registry, tmp_path / "elsewhere", "tasks")
    with pytest.raises(ValueError):
        paths.bind(peer.registry, tmp_path / "store", "unrelated")
