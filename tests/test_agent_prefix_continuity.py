from itertools import takewhile

import pytest
from api_server import ChatMessage
from hierarchical_retrieval.core.agent_sessions import AgentHistory
from hierarchical_retrieval.core.hot_prefix import prepare
from hierarchical_retrieval.topic_chat import TopicMode, prepare_turn, workspace_store

SCENE = "小林在站台交出了蓝色车票"
SOURCE = (
    f"第8章 清早\n两人早早等在门口，整条街上都没有别人。\n{SCENE}。\n门口的钟刚刚敲响，两人就转身出发。"
)


def ask(root, agent, system, question, *, heat=True):
    turn = prepare_turn(
        TopicMode(workspace_id="共享", topic=None if heat else "车站", hot_prefix=heat),
        [ChatMessage(role="system", content=system), ChatMessage(role="user", content=question)],
        "test-model",
        str(root),
        3000,
        prefix_scope="local",
        chapter_cache=True,
        agent_id=agent,
    )
    assert turn.persist
    turn.finish_tool_turn("已读原句。", evidence_read=True)
    return turn


@pytest.mark.parametrize("heat", [True, False])
def test_native_history_is_scoped_to_physical_library_and_agent(tmp_path, heat):
    for name in ("a", "b"):
        workspace_store(str(tmp_path / name)).attach_source("共享", "车站", SOURCE, source="资料")
    question = f"我指的是{SCENE}那段。照原文。谁交了什么？" if heat else "第8章记载了什么？"
    first = ask(tmp_path / "a", "甲", "核对", question, heat=heat)
    key = first.prompt_cache_key
    prefix, _ = first.agent_memory_parts()
    assert key
    previous = AgentHistory("first-session", key, tuple((m["role"], m["content"]) for m in prefix), 800)
    for library, agent in (("b", "甲"), ("a", "乙"), ("a", "甲")):
        new = ask(tmp_path / library, agent, "核对", question, heat=heat)
        head, _ = new.agent_memory_parts()
        material = tuple((m["role"], m["content"]) for m in head)
        delta = previous.remaining_prefix(new.prompt_cache_key, material)
        assert (delta is not None) == (library == "a" and agent == "甲")


def test_interleaved_profiles_preserve_prefix_and_deliver_shared_edits(tmp_path):
    store = workspace_store(str(tmp_path))
    store.attach_source("共享", "车站", SOURCE, source="资料")
    previous = {}
    reuse_chars = reuse_turns = 0
    for i in range(24):
        actor = i % 2
        turn = ask(
            tmp_path,
            str(actor),
            ("核对资料", "审核原句")[actor],
            f"我指的是{SCENE}那段。照原文。谁交了什么？",
        )
        head, tail = turn.agent_memory_parts()
        shared = list(takewhile(lambda pair: pair[0] == pair[1], zip(previous.get(actor, []), head)))
        reuse_chars += sum(len(a["content"]) for a, _ in shared)
        reuse_turns += bool(shared)
        previous[actor] = head
        assert SCENE in tail[0]["content"]
    assert reuse_turns == 20 and reuse_chars > 0
    note = "第8章工作稿更正：人物改为小赵，物件改为银笺。"
    workspace_store(str(tmp_path), "0").add_note("共享", "车站", note)
    latest = ask(tmp_path, "1", "审核原句", f"我指的是{SCENE}那段。按最新稿。谁交了什么？")
    head, tail = latest.agent_memory_parts()
    assert head == previous[1]
    fixed_head, fixed_tail = latest.agent_memory_parts(fixed_read=True)
    assert fixed_head == [] and fixed_tail == tail
    assert latest.metadata["tool_prefix_blocks"] == 0
    assert all("银笺" not in m["content"] for m in head)
    assert note in [m["content"] for m in tail]


def test_retained_profiles_are_flat_bounded_and_expire():
    built = dict(
        messages=[{"role": "user", "content": SCENE}], chars=len(SCENE), scene_material=(1, [SOURCE], "")
    )
    state = None
    for number in range(10):
        _, state = prepare(built, [], 0, state, [number], "车站", 2500, number)
    assert len(state["alternates"]) == 7
    assert all("alternates" not in profile for profile in state["alternates"])
    for profile, expected in ((0, 0), (9, 1), (8, 1)):
        turn, state = prepare(built, [], 0, state, [profile], "车站", 2500, 20)
        assert turn["topic_prefix_blocks"] == expected
    cold, state = prepare(built, [], 0, state, [9], "车站", 2500, 1900)
    assert not cold["topic_prefix_blocks"]
    assert not state.get("alternates")


def test_full_chat_omits_only_lines_already_inside_a_stable_leading_message():
    line = "行李箱在工作人员完成查验之后交给行李员。"
    extra = "两人站在海关另一边等候。"
    question = {"role": "user", "content": "谁接过了箱子？"}

    def assemble(message, state, other=None):
        messages = [{"role": "user", "content": message}]
        if other:
            messages.append({"role": "user", "content": other})
        messages.append(question)
        built = dict(
            messages=messages,
            chars=sum(len(m["content"]) for m in messages),
            scene_material=(1, [line], ""),
        )
        return prepare(built, [], 0, state, ["same owner"], "取行李", 3000, 3)

    _, previous = assemble(line, None)
    same, previous = assemble(line, previous)
    assert same["topic_prefix_blocks"] == 1 and same["chat_prefix_blocks"] == 0
    assert same["messages"] == [{"role": "user", "content": line}, question]
    assert line in same["agent_only_prefix"][0]["content"]

    shifted, previous = assemble(extra, previous, other=line)
    assert shifted["chat_prefix_blocks"] == 1 and shifted["cache_breakpoints"] == [0]
    assert shifted["messages"][0]["content"].endswith(line)
    still_in_tail, previous = assemble(extra, previous, other=line)
    assert still_in_tail["chat_prefix_blocks"] == 1 and still_in_tail["agent_only_prefix"] is None
    assert still_in_tail["messages"][-2:] == [{"role": "user", "content": line}, question]
    for result in (same, shifted, still_in_tail):
        assert result["chars"] == sum(len(message["content"]) for message in result["messages"])


def test_explicit_prefix_demand_survives_interleaved_agents_and_restart(tmp_path):
    root = str(tmp_path)
    store = workspace_store(root)
    store.attach_source("desk", "港口", "码头巡查登记。" * 350, source="手册")
    store.add_note("desk", "港口", "更正：港口编号为K98。")
    policies = []
    for i in range(18):
        actor = ("A", "B")[i % 2]
        if i == 12:
            workspace_store.cache_clear()
        turn = prepare_turn(
            TopicMode(workspace_id="desk", topic="港口", hot_prefix=False),
            [
                ChatMessage(role="system", content="核对资料"),
                ChatMessage(role="user", content="请核对目前的港口编号？"),
            ],
            "gpt-6.2-sol",
            root,
            5500,
            cache_scope="official",
            agent_id=actor,
        )
        policies.append(turn.metadata["prefix_policy"])
        # Both agents see six cold misses. Only A's provisional purchase gets a write and a later read.
        detail = {
            "cached_tokens": 400 if actor == "A" and i >= 14 else 0,
            "cache_write_tokens": 400 if i == 12 else 0,
        }
        turn.finish_tool_turn(
            "K98", {"prompt_tokens": 950, "prompt_tokens_details": detail}, evidence_read=True
        )
    assert policies == ["blocks_0"] * 12 + [
        "blocks_1",
        "blocks_1",
        "blocks_1",
        "blocks_0",
        "blocks_1",
        "blocks_0",
    ]
    profiles = store.snapshot("desk", "港口", include_cache_profiles=True)["provider_cache_profiles"]
    assert sorted((p["prefix_blocks"], p["missed_tokens"]) for p in profiles.values()) == [(0, -2), (1, 0)]


def test_legacy_provider_receipt_migrates_once_and_retention_is_bounded(tmp_path):
    from contextlib import closing

    from hierarchical_retrieval.core.topic_workspace import TopicWorkspaceStore

    store = TopicWorkspaceStore(tmp_path)
    store.add_note("desk", "港口", "旧资料")
    with closing(store._connect()) as db, db:
        db.execute("DROP TABLE topic_cache_profiles")
        db.execute("INSERT INTO topic_provider_cache VALUES (?,?,?,?,?)", ("desk", "港口", "old", 4, 1))
        db.execute("INSERT INTO topic_prefix_runs VALUES (?,?,?,?,?,?)", ("desk", "港口", "old", 4, -1, 7))
    store = TopicWorkspaceStore(tmp_path)
    receipt = store.snapshot("desk", "港口")["provider_cache"]
    assert (receipt["signature"], receipt["missed_tokens"], receipt["tail_floor"]) == ("old", -1, 7)
    for i in range(10):
        store.append_turn(
            "desk", "港口", "继续", "收到", expected_revision=i + 1, provider_cache=(str(i), 8, 1)
        )
    reopened = TopicWorkspaceStore(tmp_path)
    snapshot = reopened.snapshot("desk", "港口", include_cache_profiles=True)
    assert set(snapshot["provider_cache_profiles"]) == {str(i) for i in range(2, 10)}
    assert snapshot["provider_cache"]["signature"] == "9"


def test_agent_keeps_existing_source_boundary_across_notes(tmp_path):
    store = workspace_store(str(tmp_path))
    source = '\n'.join(f'任务{i}的原始验收依据存放于对应的归档目录，核验编号为{i+105}。' for i in range(40))
    store.attach_source('交接', '青山', source, source='验收表')
    previous = None
    for i in range(6):
        if i == 2:
            store.add_note('交接', '青山', '验收负责人改为周安。')
        turn = prepare_turn(
            TopicMode(workspace_id='交接', topic='青山', hot_prefix=True),
            [ChatMessage(role='user', content=f'任务{i}的核验编号是多少？')],
            'test-model', str(tmp_path), 6000, prefix_scope='local',
        )
        head, tail = turn.agent_memory_parts()
        assert source in ''.join(m['content'] for m in head)
        assert all('周安' not in m['content'] for m in head)
        if i >= 2:
            assert '周安' in str(tail)
        assert f'任务{i}的核验编号' in tail[-1]['content']
        assert turn.prompt_cache_key
        if previous:
            assert previous == (head, turn.prompt_cache_key)
        previous = head, turn.prompt_cache_key
        turn.finish_tool_turn('已核对。', evidence_read=True)


def test_stateless_replay_keeps_multiple_sources_and_latest_note_separate(tmp_path):
    store = workspace_store(str(tmp_path))
    for label in ("甲", "乙"):
        store.attach_source("交接", "夜班", label + "组核验记录。" * 85, source=label)

    def ask_current(question):
        return prepare_turn(
            TopicMode(workspace_id="交接", topic="夜班", hot_prefix=True),
            [ChatMessage(role="system", content="核对"), ChatMessage(role="user", content=question)],
            "test-model", str(tmp_path), 6200, prefix_scope="local",
        )

    first = ask_current("甲组负责人是谁？")
    original, _ = first.agent_memory_parts()
    assert len(original) == 3
    assert "来源：甲" in original[1]["content"] and "来源：乙" in original[2]["content"]
    first.finish_tool_turn("王阳。", evidence_read=True)
    note = "甲组负责人更正为周安。"
    store.add_note("交接", "夜班", note)
    question = "甲组负责人现在是谁？"
    turn = ask_current(question)
    stable, ordinary = turn.agent_memory_parts()
    assert stable == original and turn.prompt_cache_key == first.prompt_cache_key
    assert ordinary[-1]["content"] == question
    replay, evidence = turn.agent_memory_parts(stateless_question=question)
    assert replay == original + ordinary[:2]
    assert replay[-1] == {"role": "assistant", "content": "王阳。"}
    assert evidence == [{"role": "user", "content": note}]
    assert turn.agent_memory_parts(stateless_question="其他问法")[1][-1]["content"] == question
    assert turn.agent_memory_parts() == (stable, ordinary)


def test_stateless_split_preserves_folded_history_and_augmented_question():
    from hierarchical_retrieval.topic_chat import BranchTurn

    messages = [
        {"role": "user", "content": "固定资料"},
        {"role": "user", "content": "折叠摘要和上一问"},
        {"role": "assistant", "content": "旧值"},
        {"role": "user", "content": "更正为周安。\n本轮问题：\n现在是谁？"},
    ]
    turn = BranchTurn(messages, {"checkpoint": 5}, cache_breakpoints=[0])
    assert turn.agent_memory_parts(stateless_question="现在是谁？") == (messages[:1], messages[1:])
