from api_server import ChatMessage
from hierarchical_retrieval.core.hot_prefix import observed, prepare
from hierarchical_retrieval.core.implicit_followup import settled_read_question
from hierarchical_retrieval.topic_chat import BranchTurn, TopicMode, prepare_turn, workspace_store


def test_agent_requires_a_successful_current_tool_result():
    turn = BranchTurn(
        [
            {"role": "developer", "content": "规则"},
            {"role": "system", "content": "固定要求"},
            {"role": "user", "content": "引用"},
            {"role": "user", "content": "当轮依据和问题"},
        ],
        {},
        persist=lambda *_: ({"revision": 1}, "已核对"),
        cache_breakpoints=[2],
    )
    assert turn.agent_memory_parts() == (turn.messages[2:3], turn.messages[3:])
    assert "读取失败" in turn.finish_tool_turn("猜测", evidence_read=False)
    assert "revision" not in turn.metadata
    assert turn.finish_tool_turn("已核对", evidence_read=True) == "已核对"


def test_hot_prefix_only_grows_at_the_end_and_reserves_the_entire_suffix():
    lines = [
        "站台另一侧等车的人直到黄昏都没有离开。",
        "把车票交给他的那个人重新排到了队尾。",
        "两人把各自手中的杯子放回原来的架子。",
        "最后他伸出左手，收下女孩递来的蓝色车票。",
    ]
    system = {"role": "system", "content": "核对材料。"}
    tail = [
        {"role": "user", "content": "第8章原文摘录\n" + "\n".join(lines)},
        {"role": "user", "content": "第二次更正，把递票人改为林青。"},
        {"role": "user", "content": "按最新工作稿，他从谁手中接了什么？"},
    ]
    built = dict(
        messages=[system, *tail],
        chars=sum(len(m["content"]) for m in [system, *tail]),
        scene_material=(3, lines, lines[0]),
    )
    state, last = None, []
    for i in range(6):
        result, state = prepare(built, [], 1, state, ["模型", "工作区"], "车站", 1200, i)
        blocks = result["topic_prefix_blocks"]
        assert blocks == min(3, (i + 1) // 2)
        head = result["agent_only_prefix"] or []
        assert head[: len(last)] == last
        assert result["messages"] == [system, *tail]
        assert result["chat_prefix_blocks"] == 0
        assert result["cache_breakpoints"] == []
        last = head
    narrow, _ = prepare(built, [], 1, state, ["模型", "工作区"], "车站", built["chars"], 7)
    assert narrow["messages"] == built["messages"]
    for profile, stamp in [(["不同模型"], 7), (["模型", "工作区"], 2000)]:
        result, _ = prepare(built, [], 1, state, profile, "车站", 1200, stamp)
        assert result["topic_prefix_blocks"] == 0
    for _ in range(3):
        state = observed(state, 3, {"prompt_tokens_details": {"cached_tokens": 0}})
    assert prepare(built, [], 1, state, ["模型", "工作区"], "车站", 1200, 8)[0]["topic_prefix_blocks"] == 0


def test_dialogue_prefix_loses_support_when_retrieval_moves_to_a_new_fact():
    old = "本项目第一轮的验收负责人是销售组的小江。"
    new = "本项目第二轮的验收负责人是产品组的小赵。"
    events = [{"kind": "turn", "user": line, "assistant": "已记录。"} for line in (old, new)]

    def request(text, message_id, state):
        built = dict(messages=[{"role": "user", "content": text}], chars=len(text), recalled=[message_id])
        return prepare(built, events, 0, state, ["同一话题"], "项目组", 2000, 1)

    _, state = request(old, 1, None)
    second, state = request(old, 1, state)
    assert old in second["messages"][0]["content"] and second["topic_prefix_blocks"] == 1
    updated, _ = request(new, 3, state)
    assert updated["topic_prefix_blocks"] == 0
    assert old not in str(updated["messages"])


def test_hot_prefix_uses_flat_cache_receipts_and_ignores_ambiguous_counts():
    state = {"misses": 2, "pause": 0}
    assert observed(state, 1, {"prompt_tokens": 40, "prompt_cache_hit_tokens": 0})["pause"] == 6
    assert observed(state, 1, {"prompt_tokens": 40, "prompt_cache_hit_tokens": 12})["misses"] == 0
    for usage in (
        {"prompt_tokens": 40},
        {"prompt_tokens": 0, "prompt_cache_hit_tokens": 0},
        {"prompt_cache_hit_tokens": True},
        {"prompt_tokens": 40, "prompt_cache_hit_tokens": 41},
        {"prompt_cache_hit_tokens": 0, "prompt_tokens_details": {"cached_tokens": 12}},
    ):
        assert observed(state, 1, usage) == state


def test_format_followup_is_not_a_revision_but_mixed_edits_survive():
    old = "回到进门收票那段。按最新工作稿。是谁拿走什么，他把东西给了谁？请按人物、物件、所问细节依次回答，只写这三项。"
    assert settled_read_question(old, formatted=True)
    assert not settled_read_question(old + "另外物件改为旧车票。", formatted=True)
    assert not settled_read_question("我指的是把姓名改为林红那段。" + old.partition("。")[2], formatted=True)
    assert not settled_read_question("按原文。物件是玻璃杯。是谁拿走了什么？", formatted=True)


def test_normal_chat_entry_keeps_heat_per_topic_and_replay_does_not_warm(tmp_path, monkeypatch):
    monkeypatch.delenv("HR_LOCATED_CHAPTER_PREFIX", raising=False)
    monkeypatch.delenv("HR_LOCATED_EVIDENCE_MODE", raising=False)
    monkeypatch.delenv("HR_EMBED_URL", raising=False)
    root = str(tmp_path)
    store = workspace_store(root)
    for ch, topic, scene in [
        (8, "车站", "小林在站台交出了蓝色车票"),
        (9, "书房", "小安在书架旁递出了绿色木盒"),
    ]:
        doc = f"第{ch}章 清早\n两人早早等在门口，整条街上都没有别人。\n{scene}。\n门口的钟刚刚敲响，两人就转身出发。"
        store.attach_source("读书", topic, doc, source="小说")

    def ask(scene, i):
        turn = prepare_turn(
            TopicMode(workspace_id="读书", hot_prefix=True, request_id=str(i)),
            [ChatMessage(role="user", content=f"我指的是{scene}那段。照原文。谁交了什么？")],
            "mimo-v2.6-flash",
            root,
            3000,
            prefix_scope="local",
        )
        if turn.persist:
            turn.finish("已核对。")
        return turn

    first = ask("小林在站台交出了蓝色车票", 1)
    assert first.metadata["topic_prefix_blocks"] == 0
    assert ask("小林在站台交出了蓝色车票", 1).metadata["replay"]
    second = ask("小安在书架旁递出了绿色木盒", 2)
    assert second.metadata["topic_prefix_blocks"] == 0
    back = ask("小林在站台交出了蓝色车票", 3)
    assert back.metadata["topic_prefix_blocks"] == 1
    assert not any("绿色木盒" in m["content"] for m in back.messages)
    assert back.metadata["chat_prefix_blocks"] == 0
    assert "小林在站台交出了蓝色车票" in back.agent_memory_parts()[1][0]["content"]
