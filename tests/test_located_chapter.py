from api_server import ChatMessage
from hierarchical_retrieval.topic_chat import TopicMode, prepare_turn, workspace_store


def test_resolved_redirect_drops_abandoned_question_but_bare_clue_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "1")
    root = str(tmp_path)
    store = workspace_store(root)
    for wid in ("主动切换", "只补充线索"):
        store.attach_source(wid, "车站", "第8章 街上\n他摸了摸旧车票。", source="小说")
        store.attach_source(wid, "公园", "第9章 长椅\n他打开红色木盒，里面放着一把钥匙。", source="小说")

    def ask(wid, text):
        return prepare_turn(TopicMode(workspace_id=wid), [ChatMessage(role="user", content=text)],
                            "gpt-6.2-sol", root, 2000, cache_scope="test", chapter_cache=True)

    pending = "两幕我记混了。他把车票交给了谁？"
    for wid in ("主动切换", "只补充线索"):
        assert ask(wid, pending).local_answer
    switched = ask("主动切换", "换到打开红色木盒那段，照原文。里面放的是什么？")
    assert switched.metadata["located_chapter"] == "9"
    assert "里面放的是什么" in switched.messages[-1]["content"]
    assert "车票交给了谁" not in switched.messages[-1]["content"]
    resumed = ask("只补充线索", "就是摸了摸旧车票那段，照原文。")
    assert "车票交给了谁" in resumed.messages[-1]["content"]


def test_located_chapter_clarifies_scene_then_edition_and_reuses_only_its_source(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "1")
    monkeypatch.delenv("HR_IMPLICIT_FOLLOWUPS", raising=False)
    monkeypatch.delenv("HR_WHOLE_CHAPTER_HISTORY", raising=False)
    root = str(tmp_path)
    store = workspace_store(root)
    sources = {}
    for ch, branch, clue in ((8, "山", "站在雪地里"), (11, "海", "站在码头上")):
        source = f"第{ch}章\n" + "夜里很安静。" * 60 + "\n" + clue + "的小林看到了白鸟。"
        sources[branch] = source
        store.attach_source("读书", branch, source, source="小说")
        store.add_note("读书", branch, f"第{ch}章工作稿更正为看到了灯塔。")

    def ask(question, *, budget=2000, topic=None):
        turn = prepare_turn(TopicMode(workspace_id="读书", topic=topic),
                            [ChatMessage(role="user", content=question)], "gpt-6.2-sol", root, budget,
                            cache_scope="test", chapter_cache=True)
        if turn.persist:
            turn.finish("读到了。")
        return turn

    assert ask("这两幕我弄混了。她看到了什么？").metadata["status"] == "clarify"
    assert ask("就是站在码头上那段。").metadata["status"] == "clarify"
    located = ask("按最新稿。")
    assert located.metadata["located_chapter"] == "11"
    assert located.metadata["located_edition"] == "latest"
    assert located.messages[located.cache_breakpoints[0]]["content"] == sources["海"]
    assert "第11章工作稿更正为看到了灯塔。" in [m["content"] for m in located.messages]
    assert "她看到了什么" in located.messages[-1]["content"]
    assert "第8章" not in str(located.messages)
    store.add_note("读书", "山", "更正为看到了帆船。")
    again = ask("接着刚才那一幕，按原文。她看到了什么？")
    assert again.metadata["located_edition"] == "original"
    assert again.prompt_cache_key == located.prompt_cache_key
    assert again.messages[0] == located.messages[0]
    named = ask("第11章写了什么？", topic="海")
    assert named.prompt_cache_key == again.prompt_cache_key
    small = ask("回到站在码头上那段，按原文。她看到了什么？", budget=170)
    assert small.metadata["located_chapter"] == "11" and small.prompt_cache_key is None
    assert small.metadata["chars"] <= 170
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "0")
    monkeypatch.setenv("HR_IMPLICIT_FOLLOWUPS", "1")
    old = ask("回到站在码头上那段，按原文。她看到了白鸟吗？")
    assert old.prompt_cache_key is None


def test_insufficient_scene_clue_with_two_matching_chapters_is_local(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "1")
    store = workspace_store(str(tmp_path))
    for n in (7, 23):
        store.attach_source("对稿", f"话题{n}", f"第{n}章\n" + "码头边有很多人。" * 42 + "\n小林望向海面。",
                            source="底稿")
    turn = prepare_turn(TopicMode(workspace_id="对稿"), [ChatMessage(role="user", content="回到望向海面那段，按原文。看到了什么？")],
                        "gpt-6.2-sol", str(tmp_path), 2500, cache_scope="test", chapter_cache=True)
    assert turn.metadata["status"] == "clarify" and set(turn.metadata["candidates"]) == {"话题7", "话题23"}
    assert not turn.messages and turn.local_answer


def test_multi_chapter_attachment_requires_evidence_for_scene_and_edition(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "1")
    root = str(tmp_path)
    store = workspace_store(root)
    first = "第八章 风雪\n他走过一块雪地，停下等待。"
    second = "第九章 海边\n他走过一座木桥，停下等待。"
    store.attach_source("书架", "游记", first + "\n" + second, source="合订本")
    store.add_note("书架", "游记", "第九章工作稿更正为停下来系鞋带。")
    store.open_topic("书架", "游记")

    def ask(q):
        turn = prepare_turn(TopicMode(workspace_id="书架"), [ChatMessage(role="user", content=q)],
                            "gpt-6.2-sol", root, 3000, cache_scope="test", chapter_cache=True)
        if turn.persist:
            turn.finish("核对完毕。")
        return turn

    assert ask("那他当时做了什么？").local_answer
    assert ask("就是停下等待那段。").local_answer
    chapter = ask("我指的是一块雪地那段，按原文。他走过哪里？")
    assert chapter.messages[chapter.cache_breakpoints[0]]["content"] == first
    assert ask("他当时做了什么？").prompt_cache_key == chapter.prompt_cache_key
    assert "后来改过" in ask("换到一座木桥那一幕。他做了什么？").local_answer
    other = ask("照最新工作稿。")
    assert other.metadata["located_chapter"] == "9"
    assert other.messages[other.cache_breakpoints[0]]["content"] == second
    assert other.prompt_cache_key != chapter.prompt_cache_key
