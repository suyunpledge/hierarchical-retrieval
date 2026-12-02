from types import SimpleNamespace

import numpy as np
import pytest

from api_server import ChatMessage
from hierarchical_retrieval import topic_chat
from hierarchical_retrieval.core import scene_evidence as scenes


def test_second_fact_cue_must_agree_in_chapter_and_neighborhood(monkeypatch):
    monkeypatch.setenv("HR_EMBED_URL", "http://localhost")
    clue = "提议去另一个活动地点的那个人抓起了头"
    fact = "她提议看什么项目，男生如何回答？"
    matrices = (
        np.array([[.64,.54], [.60,.57], [.58,.63], [.1,.07], [.03,.02], [.02,.03]]),
        np.array([[.60,.58], [.56,.53]]),
    )
    def document(doc, *_):
        matrix = matrices[int(doc)]
        return [(doc, i, f"段落{i}") for i in range(len(matrix))], matrix
    monkeypatch.setattr(scenes, "_document_vectors", document)
    monkeypatch.setattr(scenes, "_query_vector", lambda text,*_: np.array([1,0] if text == clue else [0,1]))
    docs = ("0", "1")
    assert scenes.paraphrase_anchor(clue, docs) == ""
    assert scenes.paraphrase_anchor(clue, docs, fact) == "段落2"
    assert scenes.paraphrase_anchor(clue, docs, clue + "在做什么") == ""
    matrices[1][0,1] = .67
    assert scenes.paraphrase_anchor(clue, docs, fact) == ""
    matrices[1][0,1] = .58
    matrices[0][5,1] = .70
    assert scenes.paraphrase_anchor(clue, docs, fact) == ""
    assert scenes.factual_question("那段，按最新稿。") == ""
    assert scenes.factual_question("那段，按原文。" + fact) == fact.rstrip("？")


@pytest.mark.parametrize("policy,first_policy", [
    ("compact", "uncached_chapter"), ("rewrite", "rewrite_intake"), ("selective", "write_required_chapter")
])
def test_expired_paid_prefix_uses_only_confirmed_writes(tmp_path, monkeypatch, policy, first_policy):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "1")
    monkeypatch.setenv("HR_LOCATED_EVIDENCE_MODE", "adaptive-reuse")
    monkeypatch.setenv("HR_EXPIRED_CHAPTER_POLICY", policy)
    monkeypatch.delenv("HR_IMPLICIT_FOLLOWUPS", raising=False)
    instant = [20000]
    monkeypatch.setattr(topic_chat, "time", SimpleNamespace(time=lambda: instant[0]))
    root = str(tmp_path)

    def ask(text, topic=None, system="请简短回答"):
        return topic_chat.prepare_turn(topic_chat.TopicMode(workspace_id="书架",topic=topic),
            [ChatMessage(role="system",content=system),ChatMessage(role="user",content=text)],
            "gpt-6.2-sol",root,5500,cache_scope="test",chapter_cache=True)

    def receipt(turn, *, written=0, read=0):
        turn.finish("已核对", {"prompt_tokens":2200, "prompt_tokens_details":{
            "cached_tokens":read, "cache_write_tokens":written}})

    raw = ("以下为原文，读完仅回答已读。\n第八章 河边\n"
           + "船夫在码头点起了旧油灯。\n" + "太阳快下山了。\n" * 235 + "仓库实际收到了四十枚铜钱。")
    opening = ask(raw, "渡口")
    receipt(opening, written=1800)
    instant[0] += 1920
    question = "回到码头点起了旧油灯那段，按原文。仓库实际收到了多少枚铜钱？"
    first = ask(question)
    assert first.metadata["prefix_policy"] == first_policy
    assert bool(first.cache_breakpoints) == (policy != "compact")
    receipt(first)
    again = ask(question)
    assert again.metadata["prefix_policy"] == first_policy
    receipt(again, written=1600 if policy != "compact" else 0)
    instant[0] += 1
    confirmed = ask(question)
    expected = {"compact":"uncached_chapter","rewrite":"intake_whole_chapter","selective":"reuse_chapter"}
    assert confirmed.metadata["prefix_policy"] == expected[policy]
    receipt(confirmed, read=1600)
    # A read-only receipt does not reset the original expiry.
    instant[0] += 1801
    assert ask(question).metadata["prefix_policy"] == first_policy


def test_close_evidence_beats_unrelated_switch_words():
    scene = "她在桌前摸牌，眼角淤青，嘴里念着三万。"
    event = dict(kind="source", user="第6章\n门开了。\n" + scene + "\n她扔下了牌。\n桌上落满灰尘。\n"
                 + "隔壁孩子看见母亲在另一张桌边玩牌。")
    question = "换到隔壁孩子看见母亲在桌边玩牌那段，按原文。她眼角有什么痕迹，嘴里念的是哪张牌？"
    reading = dict(focus=dict(scene=scene,edition="original"), grounded_question=question)
    built = scenes.scene_excerpt("6", [event], [], reading, 3000, "adaptive-reuse")
    assert scene in built["messages"][0]["content"]
    assert "隔壁孩子" not in built["messages"][0]["content"]


def test_discounted_whole_chapter_must_displace_enough_excerpt_and_fit():
    scene = "守门人交出了一把黄铜钥匙。"
    passage = "桥边聚集了不少人。" * 18 + scene
    original = "第3章 城门\n" + passage + "\n旁观的人都记住了这件事。"
    note = {"role": "user", "content": "工作稿更正为交出木牌。"}
    question = {"role": "user", "content": "按工作稿，他交出了什么？"}
    events = [dict(kind="source",user=original)]
    built = dict(messages=[dict(role="user",content="第3章原文摘录\n"+passage),note,question])
    hot = scenes.cached_chapter_excerpt(built, "3", scene, events, [], 3000)
    assert hot["messages"][0]["content"] == original
    assert hot["messages"][1]["content"].endswith(scene)
    assert hot["messages"][2:] == [note,question]
    assert hot["cache_breakpoints"] == [0]
    assert scenes.cached_chapter_excerpt(built, "3", scene, events, [], 100) is None
    assert scenes.cached_chapter_excerpt(built, "4", scene, events, [], 3000) is None
    long_source = [dict(kind="source",user=original+"后续的一页。"*600)]
    assert scenes.cached_chapter_excerpt(built, "3", scene, long_source, [], 10000) is None


def test_resumed_speaker_question_points_at_selected_exchange_after_breakpoint():
    scene = "方宁望向离去的客人，问小林：“你也想出去吗？”"
    source = dict(kind="source", user="第8章\n小林先问方宁：“你想留下吗？”\n"+scene+"\n二人起身告别。")
    reading = dict(focus=dict(scene=scene,edition="original"), grounded_question="接着刚才那一幕。是谁开口问，他问的是谁？")
    def build(budget=1000):
        return scenes.scene_excerpt("8",[source],[],reading,budget,"adaptive-reuse")
    result = build()
    raw, question = [m["content"] for m in result["messages"]]
    assert result["cache_breakpoints"] == [0] and raw.count(scene) == 1
    assert scene in question and question.endswith(reading["grounded_question"])
    tight = build(len(raw)+len(reading["grounded_question"]))
    assert tight["messages"][-1]["content"] == reading["grounded_question"]
    reading["grounded_question"] = "切回目送客人离开的那段，按原文。是谁开口问，他问的是谁？"
    assert build()["messages"][-1]["content"] == reading["grounded_question"]


def test_compound_lookup_can_bridge_two_paragraphs_without_expanding_revisions(monkeypatch):
    monkeypatch.setenv("HR_EMBED_URL", "http://127.0.0.1:10000")
    monkeypatch.setenv("HR_LOCAL_EVIDENCE_EXPANSION", "1")
    lines = ["旅客空手来到驿站。", "这里的事由站长处理。", "他犹豫了一会。", "站长答应了，以后约在站台交货。", "夜深了。"]
    # Only the location half of the question points to the fourth paragraph.
    matrix = np.array([[.51,.40],[.64,.49],[.31,.32],[.52,.62]])
    monkeypatch.setattr(scenes, "_nearby_vectors", lambda rows,*_: matrix[:len(rows)])
    monkeypatch.setattr(scenes, "_query_vector", lambda part,*_: np.array([1,0] if "谁" in part else [0,1]))
    question = "谁同意帮忙，今后在哪儿碰面？"
    event = dict(kind="source",user="第5章 交接\n"+"\n".join(lines))
    reading = dict(grounded_question=question,focus=dict(edition="original",scene=lines[0]))
    extended = scenes.scene_excerpt("5",[event],[],reading,1000,"adaptive-reuse")
    assert extended["messages"][0]["content"].splitlines()[1:] == lines[:4]
    short = scenes.scene_excerpt("5",[event],[],reading,extended["chars"]-1,"adaptive-reuse")
    assert short["messages"][0]["content"].splitlines()[1:] == lines[:2]
    reading["focus"]["edition"] = "latest"
    amended = scenes.scene_excerpt("5",[event,dict(kind="note",user="更正为明天交给店主。")],[],reading,1000,"adaptive-reuse")
    assert amended["messages"][0]["content"] == short["messages"][0]["content"]
    assert amended["messages"][1]["content"] == "更正为明天交给店主。"


def test_nearby_evidence_stays_on_device_and_requires_a_better_match(monkeypatch):
    lines = ["前文", "锚点", "下文", "远处"]
    monkeypatch.setenv("HR_EMBED_URL", "https://example.invalid")
    assert scenes._extend_for_facts(lines,0,2,"谁先开口，在哪里见面",150) == (0,2)
    monkeypatch.setenv("HR_EMBED_URL", "http://localhost")
    monkeypatch.setattr(scenes, "_nearby_vectors", lambda *_: np.array([[.51],[.60],[.61],[.40]]))
    monkeypatch.setattr(scenes, "_query_vector", lambda *_: np.array([1]))
    assert scenes._extend_for_facts(lines,0,2,"谁先开口，在哪里见面",150) == (0,2)


def test_secondary_fact_can_extend_past_the_excerpt(monkeypatch):
    monkeypatch.setenv("HR_EMBED_URL", "http://localhost")
    lines = ("递出信封。", "他展开了信纸。", "纸上只有日期。", "后来又打开一张。",
             "过了许多年。", "另一次寄信。", "又有一张信纸。")
    # Only the runner-up of the second fact is close to this scene.
    ranks = [[(0,.70),(3,.51)], [(6,.51),(2,.49)]]
    monkeypatch.setattr(scenes, "_rank_fact_positions", lambda *_: ranks)
    args = ("doc","6",lines,0,2,"他递出了什么，展开后写的是哪项")
    assert scenes._candidate_span(*args,1,False,500) is None
    assert scenes._candidate_span(*args,3,False,500) == (0,3)
    assert scenes._candidate_span(*args,3,False,3) is None


def test_moving_to_another_scene_needs_two_facts_and_a_clear_leader(monkeypatch):
    monkeypatch.setenv("HR_EMBED_URL", "http://localhost")
    lines = tuple(f"背景第{i}行。" for i in range(15))
    lines = (*lines[:8], "他敲响铜钟。", *lines[9:])
    ranks = [[(8,.71),(2,.55)],[(0,.52),(1,.50),(10,.48)]]
    monkeypatch.setattr(scenes, "_rank_fact_positions", lambda *_: ranks)
    args = ("doc","3",lines,0,3,"他敲响了什么，又问谁来接班")
    assert scenes._candidate_span(*args,1,True,500) is None
    assert scenes._candidate_span(*args,3,True,500) == (7,12)
    ranks[0][1] = (2,.69)
    assert scenes._candidate_span(*args,3,True,500) is None


def test_candidate_ranking_remains_in_the_selected_chapter(monkeypatch):
    rows = [("1",0,"前章"),("2",4,"本章甲"),("2",8,"本章乙")]
    matrix = np.array([[1.0,1.0],[.8,.1],[.2,.9]])
    monkeypatch.setattr(scenes,"_document_vectors",lambda *_:(rows,matrix))
    monkeypatch.setattr(scenes,"_query_vector",lambda part,*_:np.array([1,0] if part=="甲" else [0,1]))
    peaks = scenes._rank_fact_positions("doc","2",["甲","乙"],3,"unused","test")
    assert [[index for index,_ in ranking] for ranking in peaks] == [[4,8],[8,4]]
