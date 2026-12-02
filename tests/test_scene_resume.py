import numpy as np
import pytest

from hierarchical_retrieval.core import implicit_followup as routing, scene_evidence as scene
from api_server import ChatMessage
from hierarchical_retrieval.topic_chat import TopicMode, prepare_turn, workspace_store


@pytest.mark.parametrize("text,negated",[
    ("回到他解释那并非超能力那段，照最初读到的讲。",False),
    ("回到他解释那并非超能力那段，别按原文。",True),
    ("不是他打开木盒那一幕。",True),
    ("回到他说不是原文那段。",True),
    ("不要刚才那段。",True),
])
def test_character_statement_and_negative_instruction_have_separate_scope(text,negated):
    assert routing._negated_reference(text,routing._CLUE.search(text),True) is negated


def test_bookmark_must_have_two_independent_cues_in_the_same_nearby_passage():
    rows=[("8",i,f"第{i}行") for i in range(8)]
    vectors=np.zeros((8,2))
    parts=[(rows,vectors)]
    args=(parts,["原文"],(0,"8"),("原文","第2行"),np.array([1,0]),np.array([0,1]),.66,.66)
    vectors[2]=(.62,.43)
    vectors[3]=(.44,.63)
    assert scene._supported_bookmark(*args) == ""
    vectors[7]=(.64,.63)
    assert scene._supported_bookmark(*args) == ""
    vectors[3]=(.62,.63)
    assert scene._supported_bookmark(*args) == "第2行"
    assert scene._supported_bookmark(parts,["另一份原文"],*args[2:]) == ""


def test_bookmark_requires_matching_question_and_valid_source_and_turn(tmp_path):
    store=workspace_store(str(tmp_path))
    fact="她把那个木盒交给了谁"
    with store._session(write=True) as db:
        def event(topic,n,kind,text):
            db.execute("INSERT INTO topic_events(workspace,topic,revision,kind,user) VALUES('w',?,?,?,?)",
                       (topic,n,kind,text))
        def branch(topic):
            event(topic,1,"source","第8章\n她站在门前。")
            event(topic,2,"turn","刚才那一幕。"+fact+"？")
            db.execute("INSERT INTO topic_reading_focus VALUES('w',?,2,1,'她站在门前。','latest')",(topic,))
        branch("第一次")
        assert scene.question_bookmark(db,"w",fact) == ("第8章\n她站在门前。","她站在门前。")
        assert scene.question_bookmark(db,"w","另一个问题是什么") is None
        event("第一次",3,"note","旁线更正。")
        assert scene.question_bookmark(db,"w",fact)
        branch("第二次")
        assert scene.question_bookmark(db,"w",fact) is None
        event("第二次",3,"turn","换个话题。")
        assert scene.question_bookmark(db,"w",fact)
        event("第一次",4,"source","第8章\n新原文。")
        assert scene.question_bookmark(db,"w",fact) is None


def test_spoken_reply_fits_next_to_the_question_without_exceeding_budget(monkeypatch):
    monkeypatch.setenv("HR_SCENE_CANDIDATES","5")
    monkeypatch.setenv("HR_SCENE_RESUME","1")
    monkeypatch.delenv("HR_EMBED_URL",raising=False)
    question="他取出的是什么，又说自己做哪行？"
    lines=["他走进车站。","他取出一张旧车票。","“这是你的吗？”","“我是售票员。”","到了中午。"]
    events=[dict(kind="source",user="第6章 门口\n"+"\n".join(lines))]
    reading=dict(grounded_question=question,focus=dict(edition="original",scene=lines[1]))
    def ask(budget):
        return scene.scene_excerpt("6",events,[],reading,budget,"adaptive-reuse")
    result=ask(1000)
    assert result["messages"][0]["content"].splitlines()[1:]==lines[:4]
    assert ask(result["chars"]-1)["messages"][0]["content"].splitlines()[1:]==lines[:3]
    monkeypatch.setenv("HR_SCENE_RESUME","0")
    assert ask(1000)["messages"][0]["content"].splitlines()[1:]==lines[:3]


def test_return_uses_destination_edition_with_same_character_in_both_chapters(tmp_path,monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX","1")
    monkeypatch.setenv("HR_SCENE_CANDIDATES","5")
    monkeypatch.setenv("HR_SCENE_RESUME","1")
    root=str(tmp_path)
    store=workspace_store(root)
    for ch,topic,action in ((8,"码头","打开红色木盒"),(9,"渡口","摇响黄色铜铃")):
        store.attach_source("读书",topic,f"第{ch}章\n小林回过头来。\n小林{action}。",source="小说")
        store.add_note("读书",topic,f"第{ch}章有一份更正稿。")
    def ask(text):
        turn=prepare_turn(TopicMode(workspace_id="读书"),[ChatMessage(role="user",content=text)],
                          "mimo-v2.6-flash",root,2000,chapter_cache=True)
        if turn.persist:
            turn.finish("已核对。")
        return turn
    assert ask("回到打开红色木盒那段，按最新稿。小林做了什么？").metadata["located_edition"]=="latest"
    assert ask("回到摇响黄色铜铃那段，按原文。小林做了什么？").metadata["located_edition"]=="original"
    back=ask("回到打开红色木盒那段，沿用那里刚才的版本。小林做了什么？")
    assert (back.metadata["located_chapter"],back.metadata["located_edition"])==("8","latest")
    assert ask("回到小林回过头来那段，按原文。小林做了什么？").metadata["status"]=="clarify"


def test_confirmed_scene_question_on_the_wire(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX", "1")
    monkeypatch.setenv("HR_LOCATED_EVIDENCE_MODE", "adaptive-reuse")
    monkeypatch.setenv("HR_SCENE_CANDIDATES", "5")
    monkeypatch.setenv("HR_SCENE_RESUME", "1")
    monkeypatch.delenv("HR_EMBED_URL", raising=False)
    root = str(tmp_path)
    store = workspace_store(root)
    store.attach_source("读书", "渡口", "第9章 渡口\n小林摇响黄色铜铃。\n他说自己是船工。", source="小说")
    store.attach_source("读书", "码头", "第8章 码头\n小林打开红色木盒。\n他说自己是木匠。", source="小说")

    def ask(text):
        return prepare_turn(TopicMode(workspace_id="读书"), [ChatMessage(role="user", content=text)],
                            "mimo-v2.6-flash", root, 2000, chapter_cache=True)

    old = "两幕我又记混了。那一幕到底是哪两项？"
    assert ask(old).metadata["status"] == "clarify"
    confirm = "就是打开红色木盒那段，照原文。他打开的是什么，又说自己原来做什么职业？"
    turn = ask(confirm)
    assert (turn.metadata["located_chapter"], turn.metadata["located_edition"]) == ("8", "original")
    assert turn.messages[-1]["content"].endswith(confirm)
    assert all("记混" not in msg["content"] and "哪两项" not in msg["content"] for msg in turn.messages)
    assert any("木匠" in msg["content"] for msg in turn.messages)


@pytest.mark.parametrize("old,reply,expected", [
    ("两个版本我还没选。她把盒子交给了谁？请注明说话人。",
     "按原文。", "她把盒子交给了谁？请注明说话人。"),
    ("两幕我又记混了。那一幕到底是哪两项？",
     "按原文。", "那一幕到底是哪两项？"),
    ("两幕我记混了。那一幕到底是哪两项？",
     "按原文。另外她最后又对谁说了什么？", "那一幕到底是哪两项？"),
    ("两段我记混了。是谁把哪两项登记在案？要保留原单位。",
     "按原文。她随后又对谁说了什么？", "是谁把哪两项登记在案？要保留原单位。"),
    ("两幕我记混了。给两个人都标上姓名。\n用户补充：还要报出时间。",
     "按原文。他到底推开了没有？", "给两个人都标上姓名。还要报出时间。"),
])
def test_resolved_choice_keeps_unanswered_tasks(old, reply, expected):
    assert routing._resolved_request(old, reply, reply) == expected + "\n" + reply


def test_only_scene_carries_fact_and_constraint_after_locator():
    old = "两幕我记混了，按最新工作稿。谁递了什么？还要注明收件人。"
    new = "我指的是从衣袋里掏东西那段。"
    q = routing._selected_task(old, new, routing._CLUE.search(new), "latest")
    assert "记混" not in q and q.endswith("谁递了什么？还要注明收件人。")
    assert q.index("衣袋") < q.index("谁递")


def test_restatement_keeps_extra_question_and_constraints_before_clue():
    old = "两段我又记混了，按原文。刚才那一幕说的到底是哪两项？还要注明是谁接过的。"
    reply = "请保留原单位。我指的是他打开信封那段。那人叫什么，拿着的是哪样东西？"
    q = routing._selected_task(old, reply, routing._CLUE.search(reply), "original")
    assert "哪两项" not in q and "记混" not in q
    assert all(v in q for v in ("请保留原单位。", "那人叫什么，拿着的是哪样东西？", "还要注明是谁接过的。"))


def test_only_edition_preserves_multi_part_and_quoted_formatting_rules():
    old = "刚才那一幕我还记得，两个版本我还没选。谁给了谁，盒子里是哪两样东西？原话要写全。"
    q = routing._selected_task(old, "按原文。", None, "original")
    assert q.endswith("谁给了谁，盒子里是哪两样东西？原话要写全。") and "没选" not in q
    assert not routing._END_CHAPTER.search("不要最后标明章号。")
    assert not routing._END_CHAPTER.search("最后标明章号和页码。")
    assert routing._END_CHAPTER.search("还要写出接收者。最后标明章号。")


def test_corroborating_facts_need_independent_spans_and_a_unique_source():
    query = np.array([1.0, 0])
    vectors = np.array([[0.62, 0], [0.60, 0]])
    rows = [("8",0,"他提到海边车站，把纸片折了折。"), ("9",0,"众人到达海边车站。")]
    args = (query, 0.62, "以前是去海边车站那次", "还要说他怎么把纸片折了折。")
    assert scene._corroborated_line([(rows,vectors)], *args) == rows[0][2]
    assert not scene._corroborated_line([(rows,vectors)],query,.62,"去了海边车站","去的是哪个海边车站？")
    rows[1] = ("9",0,"他走过海边车站，也把纸片折了折。")
    assert not scene._corroborated_line([(rows,vectors)], *args)


def test_new_unresolved_question_replaces_abandoned_scene_task(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX","1")
    monkeypatch.setenv("HR_LOCATED_EVIDENCE_MODE","adaptive-reuse")
    monkeypatch.setenv("HR_SCENE_CANDIDATES","5")
    monkeypatch.delenv("HR_EMBED_URL",raising=False)
    store = workspace_store(str(tmp_path))
    store.attach_source("读书","青签","第8章 码头\n小林打开红色木盒，把它递给小张。",source="书")
    store.attach_source("读书","白签","第9章 渡口\n小张摇响黄色铜铃，听到了两声。",source="书")
    store.add_note("读书","白签","第9章本幕的物件改为木鱼。")
    assert store.route("读书","两幕我记混了，按原文。谁拿了什么？还要说递给了谁。")["status"]=="clarify"
    repeated = store.route("读书","两幕我还是记混了。谁拿了什么？")
    assert repeated["status"]=="clarify"
    with store._session() as db:
        assert "还要说递给了谁" in store._state(db,"读书")[2]["question"]
    assert store.route("读书","两幕我分不清，按最新工作稿。谁拿了什么？还要写听到了几声。")["status"]=="clarify"
    r = store.route("读书","我指的是摇响黄色铜铃那段。")
    q = r["reading"]["grounded_question"]
    assert r["reading"]["focus"]["edition"]=="latest"
    assert "听到了几声" in q and "递给了谁" not in q
