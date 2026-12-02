import pytest

from hierarchical_retrieval.core.implicit_followup import selection_only, settled_read_question
from hierarchical_retrieval.core.scene_evidence import _competing_action_targets, scene_excerpt


@pytest.mark.parametrize(("text", "pure"), [
    ("按原文。", True),
    ("就看后来改过的那份。", True),
    ("我指的是打开柜门，拉开抽屉那段。", True),
    ("按原文。另把手里物件改成铃铛。", False),
    ("我指的是打开抽屉那段。手里的改成钥匙。", False),
    ("我指的是把手里的物件改成玉佩那段。", False),
    ("以后回到这一幕都按原文。", False),
])
def test_only_standalone_navigation_can_expire(text, pure):
    assert selection_only(text) is pure


def test_action_role_risk():
    assert _competing_action_targets("把手挪到孩子眼前，朝着拳头吹气。", "")
    assert _competing_action_targets("她把书递给小宁。", "她把书递给小宁。小宁又将书交给小王。")
    assert not _competing_action_targets("走到墙边，打开柜子，从抽屉取出铜铃。", "")


def test_settled_read_question_preserves_mixed_edits_and_persistent_requirements():
    assert settled_read_question("还是刚才那一幕，按原文。做这件事的是谁，手里是什么？还要指出放在哪里。最后标明章号。")
    assert not settled_read_question("按原文。谁拿走的？门口的灯是蓝色。")
    assert not settled_read_question("按原文。谁拿走的其实已经核对过了。")
    assert not settled_read_question("按原文。取出的是谁更正过的物件？")
    assert not settled_read_question("按原文。今后还要说明是谁。")


def test_latest_excerpt_keeps_verbatim_edits_and_skips_consumed_controls(monkeypatch):
    monkeypatch.setenv("HR_SCENE_CANDIDATES","5")
    monkeypatch.setenv("HR_COMPACT_EDITION_RETURN","1")
    line = "他走到墙边，打开柜子，从抽屉取出铜铃。"
    reading = {"focus":{"scene":line,"edition":"latest"},
               "grounded_question":"按最新工作稿。还要交代从什么位置取出。"}
    edits = ["动手者改为余风。", "把手中物件改成铁尺。", "撤回第二次的物件更正。"]
    mixed = "我指的是走到柜子前那段。再把手中物件改成短笛。"
    def event(kind, text):
        return {"kind":kind, "user":text, "assistant":"已答" if kind=="turn" else None}
    events = [event("source","第8章 寻物\n"+line),
              event("note",edits[0]),event("turn","我指的是走到柜子前那段。"),
              event("turn",edits[1]),event("turn","按原文。"),event("note",edits[2]),
              event("turn",mixed),event("note","按原文。")]
    built = scene_excerpt("8",events,[],reading,2500,"adaptive-reuse")
    assert [m["content"] for m in built["messages"][1:-1]] == [*edits, mixed, "按原文。"]
    assert "补问对应" not in built["wire_user"]
    assert scene_excerpt("8",[events[0],events[2],events[4]],[],reading,2500,"adaptive-reuse") is None
