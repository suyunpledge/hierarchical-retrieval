from hierarchical_retrieval.core.agent_sessions import AgentHistory
from hierarchical_retrieval.core.scene_evidence import scene_excerpt


def test_agent_history_requires_the_same_source_and_unchanged_leading_blocks():
    first = (("user", "固定来源"),)
    next_blocks = first + (("user", "新增资料"),)
    prior = AgentHistory("session-a", "source-a", first, 2048)
    assert prior.remaining_prefix("source-a", next_blocks) == next_blocks[1:]
    assert prior.remaining_prefix("source-a", first) == ()
    assert prior.remaining_prefix("source-a", ()) is None
    assert prior.remaining_prefix("source-b", next_blocks) is None
    assert prior.remaining_prefix("source-a", next_blocks, limit=2048) is None


def test_draft_action_direction_is_outbound_only_and_keeps_all_evidence():
    literal = "小唐接过红色便签，接着开始计算。"
    changes = ["行动者改为沈宁。", "物件改成银笺。"]
    events = [{"kind": "source", "user": "第8章 计算\n" + literal, "assistant": None}]
    events.extend({"kind": "note", "user": text, "assistant": None} for text in changes)
    question = "是谁接下了什么，随后做什么？"

    def build(edition, enabled, budget=2400):
        reading = {"focus": {"scene": literal, "edition": edition}, "grounded_question": question}
        return scene_excerpt("8", events, [], reading, budget, "sentence", bind_actions=enabled)

    original = build("original", True)
    before = build("latest", False)
    after = build("latest", True)
    assert "动作说明承接" not in original["messages"][-1]["content"]
    assert before["messages"][:-1] == after["messages"][:-1]
    assert [m["content"] for m in after["messages"][1:-1]] == changes
    assert after["wire_user"] == before["wire_user"] == question
    assert "动作说明承接" in after["messages"][-1]["content"]
    assert after["chars"] == sum(len(m["content"]) for m in after["messages"])
    assert build("latest", True, before["chars"]) == before
