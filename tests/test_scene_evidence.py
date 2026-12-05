import numpy as np
import pytest
import requests

from hierarchical_retrieval.core import scene_evidence as scenes


def test_paragraph_batches_preserve_normalization_order_and_dimension(monkeypatch):
    from unittest.mock import Mock

    response = Mock()
    texts = [str(i) for i in range(14)]
    def batch(url, json, timeout):
        data = [{"index": index, "embedding": [int(text) + 1, 1]}
                for index, text in enumerate(json["input"])]
        response.json.return_value = {"data": list(reversed(data))}
        return response

    monkeypatch.setattr(requests, "post", batch)
    matrix = scenes._vectors(texts, "http://localhost", "model")
    expected = np.array([[i + 1, 1] for i in range(14)], dtype=np.float32)
    np.testing.assert_allclose(matrix, expected / np.linalg.norm(expected, axis=1, keepdims=True))


def test_free_paraphrase_requires_one_separated_chapter_and_local_embeddings(monkeypatch):
    clue = "那位来客捡了个东西离开了"
    docs = ("山间来客", "海边来客")
    scores = {"山间来客": 0.81, "海边来客": 0.70}
    monkeypatch.setenv("HR_EMBED_URL", "http://127.0.0.1:5555")
    monkeypatch.setattr(scenes, "_query_vector", lambda *_: np.array([1.0]))
    monkeypatch.setattr(scenes, "_document_vectors", lambda d,*_: ([(d,0,d)], np.array([[scores[d]]])))
    assert scenes.paraphrase_anchor(clue, docs) == docs[0]
    scores[docs[1]] = 0.80
    assert not scenes.paraphrase_anchor(clue, docs)
    scores.update(dict.fromkeys(docs, 0.42))
    assert not scenes.paraphrase_anchor(clue, docs)
    assert not scenes.paraphrase_anchor("来客", docs)
    monkeypatch.setattr(scenes, "_query_vector", lambda *_: pytest.fail("literal must bypass semantic lookup"))
    assert not scenes.paraphrase_anchor(clue, [clue])
    monkeypatch.setenv("HR_EMBED_URL", "https://example.org")
    assert not scenes.paraphrase_anchor(clue, docs)


def test_unavailable_embeddings_defer_to_literal_router(monkeypatch):
    monkeypatch.setenv("HR_EMBED_URL", "http://localhost")
    def unavailable(*args):
        raise requests.Timeout()
    monkeypatch.setattr(scenes, "_query_vector", unavailable)
    assert not scenes.paraphrase_anchor("那个跑进胡同里的女孩", ["第9章\n没有人。"])


def test_source_window_and_edition_stay_scoped():
    scene = "车夫把车停下。"
    events = [dict(kind="source", user="第6章\n风停了。\n" + scene + "\n两个人下了车。\n车轮断裂，黄色雨衣被刮破。"),
              dict(kind="note", user="第6章工作稿更正为三人。"),
              dict(kind="note", user="第8章工作稿更正为五人。")]
    reading = dict(focus=dict(scene=scene, edition="original"), grounded_question="谁下了车？")
    original = scenes.scene_excerpt("6", events, [], reading, 900, "sentence")
    assert len(original["messages"]) == 2
    assert "两个人" in original["messages"][0]["content"]
    reading["focus"]["edition"] = "latest"
    latest = scenes.scene_excerpt("6", events, [], reading, 900, "adaptive")
    assert [m["content"] for m in latest["messages"][1:-1]] == [events[1]["user"]]
    assert original["messages"][0] == latest["messages"][0]
    assert scenes.scene_excerpt("6", events, [], reading, 8, "sentence") is None
    reading.update(grounded_question="车轮断裂之后，黄色雨衣怎么了？")
    reading["focus"]["edition"] = "original"
    assert scenes.scene_excerpt("6", events, [], reading, 900, "adaptive") is None
    assert scenes.scene_excerpt("6", events, [], reading, 900, "sentence") is not None


@pytest.mark.parametrize("chapter_layout", [False, True])
def test_reused_intake_matches_wire_boundaries_and_never_truncates_evidence(chapter_layout):
    from hierarchical_retrieval.core.branch_context import build_branch_context
    raw = "以下为原文，读完仅回答已读。\n第十章 街道\n" + "她把车停在路边。\n" * 260
    snap = dict(messages=[dict(role="user", content=raw)], provider_cache=dict(prefix_blocks=2))
    system = [dict(role="system", content="回答读书问题")]
    note = dict(role="user", content="刚刚更正为小张。")
    built = dict(messages=system + [dict(role="user", content="原文中指出。"), note], wire_user="问")
    intake = build_branch_context(system=system, topic="街道", messages=[], question=raw,
                                  char_budget=3000, chapter_prefix=chapter_layout)
    result = scenes.reuse_intake(built, "10", snap, system, "街道", 3000, whole=False,
                                 chapter_prefix=chapter_layout)
    assert result["messages"][-2:] == built["messages"][-2:]
    assert result["cache_breakpoints"] == [2, 3]
    assert result["messages"][:4] == intake["messages"][:4]
    prefix = "".join(m["content"] for m in result["messages"][2:4])
    assert raw.startswith(prefix)
    built["messages"][1]["content"] = raw.split("\n", 1)[1].strip()
    full = scenes.reuse_intake(built, "10", snap, system, "街道", 5500, whole=True)
    assert "".join(m["content"] for m in full["messages"][2:-1]) == raw
    assert full["messages"][-1] == note
    assert scenes.reuse_intake(built, "11", snap, system, "街道", 5500, whole=True) is None
    assert scenes.reuse_intake(built, "10", snap, system, "街道", 500, whole=True) is None
    snap["messages"][0]["wire_content"] = "替代内容"
    assert scenes.reuse_intake(built, "10", snap, system, "街道", 5500, whole=True) is None
