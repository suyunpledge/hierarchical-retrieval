import json

import pytest
from fastapi.testclient import TestClient

import api_server
from hierarchical_retrieval.core.scene_evidence import _action_witness
from hierarchical_retrieval.topic_chat import BranchTurn, workspace_store


def test_action_witness_preserves_literal_target_and_abstains_on_ties():
    question = "我指的是举到她眼前的那段。还要写明朝哪里吹了一口气。最后标明章号。"
    text = "他把手抬到她眼前，随后朝着拳头轻轻吹了一口气，最后展开了手掌。"
    assert _action_witness(question,text) == "随后朝着拳头轻轻吹了一口气"
    assert _action_witness(question,text+"他转身又朝杯子吹了一口气。") == ""
    assert _action_witness("只问当时拿了什么？",text) == ""


@pytest.mark.parametrize("answer,complete,expected", [
    ("从抽屉里取的。",True,"从抽屉里取的。\n第9章"),
    ("第9章。她从抽屉取出。",True,"第9章。她从抽屉取出。\n第9章"),
    ("从柜子里取的。（第九章）",True,"从柜子里取的。（第九章）"),
    ("从柜子里取的。章号：9",True,"从柜子里取的。章号：9"),
    ("从柜子里取的。章号：八",True,"从柜子里取的。章号：八"),
    ("看第7章。",True,"看第7章。"),
    ("未说完",False,"未说完"),
])
def test_footer_requires_completed_answer_without_conflicting_chapter(answer,complete,expected):
    saved = []
    def persist(text, usage):
        saved.append(text)
        return {"revision":1}, text
    turn = BranchTurn([],{},persist=persist,footer_chapter="9")
    assert turn.finish(answer,complete=complete) == expected
    assert saved == [expected]


def test_stream_commits_and_replays_exact_citation_once(monkeypatch,tmp_path):
    monkeypatch.setattr(api_server.config,"storage_root",str(tmp_path))
    monkeypatch.setattr(api_server,"API_TOKEN","")
    monkeypatch.setattr(api_server,"_chat_backend_is_openai",lambda:True)
    monkeypatch.setenv("HR_LOCATED_CHAPTER_PREFIX","1")
    monkeypatch.setenv("HR_SCENE_CANDIDATES","5")
    monkeypatch.delenv("HR_EMBED_URL",raising=False)
    store=workspace_store(str(tmp_path))
    store.attach_source("read","小记","第9章 渡口\n她拿起木盒，放在桌子上。",source="小说")
    class Reply:
        def raise_for_status(self): pass
        def __enter__(self): return self
        def __exit__(self,*_): pass
        def iter_lines(self,**_):
            yield "data: "+json.dumps({"choices":[{"delta":{"content":"放在桌子上。"},"finish_reason":"stop"}]})
            yield "data: [DONE]"
    calls=[]
    def post(*args,**kwargs):
        calls.append(1)
        return Reply()
    monkeypatch.setattr(api_server.requests,"post",post)
    body={"topic_workspace":{"workspace_id":"read","request_id":"v"},"stream":True,
          "messages":[{"role":"user","content":"我指的是拿起木盒那段，按原文。她放在了哪里？最后标明章号。"}]}
    with TestClient(api_server.app) as client:
        for _ in range(2):
            data=client.post("/v1/chat/completions",json=body)
            data.raise_for_status()
            events=[json.loads(l[6:]) for l in data.text.splitlines() if l.startswith("data: {")]
            assert not any("error" in e for e in events)
            assert "".join(e["choices"][0]["delta"].get("content","") for e in events if e["choices"])=="放在桌子上。\n第9章"
    assert calls==[1]
    assert store.snapshot("read","小记")["messages"][-1]["content"]=="放在桌子上。\n第9章"
