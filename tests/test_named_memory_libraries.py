import json
from types import SimpleNamespace

import api_server as api
import pytest
from fastapi.testclient import TestClient
from hierarchical_retrieval.core.agent_sessions import AgentCacheSlots
from hierarchical_retrieval.core.tool_receipts import ToolReceipt, ToolReceiptStore
from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.libraries import library_root
from test_fixes import CharGramEmbedding

from hierarchical_retrieval import HierarchicalRetrieval


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api.config, "storage_root", str(tmp_path))
    monkeypatch.setattr(api, "MEMORY_LIBRARIES", {"ops", "lab"})
    monkeypatch.setattr(api, "API_TOKEN", "")
    monkeypatch.setattr(api, "hr", None)
    monkeypatch.setattr(api, "_library_engines", {})

    def engine(config):
        return HierarchicalRetrieval(embedding=CharGramEmbedding(config), config=config)

    monkeypatch.setattr(api, "HierarchicalRetrieval", engine)
    with TestClient(api.app) as http:
        yield http


OPS = {"X-HR-Library": "ops", "X-HR-Agent": "alpha"}
LAB = {"X-HR-Library": "lab", "X-HR-Agent": "alpha"}
WORKER = {"X-HR-Library": "ops", "X-HR-Agent": "beta"}


@pytest.mark.parametrize(("note", "query"), [
    ("Updated delivery receipt at Jade Wharf.", "Wharf"),
    ("更新：收货柜台改为青禾码头。", "青禾码头"),
])
def test_short_note_from_one_agent_can_be_found_and_opened_by_another(client, note, query):
    written = client.post("/v1/chat/completions", headers=OPS, json={
        "messages": [{"role": "user", "content": note}],
        "topic_workspace": {"workspace_id": "demo", "topic": "handoff", "action": "note"},
    })
    written.raise_for_status()
    path = "/topic-workspaces/demo"
    params = {"topic": "handoff", "query": query}
    hits = client.get(path + "/search", headers=WORKER, params=params).json()
    assert len(hits) == 1 and hits[0]["quote"] in note
    source = client.get(path + "/source", headers=WORKER,
                        params={"topic": "handoff", "message_id": hits[0]["message_id"]}).json()
    assert source["content"] == note
    assert client.get(path + "/search", headers=LAB, params=params).json() == []
BASE = "/topic-workspaces/team"


def test_failed_flush_is_not_acknowledged_and_can_be_retried(client, monkeypatch):
    root = str(library_root(api.config.storage_root, "ops"))
    engine = api.get_hr(root)
    original_flush = engine.flush

    def disk_error():
        raise OSError("simulated flush failure")

    body = {"text": "夜班收货流程需要登记包裹编号。"}
    monkeypatch.setattr(engine, "flush", disk_error)
    assert client.post("/ingest", headers=OPS, json=body).status_code == 503
    monkeypatch.setattr(engine, "flush", original_flush)
    client.post("/ingest", headers=OPS, json=body).raise_for_status()
    assert client.get("/stats", headers=OPS).json()["cloud_cache_entries"] == 1
    reopened = HierarchicalRetrieval(config=engine.config, embedding=CharGramEmbedding(engine.config))
    assert reopened.cloud_cache.count() == 1
    assert reopened.retrieve("登记包裹编号")["full_contexts"]


def test_selection_applies_to_ingest_retrieve_attach_and_default(client):
    assert client.get("/memory-libraries").json()["libraries"] == ["default", "lab", "ops"]
    source = client.post("/ingest", headers=OPS, json={"text": "收货点设在东岸广场，箱子送到蓝柜。"})
    source.raise_for_status()
    query = {"query": "箱子送到蓝柜。"}
    assert "东岸广场" in client.post("/retrieve", headers=WORKER, json=query).text
    for headers in (LAB, {}, {"X-HR-Library": "default"}):
        assert client.post("/retrieve", headers=headers, json=query).json()["full_contexts"] == []
    attachment = {"topic": "交接", "entry_id": source.json()["entry_id"]}
    assert client.post(BASE + "/attach", headers=LAB, json=attachment).status_code == 404
    client.post(BASE + "/attach", headers=WORKER, json=attachment).raise_for_status()
    assert client.get(BASE, headers=LAB).json()["topics"] == []
    assert client.get(BASE, headers=OPS).json()["topics"][0]["topic"] == "交接"
    assert client.get("/stats", headers={"X-HR-Library": "../ops"}).status_code == 404
    assert client.get(BASE, headers={"X-HR-Agent": "a/b"}).status_code == 422


def test_shared_receipt_and_pinned_decision_do_not_escape_the_selected_library(client):
    scope = {"run_id": "same-run", "resource": "parcel", "field": "counter"}
    focus = dict(scope, resource="order", field="choice")
    for headers, value in ((OPS, "北岸"), (LAB, "南岸")):
        for revision in (1, 2):
            receipt = dict(
                scope,
                revision=revision,
                receipt_id=f"tool-{revision}",
                status="committed",
                value=value + str(revision),
            )
            client.post("/tool-receipts", headers=headers, json=receipt).raise_for_status()
        target = {"targets": [{"resource": "parcel", "field": "counter", "revision": 1}]}
        choice = dict(focus, revision=2, receipt_id="user-2", status="committed", value=json.dumps(target))
        client.post("/tool-receipts", headers=headers, json=choice).raise_for_status()
    for hdr, value in ((WORKER, "北岸"), (LAB, "南岸")):
        assert client.post("/tool-receipts/lookup", headers=hdr, json=scope).json()["value"] == value + "2"
        assert (
            client.post("/task-context/resolve", headers=hdr, json=focus).json()["evidence"]["value"]
            == value + "1"
        )
    assert client.post("/task-context/resolve", json=focus).json()["status"] == "missing"


def test_chat_compression_archives_only_to_selected_library(client, monkeypatch):
    monkeypatch.setattr(api.config, "compress_threshold_chars", 30)
    monkeypatch.setattr(api.config, "recent_turns_keep", 2)
    monkeypatch.setattr(api, "CHAT_BACKEND_OPENAI", "1")
    reply = SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": "好"}}]}
    )
    monkeypatch.setattr(api.requests, "post", lambda *args, **kw: reply)
    req = {
        "messages": [
            {"role": "user", "content": "领取展品的凭据是纸质交接登记表。"},
            {"role": "assistant", "content": "已经记录领取展品使用的凭据。"},
            {"role": "user", "content": "谢谢"},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": "上次的凭据是什么？"},
        ]
    }
    client.post("/v1/chat/completions", headers={"X-HR-Library": "ops"}, json=req).raise_for_status()
    for headers, count in ((OPS, 1), (LAB, 0), ({}, 0)):
        assert client.get("/stats", headers=headers).json()["cloud_cache_entries"] == count


def test_host_binds_task_and_allowed_library(tmp_path):
    pytest.importorskip("keystone.tools")
    specs = {}
    registry = SimpleNamespace(register=lambda spec, **kwargs: specs.update({spec.name: spec}))
    register_memory_tools(
        registry, tmp_path, "shared", agent_id="beta", library="ops", libraries=["lab"], run_id="r"
    )
    db = ToolReceiptStore(library_root(tmp_path, "ops"))
    target = {"resource": "box", "field": "owner"}
    for run, value in (("r", "本任务"), ("other", "其他任务")):
        db.record(
            ToolReceipt(
                **target, run_id=run, revision=1, receipt_id="item", status="committed", value=value
            )
        )
        db.record(
            ToolReceipt(
                run_id=run,
                resource="order",
                field="choice",
                revision=1,
                receipt_id="d",
                status="committed",
                value=json.dumps({"targets": [target]}),
            )
        )
    resume = specs["task_resume"].handler
    query = {"resource": "order", "field": "choice"}
    assert json.loads(resume(query, None).content)["evidence"]["value"] == "本任务"
    assert json.loads(resume(dict(query, library="lab"), None).content)["status"] == "missing"
    assert not resume(dict(query, library="private"), None).ok
    assert not resume(dict(query, run_id="other"), None).ok


def test_http_cursors_are_separate_and_return_latest_shared_note(client, monkeypatch):
    sent = []
    monkeypatch.setattr(api, "CHAT_BACKEND_OPENAI", "1")

    def model_reply(url, json, **kwargs):
        sent.append(json["messages"])
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": "已核对"}}]}
        )

    monkeypatch.setattr(api.requests, "post", model_reply)

    def turn(headers, question, **mode):
        reply = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "topic_workspace": {"workspace_id": "team", **mode},
                "messages": [{"role": "user", "content": question}],
            },
        )
        reply.raise_for_status()
        return reply.json()["topic_workspace"]

    turn(OPS, "盘点钥匙盒。", topic="盘点", request_id="first")
    turn(WORKER, "安排值班。", topic="值班", request_id="first")
    turn(WORKER, "更正，钥匙交给沈宁。", action="note", topic="盘点", request_id="edit")
    assert client.get(BASE, headers=WORKER).json()["current"] == "值班"
    assert turn(OPS, "接着说。")["topic"] == "盘点"
    assert "钥匙交给沈宁" in str(sent[-1])
    assert turn(WORKER, "接着说。")["topic"] == "值班"
    assert "钥匙交给沈宁" not in str(sent[-1])
    assert not client.get(BASE, headers=LAB).json()["topics"]


def test_local_cache_slot_affinity_is_bounded_and_only_sent_to_local_backend(client, monkeypatch):
    pool = AgentCacheSlots(2)
    assert [pool.select(x) for x in ("a", "b", "a", "c", "a", "b")] == [0, 1, 0, 1, 0, 1]
    monkeypatch.setattr(api, "LLAMA_CACHE_SLOTS", 2)
    monkeypatch.setattr(api, "CHAT_BACKEND_OPENAI", "1")
    monkeypatch.setattr(api.config, "chat_backend_url", "http://127.0.0.1:8137")
    payloads = []

    def reply(url, json, **kwargs):
        payloads.append(json)
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": "好"}}]}
        )

    monkeypatch.setattr(api.requests, "post", reply)
    req = {
        "topic_workspace": {"workspace_id": "team", "topic": "night"},
        "messages": [{"role": "user", "content": "查看值班。"}],
    }
    for hdr in (OPS, WORKER, OPS, LAB):
        client.post("/v1/chat/completions", headers=hdr, json=req).raise_for_status()
    assert [p["id_slot"] for p in payloads] == [0, 1, 0, 1]
    assert all(p["cache_prompt"] for p in payloads)
    monkeypatch.setattr(api.config, "chat_backend_url", "https://chat.example.test")
    client.post("/v1/chat/completions", headers=OPS, json=req).raise_for_status()
    assert "id_slot" not in payloads[-1] and "cache_prompt" not in payloads[-1]
