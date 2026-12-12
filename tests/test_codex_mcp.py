"""Codex memory tools must resolve revisions and work over a real stdio connection."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

pytest.importorskip("mcp.server.fastmcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from hierarchical_retrieval.codex_mcp import make_server, project_directory
from hierarchical_retrieval.core.embedding import NomicEmbedding


@pytest.mark.skipif(os.name != "nt", reason="Windows OpenBLAS commit regression")
@pytest.mark.parametrize("override", [None, "2"])
def test_windows_package_sets_blas_default_before_numpy(override):
    env = os.environ.copy()
    env.pop("OPENBLAS_NUM_THREADS", None)
    if override is not None:
        env["OPENBLAS_NUM_THREADS"] = override
    # Observe the environment at the first import, before native initialization.
    code = """import sys, os
class Check:
    def find_spec(self, fullname, *args):
        if fullname == 'numpy':
            print(os.environ.get('OPENBLAS_NUM_THREADS'), flush=True)
            raise SystemExit(0)
sys.meta_path.insert(0, Check())
from hierarchical_retrieval import HierarchicalRetrieval
"""
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1], check=True)
    assert result.stdout.strip() == (override or "1")


def test_old_clue_reads_current_or_historical_note(tmp_path):
    async def test():
        server = make_server(tmp_path, tmp_path / "first")

        async def call(tool, **kwargs):
            content = await server.call_tool(tool, kwargs)
            return json.loads(content[0].text)

        for subject, text in [
            ("晨间交付", "白榆样机的晨间交付，地点是柳岸桥，签收码是 R4M-27。"),
            ("晨间交付", "更正刚才白榆样机的晨间交付：改到云帆仓，签收码改为 V9K-63，请替代先前安排。"),
            ("夜间交付", "备用件在夜光港交付，签收码是 Z3F。"),
        ]:
            await call("remember", topic="交接", subject=subject, text=text)
        assert (await call("recall", query="柳岸桥"))["revision"] == 2
        old = await call("recall", query="柳岸桥的原始安排，当时去哪里、签收码是什么？", version="matched")
        assert old["revision"] == 1 and "R4M-27" in old["quote"]
        assert (await call("recall", query="刚才改成什么了？"))["status"] == "clarify"
        question = "刚才那一项到底改成什么了？"
        assert (await call("recall", query=question))["status"] == "clarify"
        resolved = await call("recall", query=question, clue="白榆样机，晨间交付那件。改完后的地点和签收码")
        assert resolved["revision"] == 2 and "V9K-63" in resolved["quote"]
        server = make_server(tmp_path, tmp_path / "other")
        assert (await call("recall", query="柳岸桥"))["status"] == "missing"

    asyncio.run(test())


def test_failed_auto_probe_is_retried_before_caching_a_query(tmp_path, monkeypatch):
    (project_directory(tmp_path, tmp_path) / "documents").mkdir(parents=True)
    monkeypatch.setenv("HR_EMBED_BACKEND", "auto")
    probes = iter(["openai", "ollama"])
    monkeypatch.setattr(NomicEmbedding, "_resolve_backend", lambda self: next(probes))
    monkeypatch.setattr(NomicEmbedding, "_embed_openai", lambda self, text: [])
    requests = []

    def recovered(self, text):
        requests.append(text)
        return [1] + [0] * (self.dimension - 1)

    monkeypatch.setattr(NomicEmbedding, "_embed_ollama", recovered)

    async def exercise():
        from mcp.server.fastmcp.exceptions import ToolError

        server = make_server(tmp_path, tmp_path)
        query = {"query": "手册"}
        with pytest.raises(ToolError, match="嵌入服务不可用"):
            await server.call_tool("search_documents", query)
        for _ in range(2):
            result = await server.call_tool("search_documents", query)
            assert json.loads(result[0].text) == {"passages": []}

    asyncio.run(exercise())
    assert requests == ["手册"]


def test_pending_delete_recovers_before_serving_a_warm_document(tmp_path, monkeypatch):
    from hierarchical_retrieval.storage.read_index_cache import ReadIndexCache

    monkeypatch.setenv("HR_EMBED_BACKEND", "openai")
    monkeypatch.setenv("HR_EMBED_DIM", "3")
    monkeypatch.setattr(NomicEmbedding, "_embed_openai", lambda self, text: [1, 0, 0])
    server = make_server(tmp_path, tmp_path)

    async def call(tool, **params):
        reply = await server.call_tool(tool, params)
        return json.loads(reply[0].text)

    async def exercise():
        entry = await call("index_document", text="校准通知，备用钥匙存放在东侧木柜。")
        assert (await call("search_documents", query="备用钥匙"))["passages"]
        root = project_directory(tmp_path, tmp_path) / "documents/cloud_cache"
        journal = root / "pending_content.json"
        journal.write_text(json.dumps({"operation": "delete", "entry_id": entry["entry_id"]}), encoding="utf-8")
        with monkeypatch.context() as patch:
            def reject_cached_store(*args, **kwargs):
                pytest.fail("journal recovery must open fresh writable indexes")
            patch.setattr(ReadIndexCache, "open", reject_cached_store)
            assert (await call("search_documents", query="备用钥匙"))["passages"] == []
        assert not journal.exists()
        assert (await call("search_documents", query="备用钥匙"))["passages"] == []

    asyncio.run(exercise())


def test_document_search_ranks_the_requested_version_after_two_external_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_EMBED_BACKEND", "openai")
    monkeypatch.setenv("HR_EMBED_DIM", "3")
    original = "北楼水泵的压测回执：备用泵试验压力为九十。"
    edit1 = "北楼水泵的压测回执更正：备用泵试验压力改为九十五。"
    edit2 = "北楼水泵的压测回执再次更正：备用泵试验压力改为一百。"
    unrelated = "东楼水泵的压测回执再次更正：备用泵试验压力改为一百二。"
    proposed = "北楼水泵的压测回执再次更正：备用泵试验压力拟将改为一百三。"
    scores = {edit1: [0.9, 0.3, 0], edit2: [0.8, 0.3, 0], unrelated: [0.7, 0.3, 0]}
    monkeypatch.setattr(NomicEmbedding, "_embed_openai", lambda self, text: scores.get(text, [1, 0, 0]))

    async def exercise():
        reader = make_server(tmp_path, tmp_path)
        writer = make_server(tmp_path, tmp_path)

        async def search(query):
            answer = await reader.call_tool("search_documents", {"query": query})
            return json.loads(answer[0].text)["passages"]

        now = "北楼水泵备用泵试验压力现在是多少？"
        earliest = "北楼水泵最早的备用泵试验压力是多少？"
        for text in (original, edit1, edit2):
            await writer.call_tool("index_document", {"text": text})
            passages = await search(now)
            assert passages[0]["quote"] == text
            assert (await search(earliest))[0]["quote"] == original

        for text in (unrelated, proposed):
            await writer.call_tool("index_document", {"text": text})
        current = await search(now)
        assert current[0]["quote"] == edit2 and current[0]["document_version"] == "current"
        old = await search(earliest)
        assert old[0]["quote"] == original and old[0]["document_version"] == "earliest"
        for query in ("现在是多少？", "北楼水泵备用泵试验压力现在和最早分别是多少？", "北楼水泵备用泵试验压力"):
            assert all("document_version" not in row for row in await search(query))

    asyncio.run(exercise())


def test_document_followup_uses_only_explicit_session_anchor(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_EMBED_BACKEND", "openai")
    monkeypatch.setenv("HR_EMBED_DIM", "3")
    monkeypatch.setattr(NomicEmbedding, "_embed_openai", lambda self, text: [1, 0, 0])

    async def exercise():
        reader = make_server(tmp_path, tmp_path)
        writer = make_server(tmp_path, tmp_path)
        original = "南岸观测站的日志：采样时间间隔为12秒。"
        change = "南岸观测站的日志更正：采样时间间隔改为18秒。"
        for text in (original, change):
            await writer.call_tool("index_document", {"text": text})
        monkeypatch.setattr(NomicEmbedding, "embed", lambda *args, **kwargs: pytest.fail("unexpected embed"))
        args = {"query": "现在是多少？", "anchor_query": "南岸观测站采样间隔最早是多少秒？"}
        result = await reader.call_tool("search_documents", args)
        assert json.loads(result[0].text)["passages"][0]["quote"] == change
        for server in (reader, writer):
            result = await server.call_tool("search_documents", {"query": "现在是多少？"})
            payload = json.loads(result[0].text)
            assert payload["status"] == "clarify" and payload["reason"] and not payload["passages"]

    asyncio.run(exercise())


def test_version_only_reader_skips_the_model_probe_and_secondary_indexes(tmp_path, monkeypatch):
    from hierarchical_retrieval.core.key_sentence import KeySentenceLibrary
    from hierarchical_retrieval.core.topic_domain import TopicDomainManager

    monkeypatch.setenv("HR_EMBED_BACKEND", "openai")
    monkeypatch.setenv("HR_EMBED_DIM", "3")
    monkeypatch.setattr(NomicEmbedding, "_embed_openai", lambda self, text: [1, 0, 0])

    async def exercise():
        writer = make_server(tmp_path, tmp_path)
        for record in ("青山项目：交付文件为a.csv。", "青山项目更正：交付文件改为b.csv。"):
            await writer.call_tool("index_document", {"text": record})
        reader = make_server(tmp_path, tmp_path)
        monkeypatch.setenv("HR_EMBED_BACKEND", "auto")
        probes = []
        monkeypatch.setattr(NomicEmbedding, "_resolve_backend", lambda self: probes.append(1) or "openai")

        def unexpected(*args, **kwargs):
            pytest.fail("a committed version does not need the secondary indexes")

        with monkeypatch.context() as patch:
            patch.setattr(KeySentenceLibrary, "__init__", unexpected)
            patch.setattr(TopicDomainManager, "__init__", unexpected)
            for query, expected in [("青山项目交付文件现在是什么？", "b.csv"), ("青山项目交付文件最早是什么？", "a.csv")]:
                result = await reader.call_tool("search_documents", {"query": query})
                assert expected in json.loads(result[0].text)["passages"][0]["quote"]
            reply = await reader.call_tool("search_documents", {"query": "最早是什么？"})
            assert json.loads(reply[0].text)["status"] == "clarify"
            assert not probes
        for query in ("青山项目交付文件", "查找交付文件"):
            result = await reader.call_tool("search_documents", {"query": query})
            assert json.loads(result[0].text)["passages"]
        assert probes == [1]

    asyncio.run(exercise())


def test_first_document_call_completes_with_stdio_open(tmp_path):
    class Embeddings(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append(request["input"])
            body = json.dumps({"data": [{"embedding": [1] + [0] * 1023}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    async def exercise(url):
        root = Path(__file__).resolve().parents[1]
        params = StdioServerParameters(command=sys.executable, cwd=root,
            args=["-m", "hierarchical_retrieval.codex_mcp", "--storage-root", str(tmp_path),
                  "--project", str(tmp_path), "--embedding-url", url],
            env={"PYTHONPATH": str(root), "HR_EMBED_BACKEND": "openai"})
        with open(os.devnull, "w") as log:
            async with stdio_client(params, errlog=log) as pipes:
                async with ClientSession(*pipes) as client:
                    await client.initialize()
                    empty = await client.call_tool("search_documents", {"query": "尚未写入的风塔"})
                    assert not empty.isError and json.loads(empty.content[0].text) == {"passages": []}
                    assert not requests_seen and not list(tmp_path.glob("*/documents"))
                    doc = "风塔叶片间歇啸叫时先测灰环的偏摆幅度，记入檀木簿。"
                    wrote = await client.call_tool("index_document", {"text": doc})
                    assert not wrote.isError
                    query = "风塔灰环的维修手册在哪里？"
                    result = await client.call_tool("search_documents", {"query": query})
                    assert not result.isError
                    assert doc in result.content[0].text
                    after_first = len(requests_seen)
                    repeat = await client.call_tool("search_documents", {"query": "请问风塔灰环的维修手册在哪儿？"})
                    assert not repeat.isError and json.loads(repeat.content[0].text) == json.loads(result.content[0].text)
                    assert len(requests_seen) == after_first

                    # A different MCP process appends while this reader's query is warm.
                    update = "风塔灰环的维修手册已移至蓝柜，原柜停用。"
                    async with stdio_client(params, errlog=log) as writer_pipes:
                        async with ClientSession(*writer_pipes) as writer:
                            await writer.initialize()
                            wrote = await writer.call_tool("index_document", {"text": update})
                            assert not wrote.isError
                    after_write = len(requests_seen)
                    refreshed = await client.call_tool("search_documents", {"query": query})
                    assert not refreshed.isError and update in refreshed.content[0].text
                    assert len(requests_seen) == after_write

    requests_seen = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Embeddings) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            asyncio.run(asyncio.wait_for(exercise(f"http://127.0.0.1:{http.server_port}"), 40))
        finally:
            http.shutdown()
