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

from hierarchical_retrieval.codex_mcp import make_server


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


def test_first_document_call_completes_with_stdio_open(tmp_path):
    class Embeddings(BaseHTTPRequestHandler):
        def do_POST(self):
            requests_seen.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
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
                    result = await client.call_tool("search_documents", {"query": "灰环"})
                    assert not result.isError
                    assert doc in result.content[0].text

    requests_seen = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Embeddings) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            asyncio.run(asyncio.wait_for(exercise(f"http://127.0.0.1:{http.server_port}"), 20))
        finally:
            http.shutdown()
