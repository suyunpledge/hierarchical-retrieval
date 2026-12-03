"""Run with the installed wheel's Python in isolated mode (-I). No model is needed."""

import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import api_server
import hierarchical_retrieval


def main():
    dist = importlib.metadata.distribution("hierarchical-retrieval")
    assert Path(api_server.__file__).resolve() == Path(dist.locate_file("api_server.py")).resolve()
    assert api_server.app.version == hierarchical_retrieval.__version__ == dist.version

    with tempfile.TemporaryDirectory() as directory:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        env = dict(os.environ, HR_STORAGE_ROOT=directory, HR_MEMORY_LIBRARIES="ops,lab", HR_API_TOKEN="")

        def request(path, body=None, library="ops"):
            data = json.dumps(body).encode() if body is not None else None
            headers = {"Content-Type": "application/json", "X-HR-Library": library, "X-HR-Agent": "visitor"}
            with urlopen(Request(base + path, data=data, headers=headers), timeout=5) as response:
                return json.load(response)

        command = [sys.executable, "-I", "-m", "uvicorn", "api_server:app", "--host", "127.0.0.1", "--port", str(port)]
        process = subprocess.Popen(command, cwd=directory, env=env, stdout=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    request("/memory-libraries")
                    break
                except OSError:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
            for index, (note, clue) in enumerate([
                ("Updated delivery receipt at Jade Wharf.", "Wharf"),
                ("更新：收货柜台改为青禾码头。", "青禾码头"),
            ], start=1):
                workspace = {"workspace_id": "demo", "topic": "handoff", "action": "note", "request_id": f"note-{index}"}
                body = {"topic_workspace": workspace, "messages": [{"role": "user", "content": note}]}
                path = "/v1/chat/completions"
                assert request(path, body)["topic_workspace"]["revision"] == index
                replay = request(path, body)["topic_workspace"]
                assert replay["revision"] == index and replay["replay"]
                query = urlencode({"topic": "handoff", "query": clue})
                lookup = "/topic-workspaces/demo/search?" + query
                hits = request(lookup)
                assert hits and hits[0]["quote"] in note and clue in hits[0]["quote"], (clue, hits)
                assert request(lookup, library="lab") == []
        finally:
            process.terminate()
            process.wait(timeout=10)
    print(f"Wheel {dist.version} passed on Python {sys.version.split()[0]}: HTTP write, replay, search and isolation.")


if __name__ == "__main__":
    main()
