import json

import api_server as api
from fastapi.testclient import TestClient
from hierarchical_retrieval.libraries import library_root
from hierarchical_retrieval.topic_chat import workspace_store


def test_stream_releases_answer_only_after_shared_revision_check(tmp_path, monkeypatch):
    monkeypatch.setattr(api.config, "storage_root", str(tmp_path))
    monkeypatch.setattr(api, "MEMORY_LIBRARIES", {"ops"})
    monkeypatch.setattr(api, "API_TOKEN", "")
    monkeypatch.setattr(api, "CHAT_BACKEND_OPENAI", "1")
    editor = workspace_store(library_root(tmp_path, "ops"), "editor")
    editor.add_note("desk", "发货", "最早的交接码是绿码。")
    update = False

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, **kwargs):
            yield "data: " + json.dumps({"choices": [{"delta": {"content": "发货参数使用绿码。"}}]})
            if update:
                editor.add_note("desk", "发货", "最新交接码改为红码。")
            yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            yield "data: [DONE]"

    monkeypatch.setattr(api.requests, "post", lambda *a, **kw: Stream())
    with TestClient(api.app) as client:

        def stream():
            response = client.post(
                "/v1/chat/completions",
                headers={"X-HR-Library": "ops", "X-HR-Agent": "reader"},
                json={
                    "stream": True,
                    "topic_workspace": {"workspace_id": "desk", "topic": "发货"},
                    "messages": [{"role": "user", "content": "确认交接码。"}],
                },
            )
            response.raise_for_status()
            return [
                json.loads(s[6:])
                for s in response.text.splitlines()
                if s.startswith("data: ") and s != "data: [DONE]"
            ]

        good = stream()
        assert good[0]["choices"][0]["delta"]["content"] == "发货参数使用绿码。"
        assert good[-1]["choices"][0]["finish_reason"] == "stop"
        update = True
        conflict = stream()
        assert [e["error"]["type"] for e in conflict] == ["workspace_commit_error"]
