"""A failed generation must leave the same workspace request retryable."""

import json

import pytest
from fastapi.testclient import TestClient

import api_server as api
from hierarchical_retrieval.topic_chat import workspace_store


def test_accounting_only_stream_frame_preserves_usage_without_ending_the_turn():
    usage = {"prompt_tokens": 31, "completion_tokens": 4}
    assert api._stream_parts({"usage": usage}, True, True) == ("", None, usage)


@pytest.mark.parametrize(
    ("openai", "bad_frame", "error_type"),
    [
        (True, "data: [DONE]", "incomplete_stream"),
        (True, "data: null", "invalid_stream"),
        (
            True,
            'data: {"choices":[{"delta":{"content":["invalid"]},"finish_reason":"stop"}]}',
            "invalid_stream",
        ),
        (False, '{"message":{"content":"partial"},"done":"false"}', "invalid_stream"),
    ],
)
def test_invalid_frame_cannot_commit_or_poison_request_retry(
    tmp_path, monkeypatch, openai, bad_frame, error_type
):
    monkeypatch.setattr(api.config, "storage_root", str(tmp_path))
    monkeypatch.setattr(api, "API_TOKEN", "")
    monkeypatch.setattr(api, "_chat_backend_is_openai", lambda: openai)
    first = (
        'data: {"choices":[{"delta":{"content":"unfinished"}}]}'
        if openai
        else '{"message":{"content":"unfinished"},"done":false}'
    )
    good = (
        'data: {"choices":[{"delta":{"content":"verified"},"finish_reason":"stop"}]}'
        if openai
        else '{"message":{"content":"verified"},"done":true}'
    )
    streams = iter([[first, bad_frame], [good]])

    class Upstream:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, **_):
            return iter(next(streams))

    monkeypatch.setattr(api.requests, "post", lambda *args, **kwargs: Upstream())
    request = {
        "stream": True,
        "topic_workspace": {"workspace_id": "desk", "topic": "delivery", "request_id": "one"},
        "messages": [{"role": "user", "content": "Confirm the receipt."}],
    }
    store = workspace_store(str(tmp_path), "reader")
    with TestClient(api.app) as client:

        def ask():
            response = client.post("/v1/chat/completions", json=request, headers={"X-HR-Agent": "reader"})
            response.raise_for_status()
            lines = response.text.splitlines()
            assert lines[-2] == "data: [DONE]"
            return [json.loads(line[6:]) for line in lines if line.startswith("data: {")]

        assert [e.get("error", {}).get("type") for e in ask()] == [error_type]
        assert store.snapshot("desk", "delivery")["revision"] == 0
        for _ in range(2):
            events = ask()
            assert events[0]["choices"][0]["delta"]["content"] == "verified"
            assert events[-1]["choices"][0]["finish_reason"] == "stop"
            assert store.snapshot("desk", "delivery")["revision"] == 1


@pytest.mark.parametrize("stream_first", [False, True])
def test_retry_after_restart_preserves_length_finish_across_protocol_modes(
    tmp_path, monkeypatch, stream_first
):
    monkeypatch.setattr(api.config, "storage_root", str(tmp_path))
    monkeypatch.setattr(api, "API_TOKEN", "")
    monkeypatch.setattr(api, "_chat_backend_is_openai", lambda: True)
    calls = []

    class LimitedReply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, **_):
            yield 'data: {"choices":[{"delta":{"content":"cut off"},"finish_reason":"length"}]}'

        def json(self):
            return {"choices": [{"message": {"content": "cut off"}, "finish_reason": "length"}]}

    def generate(*args, **kwargs):
        calls.append(1)
        return LimitedReply()

    monkeypatch.setattr(api.requests, "post", generate)
    request = {
        "topic_workspace": {"workspace_id": "desk", "topic": "delivery", "request_id": "one"},
        "messages": [{"role": "user", "content": "Confirm the receipt."}],
    }
    for streaming in (stream_first, not stream_first, stream_first):
        workspace_store.cache_clear()
        with TestClient(api.app) as client:
            res = client.post("/v1/chat/completions", json={**request, "stream": streaming})
            res.raise_for_status()
            if streaming:
                frames = [
                    json.loads(line[6:]) for line in res.text.splitlines() if line.startswith("data: {")
                ]
                assert frames[0]["choices"][0]["delta"]["content"] == "cut off"
                choice = frames[-1]["choices"][0]
            else:
                choice = res.json()["choices"][0]
                assert choice["message"]["content"] == "cut off"
            assert choice["finish_reason"] == "length"
    assert len(calls) == 1


@pytest.mark.parametrize("openai", [True, False])
def test_explicitly_unfinished_nonstream_response_does_not_claim_request_id(tmp_path, monkeypatch, openai):
    monkeypatch.setattr(api.config, "storage_root", str(tmp_path))
    monkeypatch.setattr(api, "API_TOKEN", "")
    monkeypatch.setattr(api, "_chat_backend_is_openai", lambda: openai)
    outcomes = iter([False, True])

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            done = next(outcomes)
            message = {"content": "verified" if done else "unfinished"}
            if openai:
                return {"choices": [{"message": message, "finish_reason": "stop" if done else None}]}
            return {"message": message, "done": done}

    monkeypatch.setattr(api.requests, "post", lambda *a, **k: Reply())
    body = {
        "messages": [{"role": "user", "content": "Confirm receipt."}],
        "topic_workspace": {"workspace_id": "desk", "topic": "draft", "request_id": "same"},
    }
    with TestClient(api.app) as client:
        url = "/v1/chat/completions"
        assert client.post(url, json=body).status_code == 502
        assert workspace_store(str(tmp_path)).snapshot("desk", "draft")["revision"] == 0
        assert client.post(url, json=body).json()["choices"][0]["message"]["content"] == "verified"
        assert client.post(url, json=body).json()["topic_workspace"]["replay"]
