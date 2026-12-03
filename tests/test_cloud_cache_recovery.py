import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hierarchical_retrieval.config import HConfig
from hierarchical_retrieval.core.cloud_cache import CloudCache
from hierarchical_retrieval.storage.local_storage import LocalStorage


class Embedding:
    def embed_batch(self, texts, strict=True):
        return [np.ones(3, dtype=np.float32) for text in texts]


def open_cache(root):
    return CloudCache(Embedding(), HConfig(storage_root=str(root), embedding_dim=3))


@pytest.mark.parametrize(
    "bad_batch",
    [
        [],
        [np.ones(3), np.ones(3)],
        [np.zeros(3)],
        [np.ones(4)],
        [np.array([np.nan, 0, 1])],
    ],
)
def test_incomplete_or_invalid_embedding_batch_never_publishes_text(tmp_path, monkeypatch, bad_batch):
    cache = open_cache(tmp_path)
    with monkeypatch.context() as fault:
        fault.setattr(cache.embedding, "embed_batch", lambda chunks, strict: bad_batch)
        with pytest.raises(ValueError, match="one valid vector per chunk"):
            cache.store("one chunk")
    assert cache.count() == cache._vector_store.count() == 0
    assert not cache.has_content("one chunk")
    reopened = open_cache(tmp_path)
    eid = reopened.store("one chunk", {"timestamp": 987})
    assert reopened.get_metadata(eid)["timestamp"] == 987
    assert reopened.has_content("one chunk")
    assert reopened.count() == reopened._vector_store.count() == 1


@pytest.mark.parametrize("boundary", ["before_vectors", "after_vectors", "before_hash_removal"])
def test_interrupted_delete_removes_all_parts_on_restart(tmp_path, boundary):
    cache = open_cache(tmp_path)
    kept = cache.store("keep this note")
    deleted = cache.store("delete this note")
    program = """
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "tests"))
from test_cloud_cache_recovery import open_cache
store = open_cache(sys.argv[1])
replace = os.replace
def crash(src, dst):
    target = Path(dst).name
    if target == "vector_snapshot.zip" and sys.argv[3] == "before_vectors":
        os._exit(76)
    if target == "content_index.json" and sys.argv[3] == "before_hash_removal":
        os._exit(76)
    replace(src, dst)
    if target == "vector_snapshot.zip" and sys.argv[3] == "after_vectors":
        os._exit(76)
os.replace = crash
store.delete_entry(sys.argv[2])
"""
    proc = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), deleted, boundary],
        cwd=Path(__file__).resolve().parents[1],
        timeout=30,
        check=False,
    )
    assert proc.returncode == 76
    reopened = open_cache(tmp_path)
    assert reopened.list_entries() == [kept]
    assert not reopened.has_content("delete this note")
    assert reopened.get_full_text(deleted) is None
    assert reopened.search_in_entry_by_vector(np.ones(3), deleted) == []
    assert reopened.attach_full_text([{"entry_id": deleted, "chunk_text": "old summary"}]) == []
    assert reopened._vector_store.count() == 1
    assert reopened.store("delete this note") != deleted
    final = open_cache(tmp_path)
    assert final.has_content("delete this note")
    assert final.count() == final._vector_store.count() == 2


@pytest.mark.parametrize("after", [False, True])
def test_process_exit_during_content_hash_publication(tmp_path, after):
    first = open_cache(tmp_path).store("first note")
    program = """
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "tests"))
from test_cloud_cache_recovery import open_cache
store = open_cache(sys.argv[1])
replace = os.replace
def crash(src, dst):
    if Path(dst).name == 'content_index.json':
        if sys.argv[2] == 'after':
            replace(src, dst)
        os._exit(75)
    return replace(src, dst)
os.replace = crash
store.store('second note')
"""
    terminated = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), "after" if after else "before"],
        cwd=Path(__file__).resolve().parents[1],
        timeout=30,
        check=False,
    )
    assert terminated.returncode == 75
    reopened = open_cache(tmp_path)
    assert reopened.count() == reopened._vector_store.count() == 1 + int(after)
    assert reopened.has_content("second note") is after
    second = reopened.store("second note")
    final = open_cache(tmp_path)
    assert final.store("second note") == second != first
    assert final.count() == final._vector_store.count() == 2
    assert final.get_full_text(second) == "second note"


def test_content_sidecar_io_error_is_reported_and_can_be_retried(tmp_path, monkeypatch):
    cache = open_cache(tmp_path)
    first = cache.store("first")
    replace = os.replace

    def no_space(src, dst):
        if Path(dst).name == "content_index.json":
            raise OSError("volume full")
        return replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", no_space)
        with pytest.raises(OSError, match="volume full"):
            cache.store("next")
    assert cache.list_entries() == [first]
    assert not cache.has_content("next")
    second = cache.store("next")
    reopened = open_cache(tmp_path)
    assert reopened.store("next") == second
    assert reopened.count() == reopened._vector_store.count() == 2


@pytest.mark.parametrize("damage", ["missing", "stale", "invalid"])
def test_restore_legacy_dedupe_index_from_complete_text_and_vectors(tmp_path, damage):
    cache = open_cache(tmp_path)
    first = cache.store("a")
    second = cache.store("b")
    path = cache._content_index_path
    if damage == "missing":
        path.unlink()
    elif damage == "invalid":
        path.write_text("{", encoding="utf-8")
    else:
        index = cache._content_index
        path.write_text(json.dumps({k: v for k, v in index.items() if v == first}), encoding="utf-8")
    for _ in range(2):
        cache = open_cache(tmp_path)
        assert cache.store("a") == first
        assert cache.store("b") == second
        assert cache.count() == cache._vector_store.count() == 2


@pytest.mark.parametrize("format", ["legacy", "altered_digest"])
def test_repair_hash_pointing_to_different_valid_source(tmp_path, monkeypatch, format):
    cache = open_cache(tmp_path)
    first = cache.store("first note")
    second = cache.store("second note")
    path = cache._content_index_path
    index = json.loads(path.read_text(encoding="utf-8"))
    second_digest = hashlib.sha256(b"second note").hexdigest()
    index["entries"][second_digest] = first
    stored = index["entries"] if format == "legacy" else index
    path.write_text(json.dumps(stored), encoding="utf-8")

    repaired = open_cache(tmp_path)
    assert repaired.store("first note") == first
    assert repaired.store("second note") == second
    assert repaired.get_full_text(second) == "second note"
    assert repaired.count() == repaired._vector_store.count() == 2
    assert json.loads(path.read_text(encoding="utf-8"))["entries"][second_digest] == second

    load_record = LocalStorage.load
    def check_read(self, key):
        assert not key.startswith("cc_"), "healthy restart read an original record"
        return load_record(self, key)

    monkeypatch.setattr(LocalStorage, "load", check_read)
    assert open_cache(tmp_path).store("second note") == second


@pytest.mark.parametrize("legacy", [True, False])
def test_reject_sidecar_that_reuses_source_without_vectors(tmp_path, legacy):
    cache = open_cache(tmp_path)
    eid = cache.store("original note")
    path = cache._content_index_path
    if legacy:
        path.write_text(json.dumps(cache._content_index), encoding="utf-8")
    original_mapping = path.read_bytes()
    cache._vector_store.delete(f"{eid}_chunk_0")
    with pytest.raises(RuntimeError, match=f"{eid}_chunk_0.*original is preserved"):
        open_cache(tmp_path)
    assert path.read_bytes() == original_mapping
    assert cache._text_store.load(eid)["full_text"] == "original note"
    assert cache._vector_store.count() == 0
