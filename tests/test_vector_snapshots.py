import json
import os
import subprocess
import sys
import time
import weakref
from pathlib import Path

import faiss
import numpy as np
import pytest

from hierarchical_retrieval.storage.vector_store import VectorStore
from hierarchical_retrieval.storage.read_index_cache import ReadIndexCache

VECTORS = np.eye(3, dtype=np.float32)


@pytest.mark.parametrize("after_publication", [False, True])
@pytest.mark.parametrize("already_populated", [False, True])
def test_killed_writer_recovers_one_complete_snapshot(tmp_path, after_publication, already_populated):
    if already_populated:
        VectorStore(str(tmp_path), 3).add("first", VECTORS[0])

    # A real process exit skips Python cleanup, including exception handlers.
    program = """
import os, sys
from pathlib import Path
import numpy as np
from hierarchical_retrieval.storage.vector_store import VectorStore
real_replace = os.replace
def stop(src, dst):
    if Path(dst).name == "vector_snapshot.zip":
        if sys.argv[2] == "after":
            real_replace(src, dst)
        os._exit(74)
    return real_replace(src, dst)
os.replace = stop
VectorStore(sys.argv[1], 3).add("second", np.eye(3, dtype=np.float32)[1])
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), "after" if after_publication else "before"],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        timeout=30,
    )
    assert result.returncode == 74
    reopened = VectorStore(str(tmp_path), 3)
    assert reopened.count() == int(already_populated) + int(after_publication)
    assert reopened.list_keys() == (
        (["first"] if already_populated else []) + (["second"] if after_publication else [])
    )
    reopened.add_many([("second", VECTORS[1], None), ("third", VECTORS[2], None)])
    durable = VectorStore(str(tmp_path), 3)
    assert durable.index.ntotal == durable.count() == 2 + int(already_populated)
    for key, vec in [("second", VECTORS[1]), ("third", VECTORS[2])]:
        best = durable.search(vec, 1)[0]
        assert (best["id"], best["score"]) == (key, 1.0)


@pytest.mark.parametrize("operation", ["add", "add_many", "update", "delete"])
def test_failed_write_is_absent_from_live_reads_and_can_be_retried(tmp_path, monkeypatch, operation):
    store = VectorStore(str(tmp_path), 3)
    store.add("A", VECTORS[0], {"entry_id": "original"})
    operations = {
        "add": lambda: store.add("B", VECTORS[1], {"entry_id": "new"}),
        "add_many": lambda: store.add_many([("B", VECTORS[1], {"entry_id": "new"})]),
        "update": lambda: store.update_metadata("A", {"entry_id": "new"}),
        "delete": lambda: store.delete("A"),
    }

    def reject(src, dst):
        raise OSError("volume full")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", reject)
        with pytest.raises(OSError, match="volume full"):
            operations[operation]()
    for view in [store, VectorStore(str(tmp_path), 3)]:
        assert view.list_keys() == ["A"]
        assert view.get_metadata("A")["entry_id"] == "original"
        assert view.vectors_by_entry("new") == []
        assert view.search(VECTORS[0], 1)[0]["id"] == "A"

    operations[operation]()
    for view in [store, VectorStore(str(tmp_path), 3)]:
        if operation == "delete":
            assert view.list_keys() == []
            assert view.vectors_by_entry("original") == []
        else:
            key = "A" if operation == "update" else "B"
            assert view.vectors_by_entry("new")[0][0] == key
            assert view.list_keys() == (["A"] if operation == "update" else ["A", "B"])


def legacy_pair(root, row_count):
    idx = faiss.IndexFlatIP(3)
    idx.add(VECTORS[:row_count])
    faiss.write_index(idx, str(root / "vector_index.faiss"))
    meta = {
        "id_map": {"old": 0},
        "reverse_map": {"0": "old"},
        "metadata": {"old": {"entry_id": "entry"}},
        "next_id": 1,
        "dimension": 3,
    }
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_legacy_pair_upgrades_without_losing_source_rows(tmp_path):
    legacy_pair(tmp_path, 1)
    store = VectorStore(str(tmp_path), 3)
    assert store.search_by_entry(VECTORS[0], "entry")[0]["id"] == "old"
    store.add("new", VECTORS[1])
    reopened = VectorStore(str(tmp_path), 3)
    assert reopened.search(VECTORS[0], 1)[0]["id"] == "old"
    assert reopened.search(VECTORS[1], 1)[0]["id"] == "new"


def test_cached_read_tracks_legacy_pair_and_snapshot_publications(tmp_path):
    legacy_pair(tmp_path, 1)
    cache = ReadIndexCache()
    old = cache.open(tmp_path, 3)
    assert cache.open(tmp_path, 3) is old

    meta = tmp_path / "metadata.json"
    stat = meta.stat()
    meta.write_bytes(meta.read_bytes().replace(b'"entry"', b'"other"'))
    os.utime(meta, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    updated = cache.open(tmp_path, 3)
    assert updated.get_metadata("old")["entry_id"] == "other"
    # Update only the vector, again preserving the file length and timestamp.
    idx = tmp_path / "vector_index.faiss"
    stat = idx.stat()
    new_index = faiss.IndexFlatIP(3)
    new_index.add(VECTORS[1:2])
    faiss.write_index(new_index, str(idx))
    os.utime(idx, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert cache.open(tmp_path, 3).search(VECTORS[1], 1)[0]["score"] == pytest.approx(1)

    VectorStore(str(tmp_path), 3).add("new", VECTORS[2])
    published = cache.open(tmp_path, 3)
    assert published.count() == 2 and cache.open(tmp_path, 3) is published
    VectorStore(str(tmp_path), 3).update_metadata("new", {"version": 2})
    assert cache.open(tmp_path, 3).get_metadata("new") == {"version": 2}
    (tmp_path / "vector_snapshot.zip").write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="拒绝使用空索引"):
        cache.open(tmp_path, 3)


def test_read_cache_evicts_by_budget_and_releases_idle_indexes(tmp_path):
    for name in ("a", "b"):
        VectorStore(str(tmp_path / name), 3).add("row", VECTORS[0])
    size = (tmp_path / "a/vector_snapshot.zip").stat().st_size
    small = ReadIndexCache(max_bytes=size - 1)
    assert small.open(tmp_path / "a", 3) is not small.open(tmp_path / "a", 3)
    cache = ReadIndexCache(max_bytes=size, idle_seconds=0.1)
    first = weakref.ref(cache.open(tmp_path / "a", 3))
    second = weakref.ref(cache.open(tmp_path / "b", 3))
    assert first() is None
    assert second() is not None
    deadline = time.monotonic() + 3
    while second() is not None and time.monotonic() < deadline:
        time.sleep(.02)
    assert second() is None


def test_registry_reuse_validates_bytes_dimension_and_mutable_copies(tmp_path):
    path = tmp_path / "domain_registry.json"
    path.write_bytes(b'[{"entry_count":1}]')
    original = path.stat()
    calls = []

    def decode(data):
        calls.append(data)
        return json.loads(data)

    cache = ReadIndexCache()
    cache.open_registry(path, 3, decode)[0]["entry_count"] = 99
    assert cache.open_registry(path, 3, decode)[0]["entry_count"] == 1
    assert len(calls) == 1
    path.write_bytes(b'[{"entry_count":2}]')
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert cache.open_registry(path, 3, decode)[0]["entry_count"] == 2
    cache.open_registry(path, 4, decode)
    cache.clear()
    cache.open_registry(path, 4, decode)
    assert len(calls) == 4
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        cache.open_registry(path, 4, decode)


def test_torn_legacy_pair_is_rejected_before_new_rows_can_be_mislabeled(tmp_path):
    legacy_pair(tmp_path, 2)
    with pytest.raises(RuntimeError, match="行数"):
        VectorStore(str(tmp_path), 3)
    assert not (tmp_path / "vector_snapshot.zip").exists()


def test_corrupt_new_snapshot_cannot_silently_revert_to_old_legacy_files(tmp_path):
    legacy_pair(tmp_path, 1)
    VectorStore(str(tmp_path), 3).add("new", VECTORS[1])
    (tmp_path / "vector_snapshot.zip").write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="拒绝使用空索引"):
        VectorStore(str(tmp_path), 3)


def test_bad_metadata_mid_batch_never_consumes_a_row_id(tmp_path):
    store = VectorStore(str(tmp_path), 3)
    store.add("A", VECTORS[0])
    with pytest.raises(ValueError, match="entry_id"):
        store.add_many([("B", VECTORS[1], {}), ("C", VECTORS[2], {"entry_id": []})])
    with pytest.raises(ValueError, match="entry_id"):
        store.update_metadata("A", {"entry_id": ["new"]})
    for view in (store, VectorStore(str(tmp_path), 3)):
        assert view.list_keys() == ["A"]
        assert view.index.ntotal == 1
    store.add_many([("B", VECTORS[1], {}), ("C", VECTORS[2], {})])
    assert VectorStore(str(tmp_path), 3).search(VECTORS[2], 1)[0]["id"] == "C"


def test_iterator_failure_cannot_partially_delete_an_entry(tmp_path):
    store = VectorStore(str(tmp_path), 3)
    store.add("A", VECTORS[0])

    def keys():
        yield "A"
        raise OSError("interrupted source")

    with pytest.raises(OSError):
        store.delete_many(keys())
    assert store.list_keys() == ["A"]
    assert VectorStore(str(tmp_path), 3).list_keys() == ["A"]


def test_external_metadata_edits_do_not_change_the_committed_store(tmp_path):
    store = VectorStore(str(tmp_path), 3)
    data = {"entry_id": "A", "items": [3]}
    store.add("row", VECTORS[0], data)
    data["entry_id"] = "B"
    store.search(VECTORS[0], 1)[0]["metadata"]["items"].append(5)
    assert store.get_metadata("row") == {"entry_id": "A", "items": [3]}
