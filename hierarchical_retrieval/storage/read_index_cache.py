"""Reuse validated vector stores for MCP reads under the project's documents lock."""

import copy
import hashlib
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .vector_store import VectorStore


@dataclass
class _CachedIndex:
    identity: tuple
    file_bytes: int
    store: object


class ReadIndexCache:
    def __init__(self, max_bytes=32 << 20, idle_seconds=30):
        self.max_bytes = max_bytes
        self.idle_seconds = idle_seconds
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        self._timer = None
        self._deadline = 0.0

    def _identity(self, root):
        # HR publishes a ZIP by atomic replacement. Check the file identity and
        # both member checksums, including for writers predating this cache.
        path = root / "vector_snapshot.zip"
        if path.is_file():
            stat = path.stat()
            if stat.st_size > self.max_bytes:
                return None
            try:
                with zipfile.ZipFile(path) as snapshot:
                    members = tuple((info.filename, info.file_size, info.CRC) for info in snapshot.infolist())
            except zipfile.BadZipFile:
                # The normal loader reports the corrupt committed index.
                return None
            return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, members), stat.st_size

        # Legacy writers may update the two files in place with the same length
        # and timestamp. Validate their bytes, including metadata-only changes.
        files = (root / "vector_index.faiss", root / "metadata.json")
        if not all(file.is_file() for file in files):
            return None
        size = sum(file.stat().st_size for file in files)
        if size > self.max_bytes:
            return None
        digests = []
        for file in files:
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(256 << 10), b""):
                    digest.update(chunk)
            digests.append(digest.digest())
        return tuple(digests), size

    def open(self, root_dir, dimension):
        """The caller holds the cross-process lock throughout the read operation."""
        if self.max_bytes <= 0 or self.idle_seconds <= 0:
            return VectorStore(root_dir, dimension)
        key = (Path(root_dir), dimension)
        with self._lock:
            signature = self._identity(key[0])
            if signature is None:
                self._entries.pop(key, None)
                return VectorStore(root_dir, dimension)
            return self._reuse(key, *signature, lambda: VectorStore(root_dir, dimension))

    def open_registry(self, path, dimension, decode):
        """Share decoded centroids, including the vector indexes' idle and size limits."""
        data = path.read_bytes()
        if len(data) > self.max_bytes or self.idle_seconds <= 0 or self.max_bytes <= 0:
            return decode(data)
        identity = (hashlib.sha256(data).digest(),)
        with self._lock:
            domains = self._reuse((path, dimension), identity, len(data), lambda: decode(data))
        # TopicDomain is mutable. Counts and centroid changes belong to the caller.
        return copy.deepcopy(domains)

    def _reuse(self, key, identity, size, load):
        cached = self._entries.pop(key, None)
        if cached is None or cached.identity != identity:
            del cached
            used = sum(entry.file_bytes for entry in self._entries.values())
            while self._entries and (used + size > self.max_bytes or len(self._entries) >= 16):
                _, evicted = self._entries.popitem(last=False)
                used -= evicted.file_bytes
                del evicted
            cached = _CachedIndex(identity, size, load())
        self._entries[key] = cached
        self._deadline = time.monotonic() + self.idle_seconds
        if self._timer is None:
            self._schedule(self.idle_seconds)
        return cached.store

    def clear(self):
        with self._lock:
            self._entries.clear()

    def _schedule(self, delay):
        self._timer = threading.Timer(delay, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self):
        with self._lock:
            remaining = self._deadline - time.monotonic()
            if self._entries and remaining > 0:
                self._schedule(remaining)
            else:
                self._entries.clear()
                self._timer = None
