"""Project-scoped Codex stdio tools for topic notes and three-tier document retrieval."""

import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from typing import Literal

from filelock import FileLock
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .config import HConfig
from .core.embedding import NomicEmbedding
from .core.document_versions import DocumentMemory
from .core.library_routing import locate_topics
from .core.retrieval import HierarchicalRetrieval
from .core.topic_workspace import TopicWorkspaceStore
from .storage.read_index_cache import ReadIndexCache


def project_directory(root, project):
    canonical = os.path.normcase(str(Path(project).resolve()))
    key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return Path(root).expanduser() / key


def make_server(root, project, *, embedding_url=None):
    directory = project_directory(root, project)
    notes = TopicWorkspaceStore(directory)
    workspace = "project"
    server = FastMCP("hierarchical_memory", instructions=(
        "在当前项目保存和查找用户要求记住的决定。跨会话提到以前的决定时先查 recall，"
        "clarify 时向用户询问区分线索。长资料用 index_document 和 search_documents。"
    ))
    read = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=write)
    def remember(topic: str, subject: str, text: str, request_id: str = "") -> dict:
        """保存用户的决定或更正原话。topic 是话题，subject 是该决定的稳定名称；更正时沿用原名称。"""
        if not subject.strip() or not text.strip():
            raise ValueError("请提供记录名称和原话。")
        result = notes.add_note(workspace, topic, text, source=subject,
                                request_id=request_id or None, include_messages=False)
        return {"topic": topic, "subject": subject, "revision": result["revision"]}

    @server.tool(annotations=read)
    def recall(query: str, clue: str = "", version: Literal["current", "matched"] = "current") -> dict:
        """按线索找事项并取现行更正。问当时原话时选 matched。澄清后保留原查询并填 clue。"""
        found = locate_topics({"default": notes}, workspace, query, clue or None)
        if found["status"] != "located":
            return found
        source = notes.source_message(workspace, found["topic"], found["message_id"], latest_note=version == "current")
        if found["topic_revision"] != source["topic_revision"]:
            return {"status": "retry", "reason": "定位期间记录已更新，请重查。"}
        return {"status": "found", "topic": found["topic"], "subject": source["source"],
                "revision": source["revision"], "quote": source["content"]}

    query_embedding = None
    index_cache = ReadIndexCache()
    document_memory = DocumentMemory()

    @contextmanager
    def documents(*, existing_only=False):
        nonlocal query_embedding
        # Writers and journal recovery always start from disk. A reader can
        # reuse individual vector stores only while holding this same lock.
        with FileLock(str(directory / "documents.lock"), timeout=90):
            root = directory / "documents"
            if existing_only and not root.exists():
                # A first search in a new project needs neither an index nor a model.
                yield None
                return
            config = HConfig(storage_root=str(root),
                             embedding_base_url=embedding_url or os.getenv("HR_EMBED_URL", HConfig.embedding_base_url),
                             embedding_backend=os.getenv("HR_EMBED_BACKEND", HConfig.embedding_backend),
                             embedding_model=os.getenv("HR_EMBED_MODEL", HConfig.embedding_model),
                             embedding_dim=int(os.getenv("HR_EMBED_DIM", HConfig.embedding_dim)),
                             retrieval_cache_size=0)
            embedding = None
            if existing_only:
                # Query vectors survive corpus changes and have a separate budget.
                config.embedding_cache_size = min(config.embedding_cache_size, 128)
                if query_embedding is None or query_embedding.config != config:
                    # Source-backed versions and clarifications need no model or endpoint probe.
                    query_embedding = NomicEmbedding(config, defer_probe=True)
                embedding = query_embedding
            if existing_only and not (root / config.cloud_cache_dir / "pending_content.json").exists():
                yield HierarchicalRetrieval(config=config, embedding=embedding, read_cache=index_cache)
            else:
                index_cache.clear()
                yield HierarchicalRetrieval(config=config, embedding=embedding)

    @server.tool(annotations=write)
    def index_document(text: str) -> dict:
        """将用户指定的资料原文存入当前项目的全文、关键句与话题索引。"""
        with documents() as engine:
            engine.cloud_cache.document_memory = document_memory
            return engine.ingest(text)

    @server.tool(annotations=read)
    def search_documents(query: str, anchor_query: str = "") -> dict:
        """检索原文和出处。省略事项时可用 anchor_query 提供本会话已确认的完整版本问题。收到 status=clarify 时先向用户追问，勿沿用旧值。"""
        nonlocal query_embedding
        with documents(existing_only=True) as engine:
            if engine is None:
                return {"passages": []}
            engine.cloud_cache.document_memory = document_memory
            evidence = engine.cloud_cache.version_evidence(query, anchor_query)
            if evidence:
                if evidence.version == "clarify":
                    return {"status": "clarify", "reason": evidence.quote, "passages": []}
                return {"passages": [{"entry_id": evidence.entry_id, "chunk": 0,
                                      "quote": evidence.quote, "document_version": evidence.version}]}
            result = engine.retrieve(query, top_k_sentences=3, top_k_context=2)
            if "Embedding 服务不可用" in result["summary"]:
                if engine.config.embedding_backend == "auto":
                    # The initial probe may have fallen back while the server was down.
                    query_embedding = None
                raise RuntimeError("文档嵌入服务不可用，请恢复服务后重试。")
        passages = []
        for item in result["full_contexts"]:
            passage = {"entry_id": item["entry_id"], "chunk": item["chunk_index"], "quote": item["chunk_text"]}
            if "document_version" in item:
                passage["document_version"] = item["document_version"]
            passages.append(passage)
        return {"passages": passages}

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path,
                        default=Path.home() / ".local" / "share" / "hierarchical-retrieval" / "codex")
    parser.add_argument("--project", type=Path, default=Path.cwd(),
                        help="Project directory whose memory is shared across Codex sessions")
    parser.add_argument("--embedding-url", help="Local Ollama or OpenAI-compatible embedding endpoint")
    args = parser.parse_args()
    # Load the Windows native library before the MCP reader blocks on stdin.
    if os.name == "nt":
        import faiss  # noqa: F401

    make_server(args.storage_root, args.project, embedding_url=args.embedding_url).run(transport="stdio")


if __name__ == "__main__":
    main()
