"""Compare scoped retrieval under identical library headers, using real local embeddings.

Run with the implementation under test first on PYTHONPATH. Each run uses a fresh
temporary data directory. No chat model or provider cache is involved.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hr-library-") as root:
        os.environ.update(HR_STORAGE_ROOT=root, HR_MEMORY_LIBRARIES="ops,lab", HR_API_TOKEN="")
        import api_server
        from fastapi.testclient import TestClient

        with TestClient(api_server.app) as client:
            facts = {"ops": "青禾码头", "lab": "林泉书屋"}
            headers = {name: {"X-HR-Library": name} for name in facts}

            def call(method, path, bank, **kwargs):
                response = client.request(method, path, headers=headers[bank], **kwargs)
                response.raise_for_status()
                return response.json()

            for bank, value in facts.items():
                call("POST", "/ingest", bank, json={"text": f"夜班交接时请把保管钥匙送到{value}。"})
            questions = ("夜班的保管钥匙送到哪里？", "这次夜班把钥匙交到什么地方？")
            rows = []
            for i in range(24):
                bank = ("ops", "lab")[i % 2]
                query = questions[i // 2 % 2]
                result = call("POST", "/retrieve", bank, json={"query": query})
                evidence = json.dumps(result["full_contexts"], ensure_ascii=False)
                other = next(name for name in facts if name != bank)
                rows.append(
                    {
                        "library": bank,
                        "query": query,
                        "expected_in_evidence": facts[bank] in evidence,
                        "other_in_evidence": facts[other] in evidence,
                    }
                )
            stats = {name: call("GET", "/stats", name)["cache"]["retrieval"] for name in facts}
            result = {
                "turns": rows,
                "retrieval_cache_by_endpoint": stats,
                "only_selected_evidence": sum(
                    row["expected_in_evidence"] and not row["other_in_evidence"] for row in rows
                ),
            }
        # FAISS/SQLite files can be removed after their connections are closed.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
