"""Expose the current turn's evidence as a read-only tool over MCP stdio."""

import json
import os
import sys
from pathlib import Path


def main():
    current = Path(os.environ["HR_AGENT_TURN_FILE"])
    tool = {
        "name": "read_turn",
        "description": "Read this question's retrieved evidence, edition corrections and answer requirements.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    }
    for raw in sys.stdin.buffer:
        request = json.loads(raw)
        if "id" not in request:
            continue
        method = request.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": request["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "topic-memory", "version": "1.0"},
            }
        elif method == "tools/list":
            result = {"tools": [tool]}
        elif method == "tools/call" and request["params"].get("name") == tool["name"]:
            result = {"content": [{"type": "text", "text": current.read_text("utf8")}]}
        elif method == "ping":
            result = {}
        else:
            print(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "error": {"code": -32601, "message": "Unknown method"},
                    }
                ),
                flush=True,
            )
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


if __name__ == "__main__":
    main()
