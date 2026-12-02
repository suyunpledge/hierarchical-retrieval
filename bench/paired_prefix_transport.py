"""Measure billed-style prompt counters for 24 interleaved HR turns on local llama.cpp."""

import argparse
import hashlib
import inspect
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

SCENE = "小林在站台交出了蓝色车票"
SOURCE = (
    f"第8章 清早\n两人早早等在门口，整条街上都没有别人。\n{SCENE}。\n门口的钟刚刚敲响，两人就转身出发。"
)
QUESTION = f"我指的是{SCENE}那段。照原文。谁交了什么？"


def assemble(checkout, output, fixed_read):
    # Use each checkout's own complete routing, store, and assembly stack.
    sys.path.insert(0, str(checkout))
    from api_server import ChatMessage
    from hierarchical_retrieval.topic_chat import TopicMode, prepare_turn, workspace_store

    rows = []
    with tempfile.TemporaryDirectory() as root:
        workspace_store(root).attach_source("共享", "车站", SOURCE, source="资料")
        for i in range(24):
            actor = i % 2
            profile = ("核对资料", "审核原句")[actor]
            kwargs = (
                {"agent_id": str(actor)} if "agent_id" in inspect.signature(prepare_turn).parameters else {}
            )
            turn = prepare_turn(
                TopicMode(workspace_id="共享", hot_prefix=True),
                [ChatMessage(role="system", content=profile), ChatMessage(role="user", content=QUESTION)],
                "test-model",
                root,
                3000,
                prefix_scope="local",
                chapter_cache=True,
                **kwargs,
            )
            if fixed_read and "fixed_read" in inspect.signature(turn.agent_memory_parts).parameters:
                head, tail = turn.agent_memory_parts(fixed_read=True)
            else:
                head, tail = turn.agent_memory_parts()
            if not turn.persist or not any(SCENE in m["content"] for m in tail):
                raise RuntimeError("Turn lacks fresh fact evidence")
            rows.append(
                {
                    "actor": actor,
                    "messages": turn.messages,
                    "selection": [
                        {"role": "system", "content": profile},
                        *head,
                        {"role": "user", "content": QUESTION},
                    ],
                    "evidence": "\n".join(m["content"] for m in tail),
                    "head_chars": sum(len(m["content"]) for m in head),
                }
            )
            # Identical dialogue history in both arms. The 1-token transport probes aren't scored as answers.
            turn.finish_tool_turn("已读原句。", evidence_read=True)
    output.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def metered_call(client, url, messages, slot, stage, *, tools=None, choice=None):
    req = {
        "messages": messages,
        "max_tokens": 64 if stage == "select" else 1,
        "temperature": 0,
        "cache_prompt": True,
    }
    if slot is not None:
        req["id_slot"] = slot
    if tools:
        req.update(tools=tools, tool_choice=choice)
    resp = client.post(url + "/v1/chat/completions", json=req, timeout=90)
    resp.raise_for_status()
    data = resp.json()
    use, timings = data["usage"], data["timings"]
    total = use["prompt_tokens"]
    cached, evaluated = timings["cache_n"], timings["prompt_n"]
    if total != cached + evaluated or use["prompt_tokens_details"]["cached_tokens"] != cached:
        raise RuntimeError("Inconsistent server prefill counters")
    wire = json.dumps(req, sort_keys=True, ensure_ascii=False).encode()
    return data["choices"][0]["message"], {
        "stage": stage,
        "slot": slot,
        "input": total,
        "cached": cached,
        "evaluated": evaluated,
        "generated": use["completion_tokens"],
        "request_sha256": hashlib.sha256(wire).hexdigest(),
    }


def tool_cycle(client, url, row, select_slot, answer_slot, work, fixed_read):
    definition = {
        "type": "function",
        "function": {
            "name": "read_turn",
            "description": "Read the evidence for this turn.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }
    expected = "required" if fixed_read else {"type": "function", "function": {"name": "read_turn"}}
    request = row["selection"]
    message, select = metered_call(
        client, url, request, select_slot, "select", tools=[definition], choice=expected
    )
    (call,) = message["tool_calls"]
    if call["function"]["name"] != "read_turn" or json.loads(call["function"]["arguments"]) != {}:
        raise ValueError("Agent failed to request the evidence")
    source = work / "current.txt"
    source.write_text(row["evidence"], encoding="utf-8")
    rpc = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "read_turn", "arguments": {}},
    }
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("topic_memory_tool.py"))],
        input=json.dumps(rpc) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env={**os.environ, "HR_AGENT_TURN_FILE": str(source), "PYTHONUTF8": "1"},
        check=True,
    )
    content = json.loads(proc.stdout)["result"]["content"][0]["text"]
    if content != row["evidence"]:
        raise RuntimeError("Incomplete current evidence returned by tool")
    # The host maps this sole call to the same within-request identifier in each arm.
    call = {**call, "id": "turn-read"}
    reply = {"role": "assistant", "content": message.get("content") or "", "tool_calls": [call]}
    tool = {"role": "tool", "content": content, "tool_call_id": call["id"]}
    _, answer = metered_call(
        client, url, [*request, reply, tool], answer_slot, "answer", tools=[definition], choice="auto"
    )
    return [select, answer]


def measure(server, gguf, rows, policy, log_path, port, use_tool, slots, fixed_read):
    from hierarchical_retrieval.core.agent_sessions import AgentCacheSlots

    affinity = AgentCacheSlots(slots)
    url = f"http://127.0.0.1:{port}"
    flags = [
        str(server),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        str(slots),
        "-c",
        "8192",
        "-ngl",
        "60",
        "--no-warmup",
        "--reasoning-budget",
        "0",
        "--cache-ram",
        "0",
    ]
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            flags,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            with requests.Session() as client:
                client.trust_env = False
                timeout = time.monotonic() + 120
                while proc.poll() is None and time.monotonic() < timeout:
                    try:
                        if client.get(url + "/health", timeout=1).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.2)
                else:
                    raise RuntimeError(
                        "Could not start llama-server: " + log_path.read_text(errors="replace")[-500:]
                    )
                audit = []
                assigned = set()
                for i, row in enumerate(rows):
                    owner = ("共享", row["actor"])
                    if policy == "per_agent_phase_slot":
                        slot = affinity.select((*owner, "select"))
                        answer_slot = affinity.select((*owner, "answer"))
                    elif policy == "per_agent_slot":
                        slot = answer_slot = affinity.select(owner)
                    else:
                        slot = answer_slot = 0 if policy == "shared_slot" else None
                    if use_tool:
                        calls = tool_cycle(client, url, row, slot, answer_slot, log_path.parent, fixed_read)
                    else:
                        _, receipt = metered_call(client, url, row["messages"], slot, "full")
                        calls = [receipt]
                    for call in calls:
                        if call["slot"] not in assigned and call["cached"]:
                            raise RuntimeError("Cold slot reported cached input")
                        assigned.add(call["slot"])
                        audit.append(
                            {
                                "q": i + 1,
                                "actor": row["actor"],
                                "head_chars": row["head_chars"],
                                **call,
                            }
                        )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
    sums = {k: sum(r[k] for r in audit) for k in ("input", "cached", "evaluated")}
    stages = {}
    for stage in dict.fromkeys(r["stage"] for r in audit):
        matched = [r for r in audit if r["stage"] == stage]
        stages[stage] = {k: sum(r[k] for r in matched) for k in sums}
    return {**sums, "hit": sums["cached"] / sums["input"], "stages": stages, "requests": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", required=True, type=Path, help="Checkout of the public comparison baseline (b800f180f827)"
    )
    parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--server", type=Path, required=True, help="Local llama-server executable")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixed-read",
        action="store_true",
        help="Tell HR there is exactly one mandatory, no-argument evidence read",
    )
    parser.add_argument(
        "--slots",
        type=int,
        choices=(2, 4),
        default=2,
        help="With --tool-cycle and four slots, compare per-agent, per-phase and automatic scheduling",
    )
    parser.add_argument(
        "--tool-cycle",
        action="store_true",
        help="Send a real forced read_turn call and its MCP result using per-agent slots",
    )
    parser.add_argument("--assemble", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixed_read and not (args.tool_cycle or args.assemble):
        parser.error("--fixed-read requires --tool-cycle")
    if args.assemble:
        assemble(args.assemble.resolve(), args.output, args.fixed_read)
        return
    repo = {"before": args.baseline.resolve(), "after": args.candidate.resolve()}
    sys.path.insert(0, str(repo["after"]))
    version = subprocess.run([str(args.server), "--version"], check=True, capture_output=True, text=True)
    digest = hashlib.sha256()
    with args.gguf.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    result = {
        "server": (version.stdout or version.stderr).strip().splitlines()[0],
        "model_file": args.gguf.name,
        "model_sha256": digest.hexdigest(),
        "slots": args.slots,
        "host_declares_fixed_read": args.fixed_read,
        "slot_context_tokens": 8192 // args.slots,
        "design": "24 alternating turns, identical source, question and finished history. One final output token. "
        "New server per arm and scheduling policy, idle slot RAM backup disabled; all requests sequential.",
        "transport": "two-stage read_turn MCP call"
        if args.tool_cycle
        else "one full request per user turn",
        "summary": {},
    }
    with tempfile.TemporaryDirectory(prefix="hr-prefill-") as tmp:
        for arm, checkout in repo.items():
            dump = Path(tmp) / f"{arm}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--baseline",
                str(repo["before"]),
                "--server",
                str(args.server),
                "--gguf",
                str(args.gguf),
                "--assemble",
                str(checkout),
                "--output",
                str(dump),
            ]
            if args.fixed_read:
                command.append("--fixed-read")
            subprocess.run(command, check=True, env={**os.environ, "PYTHONUTF8": "1"})
            rows = json.loads(dump.read_bytes())
            result["summary"][arm] = {}
            policies = ("shared_slot", "per_agent_slot", "server_auto")
            if args.tool_cycle:
                policies = (
                    ("per_agent_slot", "per_agent_phase_slot", "server_auto")
                    if args.slots == 4
                    else ("per_agent_slot",)
                )
            for policy in policies:
                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    port = s.getsockname()[1]
                run = measure(
                    args.server.resolve(),
                    args.gguf.resolve(),
                    rows,
                    policy,
                    Path(tmp) / "runner.log",
                    port,
                    args.tool_cycle,
                    args.slots,
                    args.fixed_read,
                )
                result["summary"][arm][policy] = run
                print(arm, policy, run["input"], run["evaluated"], run["hit"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
