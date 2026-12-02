"""Exercise real Keystone workers against shared and isolated HR libraries on local Ollama."""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

TOPIC = "分拣交接"
QUERY = "收货柜台"
WORKSPACE = "parcel-audit"


def pending_source(events):
    """Return the latest matched source if the reader has yet to open it."""
    latest = None
    opened = False
    for event in events:
        if not event["ok"] or event["args"].get("library") != "ops" or event["args"].get("topic") != TOPIC:
            continue
        result = event["result"]
        if result.get("library") != "ops" or result.get("topic") != TOPIC:
            continue
        if event["tool"] == "topic_search":
            for hit in result["matches"]:
                key = hit["revision"], hit["message_id"]
                if latest is None or key > latest:
                    latest, opened = key, False
        elif (
            event["tool"] == "topic_source"
            and latest == (result["revision"], result["message_id"])
            and event["args"].get("message_id") == result["message_id"]
        ):
            opened = True
    return latest[1] if latest is not None and not opened else None


def worker(role, root, model_name, url, notes):
    from keystone.loop import Agent, LoopLimits
    from keystone.model import ModelRouter, Provider
    from keystone.policy import Mode, Policy, Sandbox
    from keystone.tools import ToolRegistry

    from hierarchical_retrieval.keystone_topics import register_memory_tools

    events = []

    class RecordingRegistry(ToolRegistry):
        def register(self, spec, **kwargs):
            def call(args, ctx):
                result = spec.handler(args, ctx)
                value = json.loads(result.content) if result.ok else result.error
                events.append({"tool": spec.name, "args": args.copy(), "ok": result.ok, "result": value})
                return result

            return super().register(replace(spec, handler=call), **kwargs)

    home, work = root / role / "home", root / role / "workspace"
    home.mkdir(parents=True)
    work.mkdir()
    os.environ["KEYSTONE_HOME"] = str(home)
    read_tools = ["topic_search", "topic_source"]
    registry = RecordingRegistry(expose=["topic_note"] if role == "writer" else read_tools)
    # The shared reader starts in the empty library and must explicitly choose ops.
    register_memory_tools(
        registry,
        root / "memory",
        WORKSPACE,
        library="ops" if role == "writer" else "lab",
        agent_id=role,
        **({"libraries": ("lab", "ops")} if role == "shared" else {}),
    )
    provider = Provider("local", url, service="ollama", default_model=model_name, temperature=0)
    agent = Agent(
        home=home,
        workspace=work,
        registry=registry,
        planning="none",
        project_rules=False,
        policy=Policy(
            workspace=work, mode=Mode.ACCEPT_EDITS, sandbox=Sandbox.WORKSPACE_WRITE, non_interactive=True
        ),
        router=ModelRouter([provider], chain=[(provider.name, model_name)]),
        limits=LoopLimits(max_steps=8, context_chars=16000),
    )
    if role == "writer":
        prompts = [
            f"用 topic_note 把这句原话保存到话题「{TOPIC}」，保存后停下来。原话：{note}" for note in notes
        ]
    else:
        lib = "对每次工具调用都显式选择 library=ops。" if role == "shared" else "在当前库核对。"
        prompts = [
            (
                f"{lib}用 topic_search 在话题「{TOPIC}」检索「{QUERY}」。"
                "有结果时，取最新更正的 message_id，调用 topic_source 展开原话，"
                "最后只回答当前收货柜台的编号。搜索为空就回答 NO_RECORD。"
            )
        ]
    turns, history = [], []
    try:
        for prompt in prompts:
            start = len(events)
            result = agent.run(prompt, history=history)
            followup = None
            source_id = pending_source(events[start:]) if role == "shared" else None
            if source_id is not None:
                instruction = (
                    f"刚才的检索已返回 message_id={source_id}。请在 library=ops、话题「{TOPIC}」"
                    "调用 topic_source 展开这条原话。核实后，只回答当前收货柜台编号。"
                )
                followup = {
                    "first_answer": result.text,
                    "first_stop": result.stopped,
                    "first_event_count": len(events) - start,
                    "prompt": instruction,
                }
                first_exchange = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": result.text},
                ]
                result = agent.run(instruction, history=[*history, *first_exchange])
            turns.append(
                {
                    "prompt": prompt,
                    "history_messages": len(history),
                    "events": events[start:],
                    "answer": result.text,
                    "stop": result.stopped,
                    **({"source_followup": followup} if followup else {}),
                }
            )
            history.extend(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": result.text}]
            )
    finally:
        agent.secret_scope.close()
    (root / f"{role}.json").write_text(json.dumps(turns, ensure_ascii=False, indent=2), encoding="utf-8")


def verify(traces, old, new):
    writer = traces["writer"]
    positive = traces["shared"][0]
    negative = traces["isolated"][0]

    def used(turn, name):
        return [e for e in turn["events"] if e["tool"] == name and e["ok"]]

    writes = [used(turn, "topic_note") for turn in writer]
    isolated = used(negative, "topic_search")
    # A valid source read must follow a search that returned that exact message.
    # A correct-looking final answer alone cannot prove that the reader switched libraries.
    found = set()
    opened = False
    for event in positive["events"]:
        args, result = event["args"], event["result"]
        if not event["ok"] or args.get("library") != "ops" or args.get("topic") != TOPIC:
            continue
        if result.get("library") != "ops" or result.get("topic") != TOPIC:
            continue
        if event["tool"] == "topic_search":
            found.update(
                hit["message_id"]
                for hit in result["matches"]
                if hit["revision"] == 2 and new in hit["quote"]
            )
        elif (
            event["tool"] == "topic_source"
            and args.get("message_id") in found
            and result["message_id"] == args["message_id"]
            and result["revision"] == 2
            and new in result["content"]
        ):
            opened = True
    return {
        "agent_wrote_both_revisions": all(
            any(
                code in e["args"].get("text", "")
                and e["result"]["library"] == "ops"
                and e["result"]["topic"] == TOPIC
                and e["result"]["revision"] == revision
                for e in events
            )
            for revision, (code, events) in enumerate(zip((old, new), writes, strict=True), 1)
        ),
        "shared_reader_started_empty": positive["history_messages"] == 0,
        "shared_search_selected_library": bool(found),
        "shared_reader_opened_corrected_source": opened,
        "shared_answer_used_only_latest_code": new in positive["answer"] and old not in positive["answer"],
        "isolated_reader_got_no_records": negative["history_messages"] == 0
        and bool(isolated)
        and all(
            e["result"]["library"] == "lab" and e["result"]["topic"] == TOPIC and not e["result"]["matches"]
            for e in isolated
        )
        and all(code not in json.dumps(negative, ensure_ascii=False) for code in (old, new))
        and negative["answer"].strip() == "NO_RECORD",
    }


def runner_prefill(path, offset):
    """Read only new requests from a dedicated llama.cpp-backed Ollama server's stderr."""
    with path.open("rb") as handle:
        handle.seek(offset)
        log = handle.read().decode("utf-8", errors="replace")
    prompts = re.findall(r"task (\d+) \| new prompt, .*?task\.n_tokens = (\d+)", log)
    timings = re.findall(r"task (\d+) \| prompt eval time =[^\n]*? /\s*(\d+) tokens", log)
    if not prompts or [p[0] for p in prompts] != [t[0] for t in timings]:
        raise ValueError(
            "Missing or out-of-order runner timings. Use a dedicated, sequential Ollama server."
        )
    calls = [{"input": int(n), "evaluated": int(e)} for (_, n), (_, e) in zip(prompts, timings)]
    if any(not 0 < call["evaluated"] <= call["input"] for call in calls):
        raise ValueError("Invalid prompt token counts in runner log")
    total = sum(c["input"] for c in calls)
    evaluated = sum(c["evaluated"] for c in calls)
    return {
        "input": total,
        "evaluated": evaluated,
        "reused": total - evaluated,
        "reuse_fraction": (total - evaluated) / total,
        "calls": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, help="Save tool results and model answers as JSON")
    parser.add_argument(
        "--runner-log",
        type=Path,
        help="Optional stderr of a dedicated Ollama server to measure local KV reuse",
    )
    parser.add_argument("--worker", choices=("writer", "shared", "isolated"), help=argparse.SUPPRESS)
    parser.add_argument("--workdir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--note", action="append", default=[], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.workdir, args.model, args.ollama_url, args.note)
        return
    old, new = secrets.SystemRandom().sample(range(100000, 1000000), 2)
    old, new = str(old), str(new)
    notes = [f"第一版：收货柜台编号为 {old}。", f"更正：收货柜台的最新编号为 {new}。上一版作废。"]
    traces = {}
    offset = args.runner_log.stat().st_size if args.runner_log else 0
    with tempfile.TemporaryDirectory(prefix="hr-shared-agent-") as tmp:
        root = Path(tmp)
        for role in ("writer", "shared", "isolated"):
            argv = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model",
                args.model,
                "--ollama-url",
                args.ollama_url,
                "--worker",
                role,
                "--workdir",
                str(root),
            ]
            if role == "writer":
                for note in notes:
                    argv.extend(["--note", note])
            subprocess.run(argv, check=True)
            traces[role] = json.loads((root / f"{role}.json").read_text(encoding="utf-8"))
    checks = verify(traces, old, new)
    data = {
        "model": args.model,
        "workspace": WORKSPACE,
        "checks": checks,
        "passed": all(checks.values()),
        "traces": traces,
    }
    if args.runner_log:
        data["local_runner_prefill"] = runner_prefill(args.runner_log, offset)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if not data["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
