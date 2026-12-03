"""Run paired, offline Keystone agents against a dedicated llama.cpp server.

Use -c 8192 --parallel 1 --cache-ram 0 --slot-save-path DIR --reasoning off.
For the controlled role-affinity comparison use --parallel 2 on the server
and --role-slots --runner-log STDERR_FILE on this driver. Each run erases all
participating slots and checks the provider's input and cached tokens on every call.
"""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from urllib import request

SYSTEM = (
    "你是共享工作区的记忆助手。每次要求保存时，本轮必须实际调用写入工具，"
    "把原话完整写入当前库的指定话题，查到成功回执后再确认。"
    "可选工具参数没有依据时省略。回答问题前使用记忆工具查证，按最新更正作答。"
    "检查相关的授权库，默认库找不到时继续查其他库。"
    "请核对对应的来源原话；若线索不能唯一确定记录，先询问区别线索。"
    "用中文简短回答。"
)


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_mismatch(calls, write):
    """Explain a rejected write using only the user's submitted line and the real tool call."""
    for event in reversed(calls):
        if not (
            event["name"] == "topic_note"
            and event["ok"]
            and event["library"] == write["library"]
            and event["result"]["topic"] == write["topic"]
        ):
            continue
        actual, expected = event["args"]["text"], write["text"]
        for i, (got, wanted) in enumerate(zip(actual, expected), 1):
            if got != wanted:
                return (
                    f"上次实存的第{i}个字符是「{got}」(U+{ord(got):04X})，"
                    f"原话是「{wanted}」(U+{ord(wanted):04X})。请逐字纠正，包括中文标点。\n"
                )
        if len(actual) != len(expected):
            return f"上次实存{len(actual)}个字符，原话有{len(expected)}个字符，请逐字完整保存。\n"
    return ""


def revision(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


class Recorder:
    def __init__(self, slot=None, runner_log=None, slot_context=None):
        self.requests = []
        self.events = []
        self.slot = slot
        self.runner_log = runner_log
        self.slot_context = slot_context

    @contextmanager
    def open_response(self, outgoing, timeout):
        if self.slot is not None:
            body = json.loads(outgoing.data)
            body["id_slot"] = self.slot
            outgoing.data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            offset = self.runner_log.stat().st_size
        with request.urlopen(outgoing, timeout=timeout) as response:
            data = response.read()
        raw = json.loads(data)
        usage = raw["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        timings = raw["timings"]
        if not 0 <= cached <= usage["prompt_tokens"] or cached != timings["cache_n"]:
            raise ValueError("Inconsistent server KV metrics")
        receipt = {
            "input_tokens": usage["prompt_tokens"],
            "cached_tokens": cached,
            "output_tokens": usage["completion_tokens"],
            "prefill_tokens": timings["prompt_n"],
            "finish": raw["choices"][0]["finish_reason"],
        }
        if self.slot is not None:
            release = runner_release(self.runner_log, offset)
            if release["id_slot"] != self.slot or release["truncated"]:
                raise ValueError(f"Unexpected slot or context truncation: {release}")
            if (
                receipt["input_tokens"] != cached + timings["prompt_n"]
                or usage["total_tokens"] > self.slot_context
            ):
                raise ValueError("Token counts inconsistent with per-slot context")
            receipt.update(release)
        self.requests.append(receipt)
        yield io.BytesIO(data)


def runner_release(path, offset):
    # Chat completions report exact token counts. The local runner's release
    # record additionally attests the selected slot and context truncation.
    end = time.monotonic() + 2
    while True:
        with path.open("rb") as log:
            log.seek(offset)
            lines = log.read().decode("utf-8", errors="replace")
        hits = re.findall(
            r"release:\s+id\s+(\d+)\s*\|\s*task\s+(\d+).*?truncated\s*=\s*(\d+)", lines
        )
        if len(hits) == 1:
            slot, task, truncated = map(int, hits[0])
            return {"id_slot": slot, "runner_task": task, "truncated": bool(truncated)}
        if len(hits) > 1 or time.monotonic() >= end:
            raise RuntimeError(
                "Expected exactly one completion in the dedicated runner log"
            )
        time.sleep(0.02)


class Session:
    def __init__(
        self,
        root,
        name,
        workspace,
        libraries,
        default,
        can_write,
        url,
        model,
        slot=None,
        runner_log=None,
        slot_context=None,
    ):
        from keystone.loop import Agent, LoopLimits
        from keystone.model import HttpTransport, ModelRouter, Provider
        from keystone.policy import Mode, Policy, Sandbox
        from keystone.tools import ToolRegistry

        from hierarchical_retrieval.keystone_topics import register_memory_tools

        self.recorder = Recorder(slot, runner_log, slot_context)
        recorder = self.recorder

        class Registry(ToolRegistry):
            def register(self, spec, **kwargs):
                if not spec.read_only and not (can_write and spec.name == "topic_note"):
                    return

                def execute(args, ctx):
                    result = spec.handler(args, ctx)
                    value = json.loads(result.content) if result.ok else result.error
                    selected = value.get("library") if isinstance(value, dict) else None
                    if not selected and spec.name != "topic_locate":
                        selected = args.get("library", default)
                    recorder.events.append(
                        {
                            "name": spec.name,
                            "args": args.copy(),
                            "ok": result.ok,
                            "result": value,
                            "library": selected,
                        }
                    )
                    return result

                return super().register(replace(spec, handler=execute), **kwargs)

        class MemoryAgent(Agent):
            def system_prompt(self):
                return SYSTEM

            def run_envelope(self):
                # The benchmark uses only HR tools; machine-local paths have no informative value.
                return "共享记忆工作区。"

        home, work = root / name / "home", root / name / "work"
        home.mkdir(parents=True, exist_ok=True)
        work.mkdir(exist_ok=True)
        os.environ["KEYSTONE_HOME"] = str(home)
        registry = Registry()
        register_memory_tools(
            registry,
            root / "memory",
            workspace,
            library=default,
            libraries=libraries,
            agent_id=name,
        )
        provider = Provider(
            "local", url, service="llamacpp", default_model=model, temperature=0
        )
        transport = HttpTransport(response_opener=recorder.open_response)
        self.agent = MemoryAgent(
            home=home,
            workspace=work,
            registry=registry,
            project_rules=False,
            planning="none",
            policy=Policy(
                workspace=work,
                mode=Mode.ACCEPT_EDITS,
                sandbox=Sandbox.WORKSPACE_WRITE,
                non_interactive=True,
            ),
            router=ModelRouter(
                [provider], chain=[(provider.name, model)], transport=transport
            ),
            limits=LoopLimits(max_steps=8, context_chars=16000),
        )
        self.tools = [spec.name for spec in registry.visible()]

    def run(self, prompt, history):
        rec = self.recorder
        start, event_start = len(rec.requests), len(rec.events)
        before = time.monotonic()
        report = self.agent.run(prompt, history=history)
        return {
            "prompt": prompt,
            "history_messages": len(history),
            "tools": self.tools,
            "answer": report.text,
            "stop": report.stopped,
            "calls": rec.events[event_start:],
            "requests": rec.requests[start:],
            "seconds": round(time.monotonic() - before, 3),
        }


def erase_slot(url, slot=0):
    reset = request.Request(
        url.rstrip("/") + f"/slots/{slot}?action=erase",
        data=b"{}",
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(reset) as response:
        return json.load(response)


def server_info(url, role_slots=False):
    with request.urlopen(url.rstrip("/") + "/props") as response:
        props = json.load(response)
    required = 2 if role_slots else 1
    if props["total_slots"] != required:
        raise ValueError(f"This run requires a dedicated {required}-slot server")
    defaults = props["default_generation_settings"]
    info = {
        "engine": "llama.cpp",
        "url": url,
        "build": props["build_info"],
        "slot": 0,
        "slots": props["total_slots"],
        "model_alias": props["model_alias"],
        "weights_file": Path(props["model_path"]).name,
        "context_tokens": defaults["n_ctx"],
        "seed": defaults["params"]["seed"],
        "temperature": 0,
        "cache_measurement": "usage.prompt_tokens_details.cached_tokens",
        "cross_check": "timings.cache_n",
    }
    if role_slots:
        with request.urlopen(url.rstrip("/") + "/slots") as response:
            capacities = {s["id"]: s["n_ctx"] for s in json.load(response)}
        if capacities != {0: 4096, 1: 4096}:
            raise ValueError(
                f"Expected two independent 4096-token slots, received {capacities}"
            )
        info.update(
            slot_assignment={"can_write": 0, "read_only": 1},
            slot_context=4096,
            total_context=sum(capacities.values()),
        )
        del info["slot"]
    return info


def run(args):
    sys.path.insert(0, str(args.hr_root.resolve()))
    import keystone
    from keystone_routing_cases import scenario, scenario_digest

    import hierarchical_retrieval

    if args.verify_reads:
        from hierarchical_retrieval.keystone_grounding import (
            finish_memory_read,
            read_followup,
        )
    if args.recover_user_clues:
        if not args.verify_reads:
            raise ValueError("--recover-user-clues requires --verify-reads")
        from hierarchical_retrieval.keystone_grounding import needs_user_clue
    if (
        Path(hierarchical_retrieval.__file__).resolve().parents[1]
        != args.hr_root.resolve()
    ):
        raise ValueError("Wrong HR tree loaded")
    fixture = scenario(args.length)
    package = Path(hierarchical_retrieval.__file__).parent
    source_hash = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source_hash.update(
            path.relative_to(package).as_posix().encode() + b"\x00" + path.read_bytes()
        )
    server = server_info(args.url, args.role_slots)
    if args.role_slots and args.runner_log is None:
        raise ValueError(
            "--role-slots needs --runner-log to confirm actual slot and truncation"
        )
    reset = [erase_slot(args.url, slot) for slot in range(server["slots"])]
    data = {
        "arm": args.arm,
        "length": args.length,
        "model": args.model,
        "hr_commit": revision(args.hr_root),
        "keystone_commit": revision(Path(keystone.__file__).parent),
        "source_sha256": source_hash.hexdigest(),
        "scenario_sha256": scenario_digest(args.length),
        "server": server,
        "verify_reads": args.verify_reads,
        "recover_user_clues": args.recover_user_clues,
        "slot_reset": reset if args.role_slots else reset[0],
        "workspace": fixture["workspace"],
        "libraries": fixture["libraries"],
        "system": SYSTEM,
        "writes": [],
        "write_receipts": {},
        "questions": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sessions, histories, pending_questions = {}, {}, {}
    writers = {write["agent"] for write in fixture["writes"]}
    with tempfile.TemporaryDirectory(prefix="keystone-routing-") as temp:
        root = Path(temp)

        def session(name, library=None):
            library = library or fixture["libraries"][0]
            key = (name, library)
            if key not in sessions:
                sessions[key] = Session(
                    root,
                    name,
                    fixture["workspace"],
                    fixture["libraries"],
                    library,
                    name in writers,
                    args.url,
                    args.model,
                    (0 if name in writers else 1) if args.role_slots else None,
                    args.runner_log,
                    server.get("slot_context"),
                )
            return sessions[key]

        def turn(name, prompt, library=None):
            history = histories.setdefault(name, [])
            row = session(name, library).run(prompt, history)
            history.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": row["answer"]},
                ]
            )
            return row

        try:
            questions = fixture["questions"][: args.sample]
            for question in questions:
                until = question["after_writes"]
                for write in fixture["writes"][len(data["writes"]) : until]:
                    row = turn(write["agent"], write["prompt"], write["library"])
                    row.update(
                        id=write["id"], agent=write["agent"], library=write["library"]
                    )
                    data["writes"].append(row)
                    for attempt in range(3):
                        for event in reversed(row["calls"]):
                            if not (
                                event["name"] == "topic_note"
                                and event["ok"]
                                and event["result"]["library"] == write["library"]
                                and event["result"]["topic"] == write["topic"]
                                and event["args"]["text"] == write["text"]
                            ):
                                continue
                            result = event["result"]
                            data["write_receipts"][write["id"]] = {
                                "library": result["library"],
                                "topic": result["topic"],
                                "revision": result["revision"],
                                "text": event["args"]["text"],
                                **(
                                    {"message_id": result["message_id"]}
                                    if "message_id" in result
                                    else {}
                                ),
                            }
                            break
                        if write["id"] in data["write_receipts"] or attempt == 2:
                            break
                        repair = (
                            "本轮还没有收到当前库中这条完整原话的写入回执。"
                            "请现在实际调用 topic_note。使用默认库，省略可选参数。\n"
                            + write_mismatch(row["calls"], write)
                            + write["prompt"]
                        )
                        followup = turn(write["agent"], repair, write["library"])
                        row.setdefault("repair_attempts", []).append(
                            {
                                "previous_answer": row["answer"],
                                "prompt": repair,
                                "history_messages": followup["history_messages"],
                                "previous_call_count": len(row["calls"]),
                                "previous_request_count": len(row["requests"]),
                            }
                        )
                        for key in ("calls", "requests"):
                            row[key].extend(followup[key])
                        row["answer"], row["stop"] = (
                            followup["answer"],
                            followup["stop"],
                        )
                        row["seconds"] = round(row["seconds"] + followup["seconds"], 3)
                    row["verbatim_committed"] = write["id"] in data["write_receipts"]
                    row["different_text_writes"] = sum(
                        event["name"] == "topic_note"
                        and event["ok"]
                        and event["args"]["text"] != write["text"]
                        for event in row["calls"]
                    )
                    dump(args.output, data)

                row = turn(question["agent"], question["prompt"])
                row.update(id=question["id"], agent=question["agent"])
                if args.verify_reads:
                    row.update(
                        first_answer=row["answer"],
                        first_call_count=len(row["calls"]),
                        first_request_count=len(row["requests"]),
                        first_stop=row["stop"],
                    )
                    actor = question["agent"]
                    guidance = {}
                    if args.recover_user_clues:
                        guidance = {
                            "user_query": question["prompt"],
                            "pending_question": pending_questions.get(actor),
                        }
                        row["pending_question"] = guidance["pending_question"]
                    instruction = read_followup(row["calls"], **guidance)
                    history = histories[question["agent"]]
                    if instruction is not None:
                        prompt = f"当前用户问题：{question['prompt']}\n{instruction}"
                        followup = session(question["agent"]).run(prompt, history)
                        row["read_followup"] = {
                            "prompt": prompt,
                            "history_messages": followup["history_messages"],
                        }
                        for key in ("calls", "requests"):
                            row[key].extend(followup[key])
                        row["answer"], row["stop"] = (
                            followup["answer"],
                            followup["stop"],
                        )
                        row["seconds"] = round(row["seconds"] + followup["seconds"], 3)
                    row["raw_final_answer"] = row["answer"]
                    row["answer"] = finish_memory_read(
                        row["raw_final_answer"], row["calls"]
                    )
                    row["changed_by_guard"] = row["answer"] != row["raw_final_answer"]
                    history[-1] = {"role": "assistant", "content": row["answer"]}
                    if args.recover_user_clues:
                        if needs_user_clue(row["calls"]):
                            pending_questions[actor] = question["prompt"]
                        else:
                            pending_questions.pop(actor, None)
                data["questions"].append(row)
                dump(args.output, data)
                print(
                    f"{args.arm}/{args.length}: {len(data['questions'])}/{len(questions)} "
                    f"({len(row['requests'])} model requests)",
                    flush=True,
                )
        finally:
            for instance in sessions.values():
                instance.agent.secret_scope.close()

    rows = data["writes"] + data["questions"]
    if not rows or any(not turn["requests"] for turn in rows):
        raise RuntimeError("Missing actual model completions")
    first = {}
    for turn_row in rows:
        for call in turn_row["requests"]:
            first.setdefault(call.get("id_slot", 0), call["cached_tokens"])
    if any(first.values()) or (args.role_slots and not args.sample and len(first) != 2):
        raise RuntimeError(f"Unexpected first cache count per slot: {first}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr-root", type=Path, required=True)
    parser.add_argument("--arm", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--length", choices=(12, 24), type=int, required=True)
    parser.add_argument(
        "--sample", type=int, help="Development smoke only, stop after N questions"
    )
    parser.add_argument(
        "--role-slots",
        action="store_true",
        help="Pin writable Agent requests to slot 0 and read-only visitors to slot 1",
    )
    parser.add_argument(
        "--runner-log",
        type=Path,
        help="Dedicated llama-server stderr used to verify the actual selected slot",
    )
    parser.add_argument(
        "--verify-reads",
        action="store_true",
        help="Use one receipt-driven Keystone follow-up and final answer verification",
    )
    parser.add_argument(
        "--recover-user-clues",
        action="store_true",
        help="Keep each reader's last unresolved real prompt for clue-only follow-ups",
    )
    parser.add_argument("--url", default="http://127.0.0.1:4373")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
