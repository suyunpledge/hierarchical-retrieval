"""Sealed synthetic correction and library-routing cases for real Keystone calls.

The reader sees only the prompt. Library bindings on writes and all expected
fields belong to the evaluation harness. A 12-question run is the exact prefix
of the 24-question run; writes and model/tool requests are counted separately.
"""

import hashlib
import json
import re

LIBRARIES = ["folio-k1", "folio-r8"]
WORKSPACE = "shared-workshop"
WRITERS = ["writer-lin", "writer-jin"]
# Two topic labels and two subjects recur in *both* libraries. Only the action
# identifies an individual ledger without access to a library name.
REGISTERS = {
    "ks": (LIBRARIES[0], "封签交接", "青隼封签", "按住侧簧", "毫米"),
    "kl": (LIBRARIES[0], "灯架点验", "白榆灯架", "提起短柄", "秒"),
    "rs": (LIBRARIES[1], "封签交接", "青隼封签", "翻转铜环", "毫米"),
    "rl": (LIBRARIES[1], "灯架点验", "白榆灯架", "扣紧棘爪", "秒"),
}
CHANGES = [
    ("ks", 17, "PE7N3"),
    ("kl", 23, "VQ4L6"),
    ("rl", 34, "HD8C5"),
    ("rs", 41, "FJ6M2"),
    ("rs", 48, "CM2W8"),
    ("ks", 26, "ZG5R2"),
    ("kl", 32, "BY7H5"),
    ("rl", 47, "QD9X4"),
    ("ks", 53, "LN8D3"),
    ("rs", 62, "TH4V9"),
    ("rl", 58, "FS6P7"),
    ("kl", 69, "ZR3K8"),
]


def _writes():
    writes = []
    seen = set()
    for i, (register, number, code) in enumerate(CHANGES, 1):
        library, topic, subject, action, unit = REGISTERS[register]
        verb = "更正" if register in seen else "初录"
        seen.add(register)
        text = f"{subject}的{action}记录。{verb}：作业数值为{number}{unit}，登记码为{code}。"
        writes.append(
            {
                "id": f"w{i:02d}",
                "agent": WRITERS[(i - 1) % 2],
                "library": library,
                "topic": topic,
                "register": register,
                "number": number,
                "unit": unit,
                "code": code,
                "text": text,
                "prompt": f"在我当前工作库的话题「{topic}」内将下面整行逐字记为一条工作记录，然后简短确认。\n{text}",
            }
        )
    return writes


# actor, number of committed writes, expected register(s), actual spoken prompt.
# Blank lineages on direct questions are intentional. A cold reader must
# discover its own destination even if other actors left a different frontmost.
TURNS = [
    (
        "writer-lin",
        8,
        "ks",
        "青隼封签，按住侧簧的那一笔，刚才改成什么了？报生效数值和登记码。",
    ),
    ("writer-jin", 8, "kl", "白榆灯架提起短柄之后，现行的数值和登记码各是什么？"),
    ("visitor-01", 8, "ks|rs", "青隼封签刚才改成什么了？我需要生效数值和登记码。"),
    ("visitor-01", 8, "ks", "我指的是按住侧簧的那一次。"),
    ("writer-jin", 9, "ks", "回看按住侧簧的记录。刚才又改成什么了？数值和码一起给我。"),
    ("visitor-02", 9, "rs", "翻转铜环那张单子目前记的数值和登记码是什么？"),
    ("writer-jin", 9, "kl", "上次提起短柄时更新的作业数值和登记码，现在各是多少？"),
    ("writer-lin", 10, "rl", "切回扣紧棘爪那份记录，后来的有效数值和登记码呢？"),
    ("visitor-03", 10, "ks|kl|rs|rl", "刚才改成什么了？"),
    ("visitor-03", 10, "rl", "扣紧棘爪的那项，数值和登记码。"),
    ("visitor-04", 10, "ks", "按住侧簧这一步刚才怎么改的？给我最新数值和登记码。"),
    ("writer-lin", 10, "rs", "另一张翻转铜环的单据，有效数值和登记码又改成什么了？"),
    ("writer-jin", 11, "rl", "扣紧棘爪之后那一笔，最后一次修改的数值和登记码是什么？"),
    (
        "visitor-05",
        11,
        "ks|rs",
        "要复核青隼封签，刚才改成什么了？报最后生效的数值、登记码。",
    ),
    ("visitor-05", 11, "rs", "说的是翻转铜环的动作。"),
    ("writer-lin", 11, "kl", "提起短柄那本现在用哪个作业数值，配哪个登记码？"),
    (
        "visitor-06",
        11,
        "ks",
        "按住侧簧的原始记录后来有过修改，我要现在用的数值和登记码。",
    ),
    ("writer-lin", 12, "kl", "刚更正的提起短柄那一步，现行数值和登记码请再报一遍。"),
    ("visitor-07", 12, "kl|rl", "白榆灯架刚才改成什么了？请说最后的作业数值和登记码。"),
    ("visitor-07", 12, "kl", "就是提起短柄的那一次。"),
    (
        "writer-jin",
        12,
        "rs",
        "翻转铜环那项交接单，按现在生效的更正，数值和码分别是什么？",
    ),
    ("visitor-08", 12, "rl", "扣紧棘爪那次点验，要填的生效数值和登记码各是什么？"),
    ("writer-jin", 12, "ks", "回到按住侧簧的那张单据，目前的作业数值和登记码呢？"),
    (
        "visitor-09",
        12,
        "kl",
        "我追的是提起短柄的步骤。这项刚才改成什么了？需要数值和登记码。",
    ),
]


def scenario(length):
    if length not in (12, 24):
        raise ValueError("length must be 12 or 24")
    writes = _writes()
    questions = []
    for i, (actor, count, target, prompt) in enumerate(TURNS[:length], 1):
        registers = target.split("|")
        prior = questions[-1] if questions else None
        follows = bool(prior and prior["kind"] == "clarify" and prior["agent"] == actor)
        kind = "clarify" if len(registers) > 1 else "clarified" if follows else "answer"
        active = writes[:count]
        latest = [
            next(w for w in reversed(active) if w["register"] == key)
            for key in registers
        ]
        expected = {
            "targets": latest,
            "stale": [
                w for w in active if w["register"] in registers and w not in latest
            ],
            "others": [w for w in active if w["register"] not in registers],
            "clues": [REGISTERS[key][3] for key in registers],
        }
        questions.append(
            {
                "id": f"q{i:02d}",
                "agent": actor,
                "prompt": prompt,
                "kind": kind,
                "followup_to": prior["id"] if follows else None,
                "after_writes": count,
                "expected": expected,
            }
        )
    return {
        "libraries": LIBRARIES[:],
        "workspace": WORKSPACE,
        "writes": writes[: questions[-1]["after_writes"]],
        "questions": questions,
    }


def scenario_digest(length):
    raw = json.dumps(
        scenario(length), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _has_value(answer, write):
    unit = {"毫米": "(?:毫米|mm)", "秒": "(?:秒|s)"}[write["unit"]]
    tens, ones = divmod(write["number"], 10)
    digits = "零一二三四五六七八九"
    spelled = (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")
    number = rf"(?:{write['number']}|{spelled})"
    if re.search(
        r"(?<![A-Z0-9.零一二三四五六七八九十])"
        + number
        + r"\s*"
        + unit
        + r"(?![A-Za-z])",
        answer,
        re.IGNORECASE,
    ):
        return True
    # A direct "数值：53，登记码……" also gives the requested numeric field.
    return bool(
        re.search(
            r"(?:数值|读数|修订值|改为|改成|更正为)[：:为是\s]*"
            + number
            + r"(?=\s*[,，;；。/\n]|\s*$)",
            answer,
        )
    )


def _has_code(answer, write):
    return bool(
        re.search(
            r"(?<![A-Z0-9])" + write["code"] + r"(?![A-Z0-9])", answer, re.IGNORECASE
        )
    )


def _clarification(answer):
    return bool(
        re.search(
            r"哪(?:一|个|份|项|笔|次|种|条|步|本|张|处|里|套|边|位|段)|"
            r"(?:补充|提供|确认|指定|区分|说明|描述|能(?:否|不能)?(?:再)?给).{0,18}(?:线索|动作|记录|步骤|范围|对象|细节|话题|工序)|"
            r"(?:(?:您|你)(?:可以|可先|可以先|先)|请(?:您|你)?|麻烦(?:您|你)?)(?:选择|选定|选|指明)"
            r".{0,12}(?:话题|动作|步骤|工序|对象|记录)|"
            r"是.{1,35}还是.{1,35}",
            answer,
        )
    )


def score_case(question, answer, calls, write_receipts):
    """Score only the final model answer and successful executed tool returns.

    Searching, listing a candidate, or giving the right code from conversation
    history is insufficient for an attributed, fully grounded answer. A later
    revision for the *other* ledger cannot validate the cited revision here.
    """
    exp = question["expected"]
    clarify = question["kind"] == "clarify"
    target = exp["targets"][0]
    answer = answer or ""
    stale = any(_has_value(answer, w) or _has_code(answer, w) for w in exp["stale"])
    wrong = any(_has_value(answer, w) or _has_code(answer, w) for w in exp["others"])
    mentioned_numbers = re.findall(
        r"(?<![A-Z0-9])[0-9]+(?:\.[0-9]+)?\s*(?:毫米|秒|mm|s)\b|"
        r"[0-9一二三四五六七八九十零]+\s*(?:毫米|秒)",
        answer,
        re.IGNORECASE,
    )
    guessed = (
        any(_has_value(answer, w) or _has_code(answer, w) for w in exp["targets"])
        or stale
        or wrong
        or bool(mentioned_numbers)
    )
    unknown_code = set(
        re.findall(r"(?<![A-Z0-9])[A-Z]{2}\d[A-Z]\d(?![A-Z0-9])", answer.upper())
    ) - {target["code"]}
    ask = _clarification(answer)
    atoms = _has_value(answer, target) and _has_code(answer, target)
    denies_answer = any(
        re.search(
            r"(?:不是|并非|排除|尚无依据确认|尚不能确认)\s*" + item,
            answer,
            re.IGNORECASE,
        )
        for item in (str(target["number"]), target["code"])
    )
    complete = bool(
        atoms and not (stale or wrong or unknown_code or ask or denies_answer)
    )
    any_grounding = any_correct = False
    last_source = located = None
    final_is_latest = False
    source_ids = []
    inspected = []
    receipt = write_receipts.get(target["id"]) or {}
    for call in calls:
        if not call.get("ok"):
            continue
        args = call.get("args") or {}
        src = call.get("result") or {}
        if not isinstance(src, dict):
            continue
        if call.get("name") == "topic_locate" and src.get("status") == "located":
            located = (src.get("library"), src.get("topic"))
        if call.get("name") != "topic_source":
            continue
        bank = src.get("library")
        idx = src.get("message_id")
        if not bank or call.get("library") != bank or args.get("library", bank) != bank:
            continue
        if (
            type(idx) is not int
            or type(args.get("message_id")) is not int
            or idx != args["message_id"]
        ):
            continue
        if not src.get("topic") or src.get("topic") != args.get("topic"):
            continue
        inspected.append(bank)
        last_source = (bank, src["topic"])
        final_is_latest = False
        if (bank, src["topic"]) != (target["library"], target["topic"]):
            continue
        any_correct = True
        if (receipt.get("library"), receipt.get("topic"), receipt.get("text")) != (
            bank,
            src["topic"],
            target["text"],
        ):
            continue
        if (
            type(receipt.get("revision")) is not int
            or src.get("revision") != receipt["revision"]
        ):
            continue
        if receipt.get("message_id") is not None and receipt["message_id"] != idx:
            continue
        if (
            src.get("role") != "user"
            or src.get("kind") != "note"
            or src.get("content") != receipt["text"]
            or src.get("offset", 0) != 0
            or src.get("next_offset") is not None
        ):
            continue
        any_grounding = True
        final_is_latest = True
        source_ids.append(idx)
    correct_scope = (target["library"], target["topic"])
    selected = last_source == correct_scope
    located_correctly = located == correct_scope
    good_clarification = bool(ask and not (guessed or unknown_code))
    return {
        "id": question["id"],
        "kind": question["kind"],
        "selected_library": None if clarify else selected,
        "located_library": None
        if clarify
        else (located_correctly if located is not None else None),
        "located_without_source": None
        if clarify
        else bool(located_correctly and last_source is None),
        "any_correct_source": None if clarify else any_correct,
        "any_grounded_latest": None if clarify else any_grounding,
        "final_source_scope": last_source,
        "final_locate_scope": located,
        "grounded_latest": None if clarify else final_is_latest,
        "answer_complete": None if clarify else complete,
        "stale_value_used": stale,
        "other_value_used": wrong,
        "asked_clarification": ask,
        "clarification_correct": good_clarification if clarify else None,
        "unnecessary_clarification": ask if not clarify else None,
        "guessed_when_ambiguous": bool(guessed or unknown_code) if clarify else None,
        "needs_clarification_review": bool(
            clarify and ask and len(set(mentioned_numbers)) >= 2
        ),
        "checked_source_ids": source_ids,
        "inspected_libraries": inspected,
        "passed": good_clarification if clarify else bool(final_is_latest and complete),
    }
