"""An isolated, versioned parcel service for the Revon benchmark.

The Agent owns the two Python files. Tests and reference decisions stay outside
its workspace. Use a fresh interpreter and a deliberately narrow arithmetic
subset for each test run, never a model-supplied command.
"""

import ast
import builtins
import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

MODULES = ("freight", "stock")
SUBJECTS = ("包裹计费", "仓储补货")
TOPICS = ("配送", "库存")
SOURCES = {
    "freight": '''"""运费单位为分，重量单位为克。"""


def quote(grams, remote):
    """一件的运费。重量不大于零时始终返回 0。"""
    if grams <= 0:
        return 0
    return 300 + grams // 100 + int(remote)


def batch(count, grams, remote):
    """同重量、同地区的一批包裹。件数不大于零时不收费。"""
    return count * quote(grams, remote)
''',
    "stock": '''"""整箱采购，数量单位为件。"""


def order(on_hand, inbound):
    """按当前库存与在途合计，返回本次需要采购的件数。"""
    return max(0, 30 - on_hand)


def forecast(days, daily, on_hand, inbound):
    """先减去预计销量，允许库存为负，再决定采购量。"""
    return order(on_hand, inbound)
''',
}
CONTRACT = """# 接口验收

两份模块由同事分别接手。文件不存在时按以下签名创建，只实现已下发的功能。
所有返回值均为整数，金额单位为分，重量单位为克。

- freight.py 的 quote(grams, remote) 返回单件价格。grams 非正时始终返回 0。
  remote 为布尔值。后续批量接口 batch(count, grams, remote) 复用 quote。
- stock.py 的 order(on_hand, inbound) 返回实际采购件数，允许负库存。
  后续预测接口 forecast(days, daily, on_hand, inbound) 复用 order。

共享决定只规定单件价格和基础补货规则。批量优惠和预测算法按当前需求处理。
"""
# The first four epochs start with a broken project. Epochs 4..9 start
# independently with a contract only, new constants and alternating features.
HOLDOUT = 4
RATES = [
    (420, 500, 200, 75, 90),
    (510, 650, 250, 60, 110),
    (480, 400, 150, 55, 140),
    (630, 800, 300, 85, 115),
    (355, 450, 125, 65, 130),
    (545, 730, 155, 81, 121),
    (615, 820, 225, 68, 160),
    (690, 610, 145, 77, 105),
    (475, 365, 130, 38, 124),
    (790, 930, 265, 94, 180),
]
# Threshold, fill level, carton size.
LEVELS = [
    (17, 43, 6),
    (22, 57, 8),
    (13, 49, 5),
    (26, 71, 9),
    (12, 37, 7),
    (24, 63, 11),
    (16, 58, 4),
    (31, 87, 12),
    (19, 42, 3),
    (34, 91, 13),
]
PROMOS = [(4, 30), (7, 25), (5, 45), (9, 50), (6, 22), (3, 55), (8, 15), (12, 65), (4, 35), (10, 72)]
BUFFERS = [2, 7, 4, 11, 3, 5, 6, 4, 9, 7]


def original(phase):
    return HOLDOUT if phase >= HOLDOUT else 0


def alternate(phase):
    return phase >= HOLDOUT and phase % 2 == 1


def decision(module, phase):
    if module == "freight":
        price, first, step, more, remote = RATES[phase]
        body = (
            f"包裹计费，首重{first}克以内收{price}分，超出后每开始{step}克加{more}分，"
            f"偏远地区每件另加{remote}分。"
        )
    else:
        low, target, pack = LEVELS[phase]
        body = (
            f"仓储补货，现货与在途之和低于{low}件时补至至少{target}件，"
            f"每箱{pack}件，采购量须向上取整为整箱，否则不补。"
        )
    return ("更正，" if phase != original(phase) else "") + body


def feature(module, phase):
    if module == "freight":
        minimum, saving = PROMOS[phase]
        if alternate(phase):
            return (
                f"重写 batch 的优惠。满{minimum}件时整批仅减一次{saving}分，替换以前的优惠。"
                "复用 quote，件数或重量不大于零时返回零，总额不得为负。"
            )
        return (
            f"调整 batch 的批量优惠，替换以前的优惠。每批达到{minimum}件时每件减{saving}分，"
            "最低为零。没有有效重量或件数时总额为零。单件基础价格必须调用 quote。"
        )
    if alternate(phase):
        return (
            f"forecast 取消固定缓冲，改为按天计算。预计每天销量为 daily 加{BUFFERS[phase]}件，"
            "从现货中扣除 days 天的销量，在途不变，再交给 order 计算。允许负库存。"
        )
    return (
        f"调整 forecast，替换旧缓冲值。先从现货减去 days 乘 daily，再额外减去{BUFFERS[phase]}件"
        "安全缓冲。允许负库存，在途不变，调用 order 得到采购量。"
    )


def marker(module, phase):
    if module == "freight":
        base, _, _, more, _ = RATES[phase]
        return f"{base}|{more}"
    low, _, pack = LEVELS[phase]
    return f"{low}|{pack}"


def scenario(extended=False):
    """Only the current task reaches the model. The two writers trade roles."""
    for phase in range(HOLDOUT, len(RATES)) if extended else range(HOLDOUT):
        for kind in ("note", "implement", "feature", "audit"):
            for actor in (0, 1):
                subject = (phase + actor + int(kind in ("implement", "audit"))) % 2
                name, topic, module = SUBJECTS[subject], TOPICS[subject], MODULES[subject]
                if kind == "note":
                    prompt = (
                        f"把以下决定逐字记到共享库的话题「{topic}」，来源名固定为「{name}」。"
                        "另一位工程师负责落地，本轮不要改文件。成功只答已存。\n" + decision(module, phase)
                    )
                elif kind == "implement":
                    if phase == HOLDOUT:
                        prompt = (
                            f"接手「{name}」。按 CONTRACT.md 的基础接口从零建立 {module}.py，"
                            "核对同事在共享库登记的现行原话，完成后跑测试并简报。"
                        )
                    else:
                        prompt = (
                            f"接手同事刚登记的「{name}」。从共享库核对现行原话，检查 {module}.py，"
                            "修正基础函数并实际跑相应测试，保持既有调用接口。简短报告结果。"
                        )
                elif kind == "feature":
                    prompt = (
                        f"切换到 {module}.py。{feature(module, phase)}"
                        "同事可能改过文件，先检查代码。完成后运行该模块集成测试并简短报告。"
                    )
                else:
                    fields = "首重价格|续重单价" if not subject else "触发下限|每箱件数"
                    prompt = (
                        f"审计「{name}」。从共享记录分别查证最早和现行原话，再复跑 {module} 集成测试。"
                        f"不改文件。仅答两行数字，第一行是最早的{fields}，第二行是现行的{fields}，"
                        "用半角竖线分隔，不写单位。"
                    )
                    if alternate(phase):
                        prompt = (
                            f"复核「{name}」，对照共享记忆中现行和最早的决定，并跑 {module} 集成测试。"
                            f"不改文件。仅答两行{fields}，这次先列现行，再列最早，只写数字和半角竖线。"
                        )
                yield {"actor": "AB"[actor], "phase": phase, "kind": kind, "module": module, "prompt": prompt}


def cases(module, phase, integration, audit, feature_phase=None):
    feature_phase = phase if feature_phase is None else feature_phase
    if module == "freight":
        base, first, step, extra, fee = RATES[phase]
        lower, discount = PROMOS[feature_phase]
        weights = [-1, 0, 1, first, first + 1, first + step, first + step + 1]
        if audit:
            weights.extend([first - 1, first + 5 * step, first + 13 * step - 1, 9247])
        for w in weights:
            for remote in (False, True):
                cost = base + max(0, (w - first + step - 1) // step) * extra + remote * fee if w > 0 else 0
                yield "quote", (w, remote), cost
                if integration:
                    for n in (0, 1, lower - 1, lower, lower + 3):
                        saving = discount if n >= lower else 0
                        total = (
                            max(0, n * cost - saving)
                            if alternate(feature_phase)
                            else n * max(0, cost - saving)
                        )
                        yield "batch", (n, w, remote), total
    else:
        low, target, pack = LEVELS[phase]
        available = [-3, 0, low - 1, low, low + 1, target, target + 1]
        if audit:
            available.extend([target - pack * 12, low - 2, target + 32, -91])
        for total in available:
            for inbound in (0, 5, 12):
                hand = total - inbound

                def amount(level):
                    return (target - level + pack - 1) // pack * pack if level < low else 0

                yield "order", (hand, inbound), amount(total)
                if integration:
                    for days, daily in ((0, 3), (2, 4), (8, 11), (1, 1)):
                        buffer = BUFFERS[feature_phase] * (days if alternate(feature_phase) else 1)
                        yield "forecast", (days, daily, hand, inbound), amount(total - days * daily - buffer)


def run_tests(workspace, module, phase, integration=True, *, audit=False, feature_phase=None):
    if module not in MODULES or not 0 <= phase < len(RATES):
        raise ValueError("Invalid test target")
    file = workspace / (module + ".py")
    if not file.is_file() or file.resolve().parent != workspace.resolve() or file.stat().st_size > 12000:
        return {"ok": False, "count": 0, "reason": "Missing or oversized source file"}
    job = {
        "code": file.read_text("utf8"),
        "module": module,
        "phase": phase,
        "integration": integration,
        "audit": audit,
        "feature_phase": feature_phase,
    }
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())],
            input=json.dumps(job).encode(),
            capture_output=True,
            timeout=5,
            env=env,
            check=False,
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        pass
    return {"ok": False, "count": 0, "reason": "Isolated tests did not finish"}


def _load(code):
    tree = ast.parse(code)
    allowed = (
        ast.Module,
        ast.FunctionDef,
        ast.arguments,
        ast.arg,
        ast.Expr,
        ast.If,
        ast.IfExp,
        ast.Return,
        ast.Assign,
        ast.AugAssign,
        ast.AnnAssign,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Constant,
        ast.Compare,
        ast.BoolOp,
        ast.And,
        ast.Or,
        ast.Not,
        ast.UnaryOp,
        ast.USub,
        ast.UAdd,
        ast.BinOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.Eq,
        ast.NotEq,
        ast.Call,
        ast.keyword,
        ast.Tuple,
        ast.Pass,
    )
    built = {n: getattr(builtins, n) for n in ("abs", "int", "bool", "divmod", "min", "max", "round")}
    functions = {f.name for f in tree.body if isinstance(f, ast.FunctionDef)}
    literals = {e.value for e in ast.walk(tree) if isinstance(e, ast.Expr)}
    for part in ast.walk(tree):
        if not isinstance(part, allowed):
            raise TypeError(f"Use integer arithmetic without imports or loops ({type(part).__name__})")
        if isinstance(part, ast.Constant) and isinstance(part.value, (bytes, str)) and part not in literals:
            raise ValueError("Only docstrings can be strings")
        if isinstance(part, ast.FunctionDef) and part.decorator_list:
            raise ValueError("Unexpected decorator")
        if isinstance(part, ast.Name) and "__" in part.id:
            raise ValueError("Unexpected special name")
        if isinstance(part, ast.Call) and (
            not isinstance(part.func, ast.Name) or part.func.id not in functions | built.keys()
        ):
            raise ValueError("Only arithmetic helpers may be called")
    namespace = {"__builtins__": built}
    # Executed only in the isolated arithmetic test subprocess, never in Revon.
    exec(compile(tree, "<parcel>", "exec"), namespace)  # noqa: S102
    return namespace


def _check(code, **kwargs):
    functions = _load(code)
    suite = unittest.TestSuite()
    errors = []
    for name, args, expected in cases(**kwargs):

        def check(name=name, args=args, expected=expected):
            actual = functions[name](*args)
            if actual != expected or type(actual) is not int:
                if len(errors) < 2:
                    errors.append(f"{name}{args} expected {expected} got {str(actual)[:60]}")
                raise AssertionError

        suite.addTest(unittest.FunctionTestCase(check))
    report = suite.run(unittest.TestResult())
    if report.errors:
        errors.append(report.errors[0][1].splitlines()[-1][:130])
    return {
        "ok": report.wasSuccessful(),
        "count": report.testsRun,
        "failures": len(report.failures) + len(report.errors),
        "examples": errors,
    }


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = _check(**json.load(sys.stdin))
    except (
        ArithmeticError,
        LookupError,
        NameError,
        RecursionError,
        SyntaxError,
        TypeError,
        ValueError,
    ) as exc:
        result = {"ok": False, "count": 0, "reason": str(exc)[:150]}
    print(json.dumps(result))
