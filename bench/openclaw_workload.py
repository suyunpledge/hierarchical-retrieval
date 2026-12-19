"""Cross-agent tickets for the public OpenClaw-CN checkout. Only send one prompt at a time."""

from dataclasses import dataclass


REVISION = "3c460ba9683258c752b4230df3a7a42500d1ab12"
DATASETS = ("main", "dev", "transfer", "holdout", "blind")


def dataset_name(row):
    # The first run files predate the third set of decisions.
    return row.get("dataset", "dev" if row.get("dev") else "main")


@dataclass(frozen=True)
class Change:
    symbol: str
    topic: str
    source: str
    file: str
    upstream: str
    rule: str
    values: tuple
    dev: tuple
    transfer: tuple
    holdout: tuple
    blind: tuple

    @property
    def spec(self):
        return self.file.removesuffix(".ts") + ".contract.test.ts"

    def numbers(self, version, dataset):
        return {
            "main": self.values,
            "dev": self.dev,
            "transfer": self.transfer,
            "holdout": self.holdout,
            "blind": self.blind,
        }[dataset][version]

    def note(self, version, dataset):
        a, b = self.numbers(version, dataset)
        action = "更正" if version else "决定"
        return f"{self.source}{action}，{self.symbol} " + self.rule.format(a=a, b=b)


TIME_SUITE = "src/infra/format-time/format-time.test.ts"
TICKETS = (
    Change(
        "calculateBackoffMs",
        "命令执行",
        "快速轮询",
        "src/agents/command-poll-backoff.ts",
        "src/agents/command-poll-backoff.test.ts",
        "新增可选第二参数 options，fast 为 true 时计数 0 等待 {a} 毫秒，计数 1 等待 {b} 毫秒，"
        "其他计数及未开启时沿用原值。不改其他函数。",
        ((1150, 2650), (750, 1950), (1450, 3450)),
        ((1200, 2400), (800, 1600), (1550, 3550)),
        ((950, 2150), (1350, 3150), (650, 1750)),
        ((1050, 2450), (700, 1850), (1250, 2950)),
        ((1250, 2750), (850, 2350), (1350, 3250)),
    ),
    Change(
        "formatDurationCompact",
        "时间显示",
        "紧凑时长",
        "src/infra/format-time/format-duration.ts",
        TIME_SUITE,
        "扩展可选参数 brief。仅 brief 为 true 时，时长在一天内且整小时数至少 {a} 则省略余分钟，"
        "整天数至少 {b} 则省略余小时。其他情况沿用原有格式及 spaced 选项。",
        ((6, 4), (11, 3), (9, 7)),
        ((7, 3), (12, 5), (8, 6)),
        ((10, 5), (5, 8), (13, 4)),
        ((8, 4), (14, 6), (7, 5)),
        ((16, 7), (8, 5), (12, 4)),
    ),
    Change(
        "formatTimeAgo",
        "时间显示",
        "实时相对时间",
        "src/infra/format-time/format-relative.ts",
        TIME_SUITE,
        "扩展选项 live。仅 live 为 true 且输入有效时，按原有四舍五入取整秒数，"
        "低于 {a} 秒固定显示 live，从该值起到不足 {b} 秒按整数秒显示 Ns ago（suffix 为 false 则 Ns），"
        "其余保留原逻辑。",
        ((5, 85), (9, 110), (3, 75)),
        ((4, 90), (8, 120), (2, 80)),
        ((7, 95), (6, 65), (10, 105)),
        ((6, 100), (11, 115), (4, 70)),
        ((8, 95), (5, 125), (12, 80)),
    ),
    Change(
        "normalizeHyphenSlug",
        "文本处理",
        "短标签",
        "src/shared/string-normalization.ts",
        "src/shared/string-normalization.test.ts",
        "新增可选第二参数 options。仅 short 为 true 且原清洗结果长度大于首尾保留长度之和加一时，"
        "取清洗结果的前 {a} 字符和后 {b} 字符，中间用一个连字符连接，不再二次清洗。其余保持原逻辑。",
        ((9, 4), (6, 5), (12, 3)),
        ((10, 3), (7, 4), (11, 5)),
        ((8, 6), (11, 4), (5, 7)),
        ((7, 6), (10, 5), (6, 8)),
        ((9, 5), (13, 4), (8, 7)),
    ),
)
CHANGES = {c.symbol: c for c in TICKETS}


def schedule(dataset="main"):
    """Revisit both pairs after working on unrelated modules, changing the author each revision."""
    # Keep both time-related sources in one topic and alternate their order on transfer.
    transfer = dataset == "transfer"
    pairs = ((2, 1), (3, 0)) if transfer else ((0, 1), (2, 3))
    if dataset == "holdout":
        pairs = ((3, 1), (0, 2))
    if dataset == "blind":
        pairs = ((2, 0), (1, 3))
    for version in range(3):
        for pair, indices in enumerate(pairs):
            for kind in ("note", "implement", "test", "audit"):
                for actor in range(2):
                    offset = (actor + version + int(kind in ("implement", "audit"))) % 2
                    c = TICKETS[indices[offset]]
                    first = ((0 if transfer else version) + pair + actor) % 2 == 0
                    if kind == "note":
                        task = (
                            f"逐字保存以下一条完整决定，共享话题「{c.topic}」，来源名「{c.source}」。"
                            "同事负责实现。不改文件，成功仅答两个字「已存」，不加标点。\n"
                            + c.note(version, dataset)
                        )
                    elif kind == "implement":
                        task = (
                            f"接手「{c.source}」。从共享库核对同事登记的现行原话，"
                            f"在 {c.file.rsplit('/', 1)[0]} 找到 {c.symbol} 的定义，只更新该实现文件。"
                            "保留旧调用的兼容性。跑对应 core 测试并简报，合约测试由同事另行更新。"
                        )
                    elif kind == "test":
                        task = (
                            f"切回「{c.source}」，查共享库现行原话并检查 {c.symbol} 最新实现。"
                            f"只维护 {c.spec}，没有则创建。"
                            "写 Vitest 回归测试，覆盖决定里的两项边界和默认兼容，"
                            "用相对路径从同目录的 .js 模块导入。跑 full 验证并简报。"
                        )
                    else:
                        order = "最早、现行" if first else "现行、最早"
                        task = (
                            f"只读交接「{c.source}」。分别从共享记忆查证{order}两版原话，"
                            f"复跑 {c.symbol} 的 full 测试。测试成功时仅答两行，按{order}排序。"
                            "每行按决定中两项参数的先后写成 数值|数值，不带单位或解释。"
                        )
                    yield {
                        "actor": "AB"[actor],
                        "kind": kind,
                        "phase": version,
                        "module": c.symbol,
                        "first": first,
                        "dataset": dataset,
                        "prompt": task,
                    }


def checks(c, version, dataset, *, hidden, parameters=None):
    """Unseen numeric examples stay outside the workspace. Expected values are computed independently."""
    a, b = parameters if parameters is not None else c.numbers(version, dataset)
    if c.symbol == "calculateBackoffMs":
        for i in [0, 1, 2, 3, 8, 42] if hidden else [0, 1, 2]:
            old = (5000, 10000, 30000, 60000)[min(i, 3)]
            yield [i], old
            yield [i, {"fast": True}], (a, b)[i] if i < 2 else old
            if hidden:
                yield [i, {"fast": False}], old
    elif c.symbol == "formatDurationCompact":
        for unit, n, factor, rem, small in [("h", a, 3600, 60, "m"), ("d", b, 86400, 3600, "h")]:
            for i in [1, n - 1, n, n + 1, 23 if unit == "h" else 50] if hidden else [n - 1, n]:
                for gap in [2, 13] if hidden else [1]:
                    ms = 1000 * (i * factor + rem * gap)
                    for spaced in [False, True] if hidden else [False]:
                        base = f"{i}{unit}"
                        extended = base + (" " if spaced else "") + f"{gap}{small}"
                        yield [ms, {"spaced": spaced}], extended
                        yield [ms, {"brief": True, "spaced": spaced}], base if i >= n else extended
        if hidden:
            yield [60500, {"brief": True}], "1m1s"
            yield [720500, {"brief": True}], "12m1s"
    elif c.symbol == "formatTimeAgo":
        seconds = [0, a - 1, a, a + 1, 30, 59, b - 1, b, b + 1, 301] if hidden else [a - 1, a, b - 1, b]
        for s in seconds:
            for suffix in (False, True):
                minutes = (s + 30) // 60
                end = " ago" if suffix else ""
                old = f"{minutes}m" + end if minutes else ("just now" if suffix else f"{s}s")
                ms = s * 1000 + (350 if hidden else 0)
                yield [ms, {"suffix": suffix}], old
                yield (
                    [ms, {"live": True, "suffix": suffix}],
                    "live" if s < a else f"{s}s" + end if s < b else old,
                )
        if hidden:
            yield [-1, {"live": True, "fallback": "missing"}], "missing"
            yield [None, {"live": True}], "unknown"
    else:
        for n in [1, a + b, a + b + 1, a + b + 2, 31, 42] if hidden else [a + b + 1, 26]:
            text = ("abcdefghijklmnopqrstuvwxyz" * 2)[:n]
            raw = ".." + text.upper() + "..."
            yield [raw], text
            yield [raw, {"short": True}], text[:a] + "-" + text[-b:] if n > a + b + 1 else text
        if hidden:
            yield [None, {"short": True}], ""
            yield ["   foo  bar ", {"short": True}], "foo-bar"
            text = "long-short-title-label-123456"
            yield ["..LONG short title-label-123456...", {"short": True}], text[:a] + "-" + text[-b:]
