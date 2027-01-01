"""Fixed design for the stop-button replay. Times in the event transcript are microseconds."""

from __future__ import annotations

import itertools
import random
from typing import NamedTuple

MODEL = "models/qwen3-1.7b-base"
EXTRA = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", str(2**31)]
MODES = ("short", "cut", "full")
ARMS = {"A": "baseline", "B": "plan"}
ORDERS = list(itertools.permutations(MODES))
MARK = 8
LIMIT = 64
PROBE = 16
PRIMARY_SEED = 732401
COUNT = 128
PAIRS = 12
SEQUENCE_SEED = 731977
PERIODS = 3
# The synthetic tail is a newline and '1, 2, 3, 4, 5,' in this tokenizer.
TAIL = [198, 16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11]


class Block(NamedTuple):
    kind: str
    index: int
    order: str

    def flags(self) -> list[str]:
        extra = [*EXTRA, "--no-enable-prefix-caching"]
        if self.kind != "quiet":
            extra.append("--enable-logging-iteration-details")
        return extra

    def waves(self) -> list[tuple[str, int]]:
        """Treatments share all five prompts in a connected triple, across both restarts."""
        base = {"main": 81000, "sham": 82000, "quiet": 83000}[self.kind] + 4 * self.index
        out = [("full", base)]  # warm-up, retained in raw data
        for r in range(PERIODS):
            modes = ORDERS[self.index % len(ORDERS)]
            out.extend((m, base + r + 1) for m in modes[r:] + modes[:r])
        return out


def blocks() -> list[Block]:
    # Two balanced draws over C(6,3) ** 2 assignments. No reshuffle between trials.
    rng = random.Random(SEQUENCE_SEED)
    forward = rng.sample(range(6), 3) + rng.sample(range(6, 12), 3)
    result = []
    for i in range(PAIRS):
        result.append(Block("main", i, "AB" if i in forward else "BA"))
        if i in (1, 4, 7, 10):
            j = i // 3
            result.append(Block("sham", j, ("AA", "BB", "BB", "AA")[j]))
        if i in (3, 9):
            j = i // 6
            result.append(Block("quiet", j, ("BA", "AB")[j]))
    return result


def prompts(seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(1000, 30000) for _ in range(96 - len(TAIL))] + TAIL for _ in range(5)]


def limits(mode: str) -> list[int]:
    return [MARK if mode == "short" else LIMIT, LIMIT, LIMIT, LIMIT, PROBE]


def compact(rows: list[tuple[int, ...]]) -> list[list[int]]:
    """Run-length encode adjacent identical scheduler rows while retaining order."""
    return [[sum(1 for _ in group), *key] for key, group in itertools.groupby(rows)]
