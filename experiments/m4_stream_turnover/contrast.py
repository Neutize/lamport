"""One primary interaction, blocked randomization test and whole-pair resampling."""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from statistics import mean, quantiles
from typing import Any

from turnover import MARK, MODES, PAIRS, PERIODS, Block, limits

CEILING = 5_000_000


def endpoints(row: dict[str, Any]) -> dict[str, int]:
    target, *guards, follower = row["streams"]
    mark = target["t8"]
    text = follower["text"]
    latency = CEILING if text is None else min(CEILING, text - mark)
    return {
        "wait": latency,
        "id": follower["id"] - mark,
        "dispatch": follower["start"] - mark,
        "text_after_dispatch": CEILING if text is None else min(CEILING, text - follower["start"]),
        "capped": int(latency == CEILING),
        "unseen": int(text is None),
        "guards_open": sum(x["end"] > mark for x in guards),
        "guards_started": sum(x["id"] <= mark < x["end"] for x in guards),
        "overrun": target["n8"] - MARK,
    }


def validate(row: dict[str, Any], detail: bool) -> None:
    """Fail on protocol errors. Keep late arrivals and all observed cancellation outcomes."""
    for i, (x, cap) in enumerate(zip(row["streams"], limits(row["mode"]), strict=True)):
        assert 0 <= x["start"] <= x["sent"] <= x["id"] <= x["end"]
        assert x["text"] is None or x["start"] <= x["text"] <= x["end"]
        if i == 0:
            assert x["id"] <= x["t8"] <= x["end"] and MARK <= x["n8"] <= x["n"]
        else:
            assert x["n8"] is None and x["t8"] is None
        if i == 0 and row["mode"] == "cut":
            assert x["n"] == x["n8"] <= cap and not x["done"]
        else:
            assert x["n"] == x["usage"] == cap and x["reason"] == "length" and x["done"]
    assert endpoints(row)["dispatch"] >= 0
    s = row["stats"]
    assert s["length"] >= (4 if row["mode"] == "cut" else 5)
    assert s["running"] == s["waiting"] == s["error"] == 0
    assert s["prompt"] == 5 * 96 and s.get("hits", 0) == 0
    trace = row["trace"]
    assert bool(trace) == detail
    if trace:
        assert sum(k * t for k, _, t, _, _ in trace["rows"]) == 5 * 96
        assert all(k > 0 and min(c, p, g, d) >= 0 for k, c, p, g, d in trace["rows"])


def interaction(block: Block, launches: list[dict[str, Any]], key: str = "wait") -> int:
    """Integer sum over the three repetitions, in microseconds. Orient shams by time."""
    totals = []
    for arm, data in zip(block.order, launches, strict=True):
        assert data["arm"] == arm
        rows = data["rows"]
        assert [(x["mode"], x["seed"]) for x in rows] == block.waves()
        for x in rows:
            validate(x, block.kind != "quiet")
        values = {m: sum(endpoints(x)[key] for x in rows[1:] if x["mode"] == m) for m in MODES}
        totals.append(values["full"] - values["cut"])
    return (totals[1] - totals[0]) * (-1 if block.order == "BA" else 1)


def inference(diffs: Sequence[int], orders: Sequence[str]) -> dict[str, Any]:
    assert len(diffs) == len(orders) == PAIRS
    assert all(sorted(orders[i : i + 6]) == ["AB"] * 3 + ["BA"] * 3 for i in (0, 6))
    actual = sum(diffs)
    raw = [d if order == "AB" else -d for d, order in zip(diffs, orders, strict=True)]
    permutations = [
        2 * sum(raw[i] for i in first + second) - sum(raw)
        for first in itertools.combinations(range(6), 3)
        for second in itertools.combinations(range(6, 12), 3)
    ]
    assert len(permutations) == 400 and actual in permutations
    p = sum(abs(x) >= abs(actual) for x in permutations) / len(permutations)
    rng = random.Random(48127)
    scale = 1000 * PERIODS
    boot = [
        (sum(rng.choices(diffs[:6], k=6)) + sum(rng.choices(diffs[6:], k=6))) / (PAIRS * scale)
        for _ in range(20_000)
    ]
    q = quantiles(boot, n=40, method="inclusive")
    drop = [(actual - d) / ((PAIRS - 1) * scale) for d in diffs]
    by_order = {
        k: mean(d for d, o in zip(diffs, orders, strict=True) if o == k) / scale
        for k in ("AB", "BA")
    }
    estimate = actual / (PAIRS * scale)
    return {
        "ms": estimate,
        "p": p,
        "interval_ms": [q[0], q[-1]],
        "order_ms": by_order,
        "loo_ms": [min(drop), max(drop)],
        "pairs_ms": [d / scale for d in diffs],
        "passes": estimate >= 50 and min(by_order.values()) > 0 and p < 0.05,
    }
