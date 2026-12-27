"""Verify the paired-plane card and its independent page placement."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/paired_planes"
PRICES = ROOT / "silicon/n7-paired-planes.yaml"
MODEL = ROOT / "models/llama-3.1-70b/config.json"
BANK = 1280 * 2048
PEAK = 6 * 96 * 112 * 2 * 1.05e9
WIDE = 6 * 96 * 128 * 2 * 1.05e9
AREA = 9.288**2


def _step(m: dict[str, Any], context: int = 4096, *, force_stack: bool = False) -> dict[str, Any]:
    engine = _core.CostModel.from_machine_json(str(MODEL), json.dumps(m))
    req = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="bf16"))
    state = json.dumps({"contexts": [float(context)] * 32})
    result = json.loads(engine.search(req, state, m["device_count"], [1], "engine"))["best"]
    p = result["plan"]
    assert (p["tp"], p["dp"], p["pp"]) == (m["device_count"], 1, 1)
    assert p["weight_format"] == p["kv_format"] == "fp8"
    assert p["compute_format"] == "bf16" and p["groups_in_flight"] == 1
    step = result["step"]
    if force_stack:
        p.update(default_placement={"stacked_dram": 1.0}, placement={}, layer_placement={})
        step = json.loads(engine.step(json.dumps(p), state))
    assert step["feasible"] and step["realisable_engine"]
    return dict(step)


def test_paired_plane_layout() -> None:
    m = machine.load(HERE / "machine.yaml").data
    old = machine.load(ROOT / "experiments/hackathon/ch8_n7_five_plane.yaml").data
    size = 30 * 2 * 78 * BANK
    ref = sizing.vary(old, "tier.stacked_dram.capacity_bytes", size)
    for k in ("device", "topology", "device_count", "capabilities", "shared_nodes"):
        assert m[k] == ref[k]

    # Minimize square side over integral bank widths at the decimal density bound.
    def dims(w: int) -> tuple[int, int]:
        h = math.ceil(8 * BANK / (590 * 9 * w))
        gap = math.ceil(3264 / (6 * w))
        return 36 * w, 5 * (13 * h + 3 * gap)

    assert dims(86) == (3096, 3095)
    assert min(max(dims(w)) for w in range(1, 87)) == 3096
    assert (87 * 36) > 3096
    assert 6 * 86 * 7 - 3 * 1024 == 540
    assert size == 2 * (24 + 24 + 30) * 30 * BANK
    assert pytest.approx((3096 * 0.003) ** 2) == AREA
    book = load_silicon(PRICES)
    assert book.stacked_layers(m) == pytest.approx((2, size / 2))
    for peak in (PEAK, WIDE):
        d = sizing.vary(m, "peak.bf16", peak)
        assert sum(book.area_mm2(d).values()) < AREA
        assert book.breakdown(d)["area_mm2"] == pytest.approx(AREA)
        assert book.static_w == math.ceil(AREA * 55 / 4) / 100
        assert not book.excluded(d)
    rates = {row["id"]: row["read_bytes_per_s"] for row in m["device"]["paths"]}
    assert rates["stack"] == 30 * 62.5e9 < 30 * 1024 * 0.5e9 / 8
    assert rates["sram"] > 6 * (96 + 128) * 2 * 1.05e9


def test_paired_plane_bill() -> None:
    m = machine.load(HERE / "machine.yaml").data
    price = load_silicon(PRICES)
    ratio = 145 / (9.288 + 0.2)
    sites = math.floor(math.pi * (ratio**2 - math.sqrt(2) * ratio))
    assert price.bonded_sites(AREA) == sites == 665
    good = (1 + 0.09 * AREA / 1000) ** -10 * (1 + 0.08 * AREA / 1000) ** -10
    good *= 0.975 * 0.95**2 * 0.99
    one = ((9500 + 2 * (5992 + 1000)) / sites + 10) / good + AREA * 0.025253
    assert price.cost(m) == pytest.approx(8 * one, abs=1e-8)
    assert round(8 * one, 2) == 499.04


def test_paired_plane_grid() -> None:
    saved = json.loads((HERE / "sizing.json").read_bytes())
    assert saved["prices_sha256"] == hashlib.sha256(PRICES.read_bytes()).hexdigest()
    assert saved["grids"] == [[2, 4, 8], [6 * 96 * j * 2 * 1.05e9 for j in (80, 96, 112, 128)]]
    m = machine.load(HERE / "machine.yaml").data
    price = load_silicon(PRICES)
    eligible = []
    for count, peak in itertools.product(*saved["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.bf16", peak)
        assert not price.excluded(d)
        step, cost = _step(d), price.cost(d)
        for row in saved["points"]:
            if row["values"] == [count, peak]:
                assert row["tpot_s"] == pytest.approx(step["tpot"], rel=1e-9)
                assert row["cost"] == pytest.approx(cost, rel=1e-9)
        if step["tpot"] <= 0.010:
            assert step["capacity_used"]["host"] == 0
            eligible.append((cost, step["tpot"], count, peak))
    assert len(eligible) == 2
    (target,) = saved["results"]
    assert target["tpot_target_s"] == pytest.approx(0.010)
    best = target["best"]
    assert best["values"] == [8, PEAK]
    # The two wider points tie on cost. The score objective does not minimize time.
    assert best["cost"] == pytest.approx(min(x[0] for x in eligible))
    (selected,) = [x for x in eligible if list(x[2:]) == best["values"]]
    assert selected[:2] == pytest.approx((best["cost"], best["tpot_s"]))
    assert eligible[0][0] == eligible[1][0] and eligible[1][1] < eligible[0][1]


def test_paired_plane_packing_and_margin() -> None:
    layout = runpy.run_path(str(HERE / "replay.py"))
    layout["verify_balance"]()
    for s, r in itertools.product(range(30), range(32)):
        page = layout["packed"](s, r)
        assert page // 32 == s
        assert layout["unpack"](page) == (s, r)
    assert layout["sensitivity"](590, 5992) == pytest.approx((3096, 665, 499.0384068))
    assert layout["sensitivity"](560.5, 5992)[2] > 531.39
    payload, scales, remaining = layout["budget"]()
    assert (payload, scales, remaining) == (2808768, 22102, 14570)
    assert layout["PAGES"] * 95 // 100 == payload + scales + remaining
    for row, plane, pair, c in itertools.product((0, 1279), range(2), range(39), range(30)):
        p = layout["encode"](c, plane, pair * 2 + 1, row)
        assert layout["decode"](p) == (c, plane, pair * 2, row)
    m = machine.load(HERE / "machine.yaml").data
    stack = _step(m, force_stack=True)
    assert stack["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": payload * 4096}
    assert stack["tpot"] == pytest.approx(_step(m)["tpot"], rel=1e-9)
    assert _step(m, 4337)["capacity_used"]["host"] == 0
    assert _step(m, 4338)["capacity_used"]["host"] > 0
    d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1.875e12 * 0.9)
    d = sizing.vary(d, "level.card.bytes_per_s", 112e9 * 0.9)
    assert _step(sizing.vary(d, "peak.bf16", 0.9 * PEAK))["tpot"] > 0.010
    assert _step(sizing.vary(d, "peak.bf16", 0.9 * WIDE))["tpot"] < 0.010
