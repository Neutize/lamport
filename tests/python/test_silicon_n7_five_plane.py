"""Check the 9 mm square design, its binding area, and the whole Challenge 8 grid."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/hackathon"
MACHINE = EXP / "ch8_n7_five_plane.yaml"
GRID = EXP / "ch8_n7_five_plane_sizing.json"
PRICES = ROOT / "silicon/n7-five-plane.yaml"
PEAK = 6 * 96 * 112 * 2 * 1.05e9
CHANNELS, LAYERS, BANKS = 30, 5, 32
BANK_BYTES = 1280 * 2048


def _from_stock() -> dict[str, Any]:
    m = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 8,
        "tier.sram.capacity_bytes": 8 * 2**20,
        "tier.sram.read_bytes_per_s": 3e12,
        "tier.stacked_dram.capacity_bytes": CHANNELS * LAYERS * BANKS * BANK_BYTES,
        "tier.stacked_dram.read_bytes_per_s": CHANNELS * 1e12 / 16,
        "level.card.bytes_per_s": 8 * 14e9,
        "level.node.bytes_per_s": 5 * 14e9,
        "peak.bf16": PEAK,
    }.items():
        m = sizing.vary(m, key, value)
    return m


def _step(m: dict[str, Any], context: int = 4096) -> dict[str, Any]:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(m))
    req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [float(context)] * 32})
    best = json.loads(cm.search(req, state, m["device_count"], [1], "engine"))["best"]
    plan = best["plan"]
    assert (plan["tp"], plan["dp"], plan["pp"]) == (m["device_count"], 1, 1)
    assert plan["weight_format"] == plan["kv_format"] == "fp8"
    assert plan["compute_format"] == "bf16"
    assert best["step"]["feasible"] and best["step"]["realisable_engine"]
    return dict(best["step"])


def test_five_plane_pitch_and_bandwidth() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    # 6 by 5 channels, 4 by 8 banks per channel, dimensions in um.
    assert 6 * 4 * 125 * 3 == 5 * 8 * 75 * 3 == 9000
    planar_um2 = 61.20e6 * BANK_BYTES * 8 / (16 * 2**30)
    assert math.ceil(planar_um2 / (125 * 3**2)) == 67
    assert 4 * 125 * (75 - 67) == 4000  # sites in one four-bank strip
    assert book.stacked_layers(m) == pytest.approx((5, 960 * BANK_BYTES))
    assert book.breakdown(m)["area_mm2"] == pytest.approx(81)
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["stack"] == 1.875e12 <= CHANNELS * 1024 * 0.5e9 / 8
    assert paths["host_link"] <= 5 * 14e9
    assert paths["sram"] > 6 * (96 + 112) * 2 * 1.05e9

    # A logical row holds sixteen pages. A page spans a pair of adjacent banks.
    pages = CHANNELS * LAYERS * 1280 * 16
    assert pages * 4096 == CHANNELS * LAYERS * BANKS * BANK_BYTES
    for ch, die, pair in itertools.product(range(CHANNELS), range(LAYERS), range(16)):
        for row in (0, 1279):
            page = ((row * LAYERS + die) * CHANNELS + ch) * 16 + pair
            assert 0 <= page < pages
            stripe, slot = divmod(page, 16)
            plane, channel = divmod(stripe, CHANNELS)
            assert (*divmod(plane, LAYERS), channel, slot) == (row, die, ch, pair)
            assert 2 * slot + 1 < BANKS


def test_five_plane_cost() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    parts = book.area_mm2(m)
    assert parts == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "compute": 318.84 * PEAK / 1e15,
            "sram": 0.274 * 8 * 2**20 / 1e6,
            "memory_interface": 2 * 5,
            "links": (8 + 8 + 5) * 0.63,
        }
    )
    assert sum(parts.values()) < 81
    assert book.static_w == math.ceil(81 * 55 / 4) / 100
    r = 145 / (9 + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    assert book.bonded_sites(81) == sites == 710
    logic = (1 + 0.09 * 81 / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * 81 / 1000) ** -10
    stack = ((9500 + 5 * (3275.23 + 1000)) / sites + 10) / (logic * dram * 0.95**5 * 0.99)
    assert book.cost(m) == pytest.approx(8 * (stack + 81 * 0.025253))


def test_five_plane_replay_all_points() -> None:
    m, stock = machine.load(MACHINE).data, _from_stock()
    for key in ("name", "description", "source"):
        stock[key] = m[key]
    # The shipped machine also advertises native FP8. Test both with BF16 compute.
    del stock["device"]["compute"]["peak_flops_per_s"]["fp8"]
    assert m == stock
    stock = _from_stock()
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    book = load_silicon(PRICES)
    assert grid["prices_sha256"] == book.sha256
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [6 * 96 * k * 2 * 1.05e9 for k in range(80, 145, 16)]]
    points = []
    for n, peak in itertools.product(*grid["grids"]):
        versions = []
        for machine_in in (m, stock):
            d = sizing.vary(machine_in, "level.card.devices", int(n))
            d = sizing.vary(d, "peak.bf16", peak)
            assert book.excluded(d) is None
            versions.append((_step(d), book.cost(d)))
        assert versions[0] == versions[1]
        step, cost = versions[0]
        if step["tpot"] <= 0.010:
            points.append((cost, step["tpot"], n, peak, step["capacity_used"]["host"]))
    (target,) = grid["results"]
    best = target["best"]
    assert target["tpot_target_s"] == pytest.approx(0.010)
    assert min(points) == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK, 0))
    assert best["values"] == [8, PEAK] and best["excluded"] is None


def test_five_plane_residency_and_derating() -> None:
    m = _from_stock()
    assert _step(m, 4793)["capacity_used"]["host"] == 0
    assert _step(m, 4794)["capacity_used"]["host"] > 0

    def stressed(fraction: float) -> float:
        d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1.875e12 * fraction)
        d = sizing.vary(d, "level.card.bytes_per_s", 112e9 * fraction)
        d = sizing.vary(d, "peak.bf16", PEAK * fraction)
        return float(_step(d)["tpot"])

    assert stressed(0.95) < 0.010 < stressed(0.90)
