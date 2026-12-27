"""Challenge 8. Check the six-high price and replay from the stock what-if machine."""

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
EXPERIMENT = ROOT / "experiments/hackathon"
PRICES = ROOT / "silicon/n7-six-high.yaml"
MACHINE = EXPERIMENT / "ch8_n7_six_high.yaml"
GRID = EXPERIMENT / "ch8_n7_six_high_sizing.json"
MIB = 2**20


def _from_stock() -> dict[str, Any]:
    m = machine.load(ROOT / "machines/fractile-like.yaml").data
    for param, value in {
        "level.node.devices": 1,
        "level.card.devices": 8,
        "tier.sram.capacity_bytes": 8 * MIB,
        "tier.sram.read_bytes_per_s": 3e12,
        "tier.stacked_dram.capacity_bytes": 30 * 26 * 6 * 1280 * 2048,
        "tier.stacked_dram.read_bytes_per_s": 30 * 1e12 / 16,
        "level.card.bytes_per_s": 8 * 14e9,
        "level.node.bytes_per_s": 5 * 14e9,
        "peak.bf16": 2 * 3 * 100**2 * 2 * 1.05e9,
    }.items():
        m = sizing.vary(m, param, value)
    return m


def test_six_high_machine_and_grid() -> None:
    # The fixed input avoids a flat price probe at the stock machine's much
    # larger logic area. No faster path, shorter latency or extra efficiency.
    m = machine.load(MACHINE).data
    stock = _from_stock()
    del stock["device"]["compute"]["peak_flops_per_s"]["fp8"]
    for k in ("name", "description", "source"):
        stock.pop(k)
        m.pop(k)
    assert m == stock
    rows = json.loads(GRID.read_text(encoding="utf-8"))
    book = load_silicon(PRICES)
    assert book.excluded(m) is None
    assert rows["prices_sha256"] == book.sha256
    assert rows["params"] == ["level.card.devices", "peak.bf16"]
    assert rows["grids"] == [[2, 4, 8], [12 * n**2 * 1.05e9 for n in (80, 90, 100, 110, 120)]]
    target = rows["results"][0]
    best = target["best"]
    assert target["tpot_target_s"] == pytest.approx(0.010)
    assert best["values"] == [8, 126e12] and best["excluded"] is None
    assert best["cost"] == pytest.approx(book.cost(m))


def test_six_high_geometry_and_links() -> None:
    m = machine.load(MACHINE).data
    b = load_silicon(PRICES)
    parts = b.breakdown(m)
    assert m["device_count"] == 8 and parts["chiplets"] == 1
    channels, banks, layers = 30, 26, 6
    layer = channels * banks * 1280 * 2048
    assert b.stacked_layers(m) == pytest.approx((layers, layer))
    area = channels * banks * 800 / 8192
    assert parts["area_mm2"] == pytest.approx(area)
    assert b.static_w == math.ceil(100 * area * 55 / 400) / 100

    # Equal channel stripes. A page uses two adjacent DRAM rows.
    pages = 11_700 * MIB // 4096
    assert pages == channels * layers * banks * 640
    for ch, die, bank in itertools.product(range(channels), range(layers), range(banks)):
        for pair in (0, 639):
            page = ((pair * banks + bank) * layers + die) * channels + ch
            assert 0 <= page < pages
            i, c = divmod(page, channels)
            j, d = divmod(i, layers)
            assert (c, d, *divmod(j, banks)) == (ch, die, pair, bank)

    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["stack"] == 1.875e12 <= channels * 1024 * 0.5e9 / 8
    assert paths["host_link"] <= 5 * 14e9
    lanes = 8 + 8 + 5
    assert b.area_mm2(m) == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "compute": 318.84 * 126e12 / 1e15,
            "sram": 0.274 * 8 * MIB / 1e6,
            "memory_interface": 2 * 5,
            "links": lanes * 0.63,
        }
    )
    assert sum(b.area_mm2(m).values()) <= area
    # Full-rate power with the transceiver term rounded up to 0.01 pJ/bit.
    power = b.static_w + 126 * 0.204 + 8 * (1.875 * 0.77 + 3 * 0.219) + lanes * 0.69
    assert power <= parts["power_w"] < power + 8 * 0.182 * 0.01


def test_six_high_stack_price() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    area = 780 * 800 / 8192
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    assert sites == book.bonded_sites(area) <= book.dies_per_wafer(area)
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * area / 1000) ** -10
    # Six wafer pairs, one stack-level test and one organic substrate.
    stack = ((9500 + 6 * (3275.23 + 1000)) / sites + 10) / (logic * dram * 0.95**6 * 0.99)
    package = area * (4 * 0.005 + 0.005) / 0.99
    assert 8 * (stack + package) <= book.cost(m) < 8 * (stack + package + 1e-6 * area)


def _step(m: dict[str, Any], context: int) -> dict[str, Any]:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(m))
    req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [float(context)] * 32})
    best = json.loads(cm.search(req, state, 8, [1], "engine"))["best"]
    plan, step = best["plan"], best["step"]
    assert (plan["tp"], plan["dp"], plan["pp"]) == (8, 1, 1)
    assert plan["compute_format"] == "bf16"
    assert plan["weight_format"] == plan["kv_format"] == "fp8"
    assert step["feasible"] and step["realisable_engine"]
    return dict(step)


def test_six_high_residency_and_headroom() -> None:
    m = _from_stock()
    best = json.loads(GRID.read_text(encoding="utf-8"))["results"][0]["best"]
    step = _step(m, 4096)
    assert step["tpot"] == pytest.approx(best["tpot_s"])
    assert step["capacity_used"]["host"] == 0 and step["tpot"] < 0.010
    assert _step(m, 4337)["capacity_used"]["host"] == 0
    assert _step(m, 4338)["capacity_used"]["host"] > 0

    def stressed(fraction: float) -> float:
        d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1.875e12 * fraction)
        d = sizing.vary(d, "level.card.bytes_per_s", 112e9 * fraction)
        out = _step(d, 4096)
        assert out["capacity_used"]["host"] == 0
        return float(out["tpot"])

    assert stressed(0.90) < 0.010 < stressed(0.85)
