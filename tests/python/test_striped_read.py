"""Reproduce the striped memory design's price and physical cross-checks."""

from __future__ import annotations

import hashlib
import itertools
import json
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/parallel_ring/striped"
PRICE = HERE / "prices.yaml"


def script(name: str) -> dict[str, Any]:
    return runpy.run_path(str(HERE / (name + ".py")))


def test_wafer_conversion() -> None:
    search = script("conversion")
    independent = script("verify_sites")
    for radius, count in ((150000, 1252), (148000, 1223)):
        feasible, upper, xy = search["maximum"](radius=radius)
        assert upper == feasible == count
        assert independent["witness"](*xy, radius=radius) == count
        assert independent["column_bound"](radius=radius) == count
    assert search["proxy"](1252) == 5008
    # A tiny disk that admits exactly four squares when centered at a corner.
    assert search["maximum"](4, 4, 6)[:2] == (4, 4)


def test_reticle_and_assembly() -> None:
    check = script("expose")
    field = check["expose"]()
    assert field["sites"] == field["priced"] == 3912
    assert field["full"] == 68 and field["partial"] == 36
    assert 91.7 < field["clearance_um"] < 91.8
    assert check["expose"](margin=150000)["sites"] == 3900
    assert check["cut"]() == (11500, 23300, 38600)
    incoming, vias, longest = script("contacts")["allocate"]()
    assert longest == 141 and len(incoming[0]) == 1290 and len(vias[1]) == 3431


def test_layout_and_parity() -> None:
    design = script("layout")
    assert design["check_addresses"]() == 22528
    assert design["check_bursts"]() == 31520
    # Recover the physical stripe by concatenating 256 bits and a check
    # four times, independently of the reader's lane permutation.
    original = iter(range(1024))
    physical = [next(original) if k % 257 != 256 else 1024 + k // 257 for k in range(1028)]
    for k, w in enumerate(physical):
        assert design["wire"](w, 31)[2] == k % 4
    plan = design["floorplan"]()
    assert plan["feed_capacity"] == 2670 and plan["feed_demand"] == 2416
    assert plan["body_spare"] == pytest.approx(55.889)
    t = design["timing"]
    assert 92 < t()["cycle_ns"] < 93
    assert t(extra=2)["margin_mV"] > 0 > t(c=4)["margin_mV"]


def test_commands_and_screen() -> None:
    commands = script("service")
    assert commands["check_addresses"]() == 3705
    a, b = commands["audit"](), commands["audit"](False)
    assert a["commands"] - b["commands"] == 1920
    assert a["busy_ns"] == 7_846_464
    assert 0.500 < a["far_fraction"] < 0.501
    assert a["dram_w"] == pytest.approx(14.04346201)
    test = script("screen")["budget"]()
    assert test["descending"] == 12
    assert test["pages_per_pass"] == 2_981_888 and test["holds"] == 2
    assert test["elapsed_s"] == pytest.approx(2.0930816)
    assert test["refresh_gap_ns"] == 5_166_080
    assert test["elapsed_s"] + test["probe_s"] < 14 / 8 * 6 * 16.793088 / 50


def test_discrete_network() -> None:
    pytest.importorskip("scipy")
    study = script("stress")
    mesh = study["Mesh"](1200)
    n = mesh.n
    # Assemble a dense reference from individual edge contributions.
    tangential = [0.7, 1.3]
    points = mesh.points([(123, 352), (2500, 5160), (901, 1900)])
    z = np.zeros((2 * n, 2 * n))
    for level, weight in enumerate(tangential):
        for j in range(n):
            p = level * n + j
            z[p, p] += 0.15 if level == 0 else 0
            for k, value in ((1, mesh.dy / mesh.dx), (mesh.nx, mesh.dx / mesh.dy)):
                if (k == 1 and j % mesh.nx == mesh.nx - 1) or j + k >= n:
                    continue
                for u in (p, p + k):
                    z[u, u] += weight * value
                z[p, p + k] = z[p + k, p] = -weight * value
    bridge = np.eye(n) * 0.45 + 1.2 * (points.T @ points).toarray()
    z += np.block([[bridge, -bridge], [-bridge, bridge]])
    rhs = np.linspace(0.1, 0.9, 2 * n)
    tapped = [(points, 1.2, np.array([1.0, -1.0]))]
    solved = mesh.solve(tangential, [0, 0.45], [0.15, 0], rhs, tapped=tapped)
    np.testing.assert_allclose(solved.ravel(), np.linalg.solve(z, rhs), rtol=1e-8)
    # Uniform logic heating, insulated back, independent one-dimensional answer.
    heat = np.zeros((4, n))
    heat[3] = 98 / n
    actual = mesh.temperature(heat, (), credit=0)
    assert actual == pytest.approx(17 + 98 * (3.8 + 30 / 120) / 16.793088, rel=1e-8)


def test_common_price() -> None:
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    ledger = script("ledger")
    plan = ledger["areas"]()
    assert plan["logic"] < plan["site"] == pytest.approx(16.793088)
    test = ledger["up"](ledger["test_floor"]())
    assert test == 0.33
    expected = ledger["dollars"](plan["site"], test)
    assert 53.22 < expected < 53.23 and book.cost(m) == pytest.approx(expected)
    study = dict(ledger["study"]())
    for values in study.values():
        assert values[2] < values[1] < values[0]
    assert 237 < ledger["limits"]()["wafer premium to erase savings"] < 238


def test_every_grid_point() -> None:
    # Re-evaluate the pruned points too. Neither the winner nor the grid
    # classification depends on trusting the committed sizing output.
    raw = json.loads((HERE / "sizing.json").read_bytes())
    assert raw["prices_sha256"] == hashlib.sha256(PRICE.read_bytes()).hexdigest()
    assert raw["grids"] == [[1, 2, 4, 8], [n * 8.192e12 for n in range(10, 18)]]
    saved = {tuple(p["values"]): p for p in raw["points"]}
    assert len(saved) == len(raw["points"]) == raw["evaluated"] == 11
    m = machine.load(HERE / "machine.yaml").data
    rates = load_silicon(PRICE)
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    request = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="fp8"))
    context = json.dumps({"contexts": [4096.0] * 32})
    valid = []
    for count, peak in itertools.product(*raw["grids"]):
        variant = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.fp8", peak)
        cost, excluded = rates.cost(variant), rates.excluded(variant)
        engine = _core.CostModel.from_machine_json(model, json.dumps(variant))
        result = json.loads(engine.search(request, context, int(count), [1], "engine"))["best"]
        if (count, peak) in saved:
            row = saved[count, peak]
            assert row["cost"] == pytest.approx(cost)
            assert row["excluded"] == excluded
            if result is None:
                assert row["tpot_s"] is None
            else:
                assert row["tpot_s"] == pytest.approx(result["step"]["tpot"], rel=1e-9)
        if result and not excluded and result["step"]["tpot"] <= 0.010:
            assert result["step"]["feasible"] and result["step"]["realisable_engine"]
            valid.append((cost, count, peak, result["step"]["tpot"]))
    assert len(valid) == 1
    winner = raw["results"][0]["best"]
    assert valid[0][1:3] == (8, 114.688e12) == tuple(winner["values"])
    assert winner["tpot_s"] == pytest.approx(valid[0][3], rel=1e-9)
    assert winner["cost"] == pytest.approx(valid[0][0])


def test_receiver_and_refresh() -> None:
    replay = script("deadlines")
    b = replay["native_budget"]()
    trace = replay["bound"](b)
    counts = script("service")["audit"]()
    assert trace["commands"] == counts["commands"]
    assert trace["actions"] == {"open": 11200, "burst": 173802, "refresh": 7840}
    assert trace["check_ns"] == 9
    assert trace["max_body"] == 95090
    assert trace["slack"] == 920
    assert trace["stall"] == 774560
    assert trace["tpot_ms"] == pytest.approx(9.876074, abs=0.0000006)
    # Verify the phase bound by a different walk, labelling every refresh group.
    slots = replay["Raster"](120, 32, 24, 16)
    exchange = 14 * (75 + 380) + 96
    slots.block(exchange, 49, 0)
    per_layer = 27 + slots.body + 2 * exchange
    last: dict[int, int] = {}
    worst = 0
    cursor = 0
    for step in range(3):
        for layer in range(80):
            origin = step * 10_000_000 + layer * per_layer + 27
            for start in slots.refresh:
                for i in range(49):
                    now = origin + start + 120 * i
                    if cursor in last:
                        worst = max(worst, now - last[cursor])
                    last[cursor] = now
                    cursor = (cursor + 1) % 11648
    assert len(last) == 11648
    assert worst == 15568311 and trace["refresh_ms"] == worst / 1e6
    sparse = replay["bound"](b, count=37)
    assert sparse["commands"] == script("service")["audit"](False)["commands"]
    assert sparse["refresh_ms"] == 19.735635
    assert sparse["stall"] == 889760


def test_deadline_crossings() -> None:
    replay = script("deadlines")
    b = replay["native_budget"]()
    run = replay["bound"]
    assert run(b, hop=127)["tpot_ms"] < 10 < run(b, hop=128)["tpot_ms"]
    assert run(b, opening=140)["tpot_ms"] < 10 < run(b, opening=141)["tpot_ms"]
    assert run(b, opening=132, hop=100)["tpot_ms"] < 10 < run(b, opening=132, hop=110)["tpot_ms"]
    assert run(b, length=33)["tpot_ms"] > 10
    with pytest.raises(ValueError):
        run(b, banks=0)
