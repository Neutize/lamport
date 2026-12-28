"""Independent checks of the parallel-ring card and the stock engine grid."""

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
HERE = ROOT / "experiments/parallel_ring"
PRICE = HERE / "prices.yaml"
RING = runpy.run_path(str(HERE / "ring.py"))
CASE = RING["Design"]
AREA = 8.436**2
BANK = 1240 * 2048
CAPACITY = 9600 * BANK
PEAK = 26 * 32 * 64 * 2 * 2e9


def search(m: dict[str, Any], context: int = 4096) -> dict[str, Any] | None:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    engine = _core.CostModel.from_machine_json(model, json.dumps(m))
    req = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="bf16"))
    state = json.dumps({"contexts": [float(context)] * 32})
    result: dict[str, Any] | None = json.loads(
        engine.search(req, state, m["device_count"], [1], "engine")
    )["best"]
    return result


def test_floorplan() -> None:
    assert 3 * (2 * 8 * 170 + 75 + 1) == 8388
    assert 50 * 167 <= 8388
    assert 37.47e6 * 0.83 * BANK / (2**31 * 1.30) <= 167 * 170
    assert 16 * 522 + 36 == 8388
    assert 522 // 3 - 2 >= 13 * 13 and 75 // 3 - 2 == 23
    assert 13 * 23 >= 288 and 288 * 4 == 1024 + 128
    # C4 coordinates. Two adjacent edges and an opposite control edge.
    pads: set[tuple[int, int]] = set()
    for edge, slices in enumerate([4, 4, 1]):
        for j in range(slices * 27 + 12):
            a, b = 1560 + (j // 3) * 130, 130 + j % 3 * 130
            point = [(a, b), (b, a), (a, 8320 - b)][edge]
            assert point not in pads and all(130 <= v <= 8388 - 130 for v in point)
            pads.add(point)
    assert len(pads) == 279
    assert (19 * 9 + 4 * 3) * 0.02 == 3.66


def test_placement() -> None:
    lengths = []
    counts = [0] * 16
    for row in range(8):
        owners = RING["columns"](row)
        assert len(owners) == 50 and owners == sorted(owners)
        for x, p in enumerate(owners):
            counts[p] += 1
            dx = abs(167 * (x + 0.5) - (18 + 522 * (p + 0.5)))
            lengths.append(dx + 37.5 + (row + 0.5) * 170)
    assert max(lengths) == 1802 and counts == [25] * 16
    # Use each pair once per physical row and open only half a row at a time.
    for p in range(48):
        addresses = [RING["locate"](p, i) for i in range(100)]
        assert set(addresses) == set(itertools.product([0], range(4), range(25)))
        for plane in range(4):
            first = [v for _, j, v in addresses[:52] if j == plane]
            assert first == (list(range(13)) if p % 16 < 8 else list(range(12, 25)))
        assert RING["locate"](p, 117799)[0] == 1177


def test_page_budget_and_bandwidth() -> None:
    # Four dense projections followed or preceded by 4096 tokens of K and V.
    dense = (8192 * (2560 + 14336 + 2048 + 7168)) // 4096
    kv = 32 * 2 * 2 * 4096 * 128 // 4096
    scales = dense * 4096 // (128 * 128) * 4 + 2 * 8192 * 2 + 32 * 2 * 2 * 4
    assert (dense, kv, scales) == (52224, 16384, 85504)
    assert math.ceil((dense + kv + math.ceil(scales / 4096)) / 48) == 1430
    table = 32064 * 8192 // 4096
    common = 1178 * 100
    assert table == 1336 * 48
    assert common == 80 * 1430 + 2 * 1336 + 3 + 80 * 9 + 5
    assert common * 48 * 4096 == CAPACITY * 95 // 100
    # The engine stores two replicated FP8 norms, each 8192 bytes.
    norms = 2 * 8192 // 4096
    assert 80 * (dense + kv + norms) + 2 * table == 5617216
    for start in range(100):
        rows = RING["openings"](start, 1430)
        assert rows[0] and sum(rows) <= 116
        # Two cold openings, including the restart at the O reduction.
        assert 1430 * 4096 / (1430 * 64 + 2 * 100 + sum(rows) * 60) >= 59
    fifo, persistent = 16 * 48, 4 + 16 + 36
    transient = max(
        256 + 112 + 104 + 22,
        128 + 32 + 64 + 32 + 16 + 32 + 2 + 22,
        3 * 128 + 64 + 22,
        128 + 104 + 52,
    )
    assert fifo + persistent + transient == 1318 <= 5767168 * 95 // (100 * 4096)


def test_physical_banks() -> None:
    # Form the actual columns in each band independently of the address decoder.
    addresses = set()
    opening = RING["openings"](0, 100)
    for band in range(3):
        for p in range(16):
            pairs = [
                (y, x) for y in range(8) for x, owner in enumerate(RING["columns"](y)) if owner == p
            ]
            assert sum(y < 4 for y, _ in pairs) == 12 + (p < 8)
            last = -1
            for i in range(100):
                row, layer, pair = RING["locate"](16 * band + p, i)
                y, x = pairs[pair]
                assert not row
                assert (last != layer) == opening[i]
                last = layer
                for sign in (-1, 1):
                    addresses.add((band, layer, sign * (1 + y), x))
    assert len(addresses) == 9600 and len(addresses) * BANK == CAPACITY


def test_bandwidth_reservations() -> None:
    # 64 B writes per port. 32 pages at 128 B/ns each, or a pair
    # of 64-page streams with 32 paths per stream, 64 B per path per ns.
    assert 48 * 64 + max(26 * 128, 2 * 32 * 64) + 3072 == 10240
    assert 4 * 512 + 3 * 256 <= 3072
    # All 128 rows and columns of either buffer need just one access
    # per bank during a single read or write.
    for i in range(128):
        assert len({(i + j) % 128 for j in range(128)}) == 128
    assert 8 + 128 + math.ceil(70 / 2) <= CASE().tick
    assert 128 * 128 * 7 <= 2 * 480 * 128
    assert math.ceil(2 * 128 * 128 / 240) + 40 <= CASE().tick
    assert 32 * 2048 * (2 + 4) == 128 * 3072
    # A QKV or gated wave with double-buffered FP32 output.
    assert 26 * 32 * 64 * 4 * 2 == 104 * 4096
    # A head wave can always split into two whole byte streams.
    head = RING["packets"](CASE(), True)
    waves = [x.pages for x in head if x.tail]
    assert len(waves) == 20 and sum(waves) == 501
    assert 2 * max(waves) * 32 * 64 * 2 == 52 * 4096


def test_slot_reuse() -> None:
    # Reconstruct each packet's issue time from the returned write trace.
    c = CASE()
    phases = {1430 * i % 100 for i in range(80)}
    assert len(phases) == 10
    for head, phase in [*((False, p) for p in phases), (True, 114400 % 100)]:
        steps = RING["packets"](c, head)
        total, writes, free = RING["stream"](c, phase, steps)
        assert len(writes) == len(free) == (1336 if head else 1430)
        page = clock = visits = 0
        for req in steps:
            first = page // 48
            page += req.pages
            last = (page - 1) // 48
            clock = max(clock, writes[last] + 66)
            assert req.pages * 4096 <= req.duration * 4096
            for s in range(first, last + 1):
                assert writes[s] + 66 <= clock and clock + req.duration <= free[s]
            clock += req.duration + req.tail
            if req.reduce:
                visits += 31
                end_refresh = clock - c.reduce() + 31 * c.refresh
                if last + 1 < len(writes):
                    assert writes[last + 1] >= end_refresh + c.act
                else:
                    assert total >= end_refresh
        assert visits == (0 if head else 62)
        assert clock == total and page == (64128 if head else 68630)
        for s, start in enumerate(writes):
            stripe = phase + s
            current = RING["locate"](0, stripe)
            opening = s == 0 or current[:2] != RING["locate"](0, stripe - 1)[:2]
            issue = start - (100 if opening else 0)
            if s >= c.slots:
                assert issue >= free[s - c.slots] + 2
            if s:
                assert start >= writes[s - 1] + 64
                assert issue >= writes[s - 1] + 24


def test_refresh_coverage() -> None:
    # 31 visits on all ports in parallel at every O and down reduction.
    groups = {(row, plane, half) for row in range(1240) for plane in range(4) for half in range(2)}
    for exchange in range(2 * 80 * 2):
        for slot in range(31):
            row, lane = divmod(exchange * 31 + slot, 8)
            groups.remove((row, lane % 4, lane // 4))
    assert not groups and 3 * 10 < 32


def test_timing_limits() -> None:
    time = RING["replay"]
    assert CASE().exchange(131072) == 769
    assert CASE().reduce() == 4678
    assert time() == pytest.approx(9.876172, abs=5e-7)
    assert time(CASE(lookahead=0)) > 10
    assert time(CASE(lookahead=24)) < 10
    assert time(CASE(slots=8)) < 10
    assert time(CASE(act=110, refresh=110)) < 10
    assert time(CASE(slices=3)) > 10


def test_bonded_cost_and_area() -> None:
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    assert book.stacked_layers(m) == pytest.approx((4, CAPACITY // 4))
    assert book.bonded_sites(AREA) == 859
    assert book.area_mm2(m) == pytest.approx(
        dict(
            fixed=15.082552,
            compute=1.375 * 26,
            links=3.66,
            memory_interface=15,
            sram=0.274 * 5.767168,
        )
    )
    seal = AREA - 8.388**2
    assert book.fixed_mm2 == pytest.approx(14.275 + seal)
    assert 70.26 < sum(book.area_mm2(m).values()) - seal < 8.388**2
    assert book.static_w == math.ceil(100 * (AREA * 55 / 400 + 0.73 + 3 * 0.38 + 1.5 * 0.48)) / 100
    assert book.breakdown(m)["area_mm2"] == pytest.approx(AREA)
    bill = RING["bill"]
    assert book.cost(m) == pytest.approx(bill(AREA)[1], abs=1e-8)
    assert book.cost(m) < bill(8.112**2, 5)[1] < bill(9.012**2, 4)[1]
    assert bill(AREA, independent=True)[1] < bill(9.012**2, 4, independent=True)[1]


def test_independent_cost_controls() -> None:
    side = RING["enclosure"]
    assert side() == 8436
    assert side(gain=1.25) < side(gain=1.20) < side(fraction=1)
    assert (side(extra_logic=6.60) - 48) ** 2 >= (70.265204032 + 6.60) * 1e6
    for s, expected in [(side(gain=1.20), 309.17), (side(pitch=4), 289.19)]:
        assert RING["bill"]((s / 1000) ** 2)[1] == pytest.approx(expected, abs=0.005)
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    power = 12.38 + 0.204 * 212.992 + 0.008 * (0.77 * 2832 + 0.219 * 10240 + 1.67 * 242.4)
    assert book.breakdown(m)["power_w"] == pytest.approx(power)
    assert 25 + 0.60 * power < 85 < 30 + 0.60 * power


def test_streets_and_edge_clearance() -> None:
    # Center four square sites on the axes. Check each corner of every
    # site, including half a street on each edge. No fractional sites.
    pitch = 8436 + 80
    assert 3 * pitch < 26000
    rows = RING["wafer_rows"]()
    assert len(rows) == 17 and 34 * pitch <= 294000 < 36 * pitch
    for y, width in enumerate(rows):
        assert width % 2 == 0
        for x in range(-18, 18):
            radii = [math.hypot(i * pitch, j * pitch) for i in (x, x + 1) for j in (y, y + 1)]
            assert (max(radii) <= 147000) == (-width // 2 <= x < width // 2)
    assert 2 * sum(rows) == 872
    book = load_silicon(PRICE)
    assert book.bonded_edge_loss_mm == 3 and book.bonded_scribe_mm == 0.08
    assert book.dies_per_wafer(AREA) >= book.bonded_sites(AREA) == 859
    assert book.bonded_sites(AREA) < 2 * sum(rows)


def test_single_stack_screen() -> None:
    # One interval per die and one more per interface. No early exits.
    rate = (3.82 / 100) * (321943 / 218056)
    seconds = 6 * AREA / 50
    total = seconds * (1 + 4 + 4) * rate
    fee = RING["screen"](AREA)
    assert fee - 0.01 < total <= fee == 4.34
    book = load_silicon(PRICE)
    assert book.wafer_bonded and book.wafer_bonded["test_price"] == fee
    pages = CAPACITY // (4 * 4096)
    assert pages == 48 * 25 * 1240
    # Keep an access intact at each refresh boundary, including the
    # last partial block. All ports can refresh together.
    sweep = RING["sweep_ns"]
    block = 15_000_000 // 164
    assert (block * 164 + 992000) < 16_000_000
    assert sweep(block) == block * 164 + 992000
    assert sweep(block + 1) - sweep(block) == 164 + 992000
    assert sweep(pages * 20) == 5_204_032_000 < seconds * 1e9
    assert sweep(2 * 2 * 1024 * 48) == 35_219_712 < seconds * 1e9


def test_cost_reverses_under_flat_test_price() -> None:
    # Same edge clearance, width, yield and currency on both sides.
    price = RING["bill"]
    other = 11.568**2
    assert RING["screen"](other) == 8.16
    assert price(AREA)[1] == pytest.approx(282.47, abs=0.005)
    assert price(other, stacks=2)[1] == pytest.approx(301.95, abs=0.005)
    assert price(other, stacks=2, edge=5, test=10)[1] == pytest.approx(315.93, abs=0.005)
    assert price(8.388**2, street=0.20, edge=5, test=10) == (820, pytest.approx(326.34, abs=0.005))
    assert price(AREA, street=0.20, edge=5, test=10) == (811, pytest.approx(329.77, abs=0.005))
    assert price(AREA, edge=5, test=10) == (835, pytest.approx(322.15, abs=0.005))
    assert price(AREA, test=10)[1] == pytest.approx(314.95, abs=0.005)
    for flat in [5, 7.20, 7.21, 10, 15]:
        assert (price(AREA, test=flat)[1] < price(other, stacks=2, test=flat)[1]) == (flat <= 7.20)
    for handling in [0, 5, 7.63, 7.64, 10]:
        ring = price(AREA, test=RING["screen"](AREA) + handling)[1]
        two = price(other, stacks=2, test=RING["screen"](other) + handling)[1]
        assert (ring < two) == (handling <= 7.63)
    assert price(AREA, edge=5, test=8.68)[1] < price(other, stacks=2, edge=5, test=16.32)[1]
    for planes in (2, 3, 5):
        # Even without pad fields, that much active silicon is necessary.
        side = math.sqrt(max(70.265204032, 67.897134634 * 4 / planes)) + 0.048
        assert price(side**2, planes)[1] > price(AREA)[1]


def test_grid() -> None:
    grid = json.loads((HERE / "grid.json").read_bytes())
    assert grid["evaluated"] == len(grid["points"]) == 9
    assert len({tuple(row["values"]) for row in grid["points"]}) == 9
    assert grid["prices_sha256"] == hashlib.sha256(PRICE.read_bytes()).hexdigest()
    assert grid["grids"] == [[2, 4, 8], [p * 8.192e12 for p in range(24, 29)]]
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    valid = []
    for count, peak in itertools.product(*grid["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.bf16", peak)
        best = search(d)
        assert (best is None) == (count == 2)
        cost = book.cost(d)
        assert not book.excluded(d)
        for point in grid["points"]:
            if point["values"] == [count, peak]:
                assert point["cost"] == pytest.approx(cost)
                if best is None:
                    assert point["tpot_s"] is None
                else:
                    assert point["tpot_s"] == pytest.approx(best["step"]["tpot"], rel=1e-9)
        if best is not None and best["step"]["tpot"] <= 0.010:
            assert best["step"]["feasible"] and best["step"]["realisable_engine"]
            assert best["plan"]["tp"] == count
            valid.append((cost, count, peak))
    assert len(valid) == 8 and min(valid) == (book.cost(m), 4, PEAK)
    winner = grid["results"][0]["best"]
    assert any(p["values"] == winner["values"] for p in grid["points"])
    assert winner["values"] == [4, PEAK] and winner["cost"] == pytest.approx(book.cost(m))


def test_engine_limits() -> None:
    m = machine.load(HERE / "machine.yaml").data
    best = search(m)
    assert best and best["step"]["capacity_used"] == {"scratch": 0, "stacked_dram": 5617216 * 4096}
    assert best["step"]["tpot"] == pytest.approx(0.00992884337, abs=1e-10)
    assert search(m, 4212) and not search(m, 4213)
    for key, value in [("level.card.bytes_per_s", 172.8e9), ("peak.bf16", PEAK * 0.99)]:
        slow = search(sizing.vary(m, key, value))
        assert slow and slow["step"]["tpot"] > 0.010


def test_two_directions() -> None:
    # Track the senders included in each chunk. A staged update prevents a
    # single hop from forwarding a message twice around the square.
    for direction in (-1, 1):
        chunks = [[{i} for _ in range(4)] for i in range(4)]
        for t in range(6):
            tx = [(i, (i - t * direction) % 4) for i in range(4)]
            packets = [chunks[i][k].copy() for i, k in tx]
            for (i, k), packet in zip(tx, packets, strict=True):
                dest = chunks[(i + direction) % 4][k]
                if t < 3:
                    assert not packet.intersection(dest)
                else:
                    assert packet == set(range(4))
                dest.update(packet)
        assert all(q == set(range(4)) for card in chunks for q in card)


def test_current_token_first() -> None:
    # Start with one score and value per request/head. Check the update
    # against a direct softmax, also when the max changes by a large amount.
    scores = [800.0 * math.sin(i / 70) for i in range(4097)]
    values = [math.cos(0.7 * i) for i in range(4097)]
    high, den, num = scores[-1], 1.0, values[-1]
    for start in range(0, 4096, 128):
        block = scores[start : start + 128]
        nxt = max(high, *block)
        remap = math.exp(high - nxt)
        weights = [math.exp(x - nxt) for x in block]
        den = den * remap + sum(weights)
        num = num * remap + sum(w * values[start + i] for i, w in enumerate(weights))
        high = nxt
    top = max(scores)
    ref = [math.exp(x - top) for x in scores]
    direct = sum(a * b for a, b in zip(ref, values, strict=True)) / sum(ref)
    assert num / den == pytest.approx(direct, abs=1e-12)
