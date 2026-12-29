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
AREA = 8.124**2
BANK = 1290 * 2048
CAPACITY = 9216 * BANK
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
    assert 2 * (2 * 9 * 21980 + 7800 + 200) + 320 == 807600
    assert 64 * 12618 + 48 == 807600
    assert 8 * BANK * 0.83e6 / (0.59 * 2**30) <= 126.18 * 219.8
    assert 16 * 504 + 12 == 8076
    assert 504 // 3 - 2 >= 13 * 12 and 78 // 3 - 2 == 24
    assert 12 * 24 == 288 and 288 * 4 == 1024 + 128
    # Two data edges and one control edge. Slices use 27 pads each.
    pads: set[tuple[int, int]] = set()
    for edge, slices in enumerate([4, 4, 1]):
        for j in range(slices * 27 + 12):
            a, b = 1560 + (j // 3) * 130, 130 + j % 3 * 130
            point = [(a, b), (b, a), (a, 8060 - b)][edge]
            assert point not in pads and all(130 <= v <= 8076 - 130 for v in point)
            pads.add(point)
    assert len(pads) == 279
    assert (19 * 9 + 4 * 3) * 0.02 == 3.66


def test_placement() -> None:
    # Rebuild addresses in physical order. The lower and upper bank share a port.
    addresses = set()
    lengths = []
    for port, stripe in itertools.product(range(32), range(144)):
        row, plane, band, y, x = RING["locate"](port, stripe)
        assert row == 0 and 16 * band + x // 4 == port
        assert 0 <= band < 2 and 0 <= y < 9 and 0 <= x < 64 and 0 <= plane < 4
        pair = 4 * y + x % 4
        assert 18 * plane + 72 * (pair // 18) + pair % 18 == stripe
        assert RING["locate"](port, stripe + 1289 * 144) == (1289, plane, band, y, x)
        lengths.append(
            abs((x + 0.5) * 126.18 + 0.24 - (6 + 504 * (x // 4 + 0.5))) + 40 + (y + 0.5) * 219.8
        )
        for sign in (-1, 1):
            addresses.add((band, plane, sign * (y + 1), x))
    assert len(addresses) == 9216 and len(addresses) * BANK == CAPACITY
    assert max(lengths) == pytest.approx(2102.97)


def test_page_budget_and_bandwidth() -> None:
    dense = (8192 * (2560 + 14336 + 2048 + 7168)) // 4096
    kv = 32 * 2 * 2 * 4096 * 128 // 4096
    scales = dense * 4096 // (128 * 128) * 4 + 2 * 8192 * 2 + 32 * 2 * 2 * 4
    assert (dense, kv, scales) == (52224, 16384, 85504)
    assert math.ceil((dense + kv + math.ceil(scales / 4096)) / 32) == 2145
    table = 32064 * 8192 // 4096
    assert table == 2004 * 32
    stripes = (1290 * 95 // 100) * 144
    assert stripes == 80 * 2145 + 2 * 2004 + 2 + 80 * 9 + 70
    assert stripes * 32 * 4096 <= CAPACITY * 95 // 100
    # The FP8 engine charges one byte per norm coefficient. The layout
    # above budgets two and additionally holds scales, padding and writes.
    engine_norm_pages = 2 * 8192 // 4096
    assert 80 * (dense + kv + engine_norm_pages) + 2 * table == 5617216
    for start in range(144):
        rows = RING["openings"](start, 2145)
        assert rows[0] and sum(rows) <= 121
        assert 2145 * 4096 / (2145 * 32 + (2 + sum(rows)) * 100) >= 108
    fifo, persistent = 16 * 32, 4 + 16 + 36
    transient = max(
        256 + 112 + 104 + 22,
        128 + 32 + 64 + 32 + 16 + 32 + 2 + 22,
        3 * 128 + 64 + 22,
        128 + 104 + 52,
    )
    assert fifo + persistent + transient == 1062 <= 4718592 * 95 // (100 * 4096)


def test_bandwidth_reservations() -> None:
    # 128 B/ns per port. Read a dense wave, or a pair
    # of 64-page streams with 32 paths per stream, 64 B per path per ns.
    assert 32 * 128 + max(26 * 128, 2 * 32 * 64) + 3072 == 11264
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
    # Reconstruct every issue time without calling the producer's opening rule.
    c = CASE()
    phases = {2145 * i % 144 for i in range(80)}
    assert len(phases) == 48
    for head, phase in [*((False, p) for p in phases), (True, 171600 % 144)]:
        steps = RING["packets"](c, head)
        total, writes, free = RING["stream"](c, phase, steps)
        assert len(writes) == len(free) == (2004 if head else 2145)
        page = clock = visits = 0
        restarts = {0: 0}
        last_use = [0] * len(writes)
        for req in steps:
            first = page // 32
            page += req.pages
            last = (page - 1) // 32
            clock = max(clock, writes[last] + 34)
            assert req.pages * 4096 <= req.duration * 4096
            for s in range(first, last + 1):
                assert writes[s] + 34 <= clock and clock + req.duration <= free[s]
                last_use[s] = clock + req.duration
            clock += req.duration + req.tail
            if req.reduce:
                visits += 33
                end_refresh = clock - c.reduce() + 33 * c.refresh
                if last + 1 < len(writes):
                    restarts[last + 1] = end_refresh
                    assert writes[last + 1] >= end_refresh + c.act
                else:
                    assert total >= end_refresh
        assert visits == (0 if head else 66)
        assert last_use == free
        assert clock == total and page == (64128 if head else 68630)
        for s, start in enumerate(writes):
            stripe = phase + s
            current = RING["locate"](0, stripe)
            cold = s in restarts or current[:2] != RING["locate"](0, stripe - 1)[:2]
            previous = writes[s - 1] + 32 if s else 0
            credit = last_use[s - 16] + 2 if s >= 16 else 0
            assert start == max(previous, credit, restarts.get(s, 0)) + (100 if cold else 0)


def test_refresh_coverage() -> None:
    # Keep the counter running through wraparound. Every window of two steps
    # covers all half-rows, including the spares. One more step bounds skew.
    groups = {(row, plane, half) for row in range(1290) for plane in range(4) for half in range(2)}
    for initial in (0, 1234, len(groups) - 1):
        seen = set()
        for exchange in range(2 * 80 * 2):
            for slot in range(33):
                row, lane = divmod((initial + exchange * 33 + slot) % len(groups), 8)
                seen.add((row, lane % 4, lane // 4))
        assert seen == groups and 3 * 10 < 32


def test_timing_limits() -> None:
    time = RING["replay"]
    assert CASE().exchange(131072) == 769
    assert CASE().reduce() == 4678
    assert time() == pytest.approx(9.461324, abs=5e-7)
    assert time(CASE(transfer=40)) == pytest.approx(9.881842, abs=5e-7)
    assert time(CASE(transfer=41)) > 10
    assert time(CASE(slots=8)) < 10
    assert time(CASE(act=110, refresh=110)) < 10
    assert time(CASE(slices=3)) < 10


def test_bonded_cost_and_area() -> None:
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    assert book.stacked_layers(m) == pytest.approx((4, CAPACITY // 4))
    assert book.bonded_sites(AREA) == 929
    assert book.area_mm2(m) == pytest.approx(
        dict(
            fixed=15.2126,
            compute=1.375 * 26,
            links=3.66,
            memory_interface=10,
            sram=0.274 * 4.718592,
        )
    )
    seal = AREA - 8.076**2
    assert book.fixed_mm2 == pytest.approx(14.275 + seal + 0.16)
    assert 65.13 < sum(book.area_mm2(m).values()) - seal < 8.076**2
    idle = math.ceil(100 * (AREA * 55 / 400 + 0.73 + 3 * 0.38 + 1.5 * 0.48)) / 100
    assert idle == 11.67 <= book.static_w == 11.71
    breakdown = book.breakdown(m)
    assert breakdown["area_mm2"] == pytest.approx(AREA)
    assert book.cost(m) == pytest.approx(RING["bill"](AREA)[1], abs=1e-8)
    assert breakdown["power_w"] == pytest.approx(99.42232)
    raw = breakdown["power_w"] + 8 * (4096 * 0.88 - 3456 * 0.77) / 1000
    alt_compute = breakdown["power_w"] + ((0.210 + 0.380) / 2 - 0.204) * PEAK / 1e12
    assert raw < 108.33 < alt_compute
    assert 25 + 0.60 * breakdown["power_w"] < 85 < 25 + 0.60 * raw


def test_independent_cost_controls() -> None:
    side = RING["enclosure"]
    assert side() == 8124
    assert side(density=16 * 1.3 / 37.47) == 8368
    assert side(fraction=1) == 8899
    assert side(pitch=4) == 8240
    assert side(logic=5) == 8423
    assert side(logic=10) == 8717
    assert side(logic=35.75 * 0.10) == 8338
    assert side(logic=6.60) == 8518


def test_streets_and_edge_clearance() -> None:
    pitch = 8124 + 80
    assert 3 * pitch < 26000 and 4 * pitch < 33000
    rows = RING["wafer_rows"]()
    assert len(rows) == 17 and 34 * pitch <= 294000 < 36 * pitch
    for y, width in enumerate(rows):
        assert width % 2 == 0
        for x in range(-18, 18):
            radii = [math.hypot(i * pitch, j * pitch) for i in (x, x + 1) for j in (y, y + 1)]
            assert (max(radii) <= 147000) == (-width // 2 <= x < width // 2)
    assert 2 * sum(rows) == 936
    book = load_silicon(PRICE)
    assert book.bonded_edge_loss_mm == 3 and book.bonded_scribe_mm == 0.08
    assert book.dies_per_wafer(AREA) >= book.bonded_sites(AREA) == 929
    assert book.bonded_sites(AREA) < 2 * sum(rows)


def test_parallel_screen() -> None:
    # Eight ports per plane, four in each band. Every port visits each
    # plane once per sweep over the four rotations, including spare rows.
    ports = range(32)
    for r in range(4):
        for plane in range(4):
            group = [p for p in ports if (r + p) % 4 == plane]
            assert [p // 16 for p in group] == [0] * 4 + [1] * 4
    pages = CAPACITY // 4096
    assert pages == 32 * 4 * 36 * 1290
    assert RING["ARRAY"] * 32 == (4 * 10 + 4) * pages
    assert RING["LINKS"] == 4 * (32 * 1024 * 4 + 4)
    interval = 6e9 * AREA / 50
    for ops, sweeps, budget in [(8173440, 125, interval / 4), (524304, 9, interval * 0.04)]:
        for slot in (200, 226, 227):
            elapsed = 0
            for start in range(0, ops, 65536):
                block = min(65536, ops - start) * slot + 100 * 8 * 1290
                assert block < 32_000_000
                elapsed += block
            assert elapsed == ops * slot + sweeps * 1032000
            assert elapsed == RING["sweep_ns"](ops, slot)
            assert (elapsed < budget) == (slot < 227 or ops == 524304)
    assert RING["screen"](AREA) == math.ceil(129 * (6 * AREA / 50) * 0.0382 * 321943 / 218056) / 100
    assert RING["screen"](AREA) == 0.58


def test_signatures() -> None:
    # All lines toggle and no pair sees the same sequence. Thus a
    # wired-AND or wired-OR of any differing pair changes a sample.
    signatures = {i | ((i ^ 0xFFFF) << 16) for i in range(32 * 1024)}
    assert len(signatures) == 32768 and all(v.bit_count() == 16 for v in signatures)
    # Highest coordinate must fit even with all 16 words in a beat.
    assert 46440 * 32 * 4 * 32 * 16 < 2**32


def test_same_contract() -> None:
    # Costs at the two published geometries. All prices include cents
    # rounded up on a per-stack test before applying yield.
    for stacks, depth, side, targets in [
        (4, 4, 8.124, (236.16, 259.09, 293.06, 243.84, 241.39, 239.46)),
        (8, 3, 6.672, (237.24, 259.24, 341.49, 246.73, 242.87, 241.30)),
        (4, 4, 8.436, (257.56, 282.47, 314.95, 265.88, 263.24, 261.17)),
    ]:
        area = side**2
        serial = RING["screen"](area, 1 + 2 * depth)
        three = RING["screen"](area, 3)
        eight = RING["screen"](area, 1 + depth / 4 + 0.01 * depth)
        full = RING["screen"](area, 1.25 + 0.01 * depth)
        for fee, target in zip((0, serial, 10, three, eight, full), targets, strict=True):
            _, total = RING["bill"](area, depth, stacks=stacks, test=fee)
            assert round(total, 2) == target


def test_plane_yield_can_reverse_the_result() -> None:
    for independent in (False, True):
        _, ring = RING["bill"](AREA, independent=independent)
        test = RING["screen"](6.672**2, 1 + 6 / 8 + 0.03)
        _, tp8 = RING["bill"](6.672**2, 3, stacks=8, test=test, independent=independent)
        assert (ring > tp8) == independent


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
    assert search(m, 4189) and not search(m, 4190)
    # Two ways the estimates disagree. At 41 ns the bulk engine still
    # passes, but the finite FIFO schedule no longer meets the target.
    for transfer, rate in [(32, 108), (40, 89), (41, 87)]:
        assert 2145 * 4096 // (2145 * transfer + 123 * 100) == rate
        slower = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 32 * rate * 1e9)
        result = search(slower)
        assert result and result["step"]["tpot"] < 0.010
        assert (RING["replay"](CASE(transfer=transfer)) < 10) == (transfer != 41)

    # Cutting a slice or lowering the clock can invalidate the bulk
    # result even when the packet schedule still fits.
    for key, value, design in [
        ("level.card.bytes_per_s", 172.8e9, CASE(slices=3)),
        ("peak.bf16", PEAK * 0.99, CASE(ghz=1.98)),
        ("peak.bf16", PEAK * 0.975, CASE(ghz=1.95)),
    ]:
        slow = search(sizing.vary(m, key, value))
        assert slow and slow["step"]["tpot"] > 0.010
        assert RING["replay"](design) < 10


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
