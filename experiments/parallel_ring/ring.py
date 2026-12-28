"""Timing and placement audit for the TP4 parallel ring. Integer ns and 4 KiB pages."""

from __future__ import annotations

from functools import lru_cache
from math import ceil, floor, pi, sqrt
from typing import NamedTuple

PORTS = 48
ACTIVE = 8388  # um inside the seal
SIDE = ACTIVE + 2 * 24
LINE = 100  # 25 pairs on each of four planes
ROWS = 1178  # of 1240, with 5% held back


def screen(area: float, planes: int = 4) -> float:
    """One post-bond screen, charged before yield. Round up once to cents."""
    seconds = 6 * area / 50
    rate = 0.0382 * 321.943 / 218.056
    return ceil(100 * seconds * rate * (1 + planes + planes)) / 100


def wafer_rows() -> list[int]:
    """Count whole pitch squares inside 147 mm on a grid straddling both axes."""
    pitch = SIDE + 80
    n = 147000 // pitch
    # The farthest corner from the center is at (x*pitch, y*pitch).
    return [
        2 * sum((x * x + y * y) * pitch**2 <= 147000**2 for x in range(1, n + 1))
        for y in range(1, n + 1)
    ]


def sweep_ns(operations: int) -> int:
    """One port at a time. Alternate at most 15 ms of work and a full refresh."""
    access = 100 + 64
    per_block = 15_000_000 // access
    return operations * access + ceil(operations / per_block) * 1240 * 4 * 2 * 100


def bill(
    area: float,
    planes: int = 4,
    *,
    independent: bool = False,
    stacks: int = 4,
    street: float = 0.08,
    edge: float = 3,
    test: float | None = None,
) -> tuple[int, float]:
    """Reconstruct the stock bill and allow one-factor controls."""
    r = (150 - edge) / (sqrt(area) + street)
    sites = floor(pi * (r * r - sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    memory = 0.975 * (1 + 0.08 * area / 1000) ** -10
    good = logic * memory ** (planes if independent else 1) * 0.95**planes * 0.99
    gross = (9500 + (5992 + 1000) * planes) / sites
    charge = screen(area, planes) if test is None else test
    return sites, stacks * ((gross + charge) / good + 0.025253 * area)


def columns(row: int) -> list[int]:
    """Port owning each of the 50 mirrored bank pairs in one row of a band."""
    return [p for p in range(16) for _ in range(3 + (p // 2 == row))]


def locate(port: int, stripe: int) -> tuple[int, int, int]:
    """Return row, plane and pair index (numbered near to far)."""
    row, offset = divmod(stripe, LINE)
    plane, pair = divmod(offset, 13) if offset < 52 else divmod(offset - 52, 12)
    # The half with the extra pair opens first, irrespective of its distance.
    far = port % 16 >= 8
    if (offset < 52) == far:
        pair += 12 if far else 13
    return row, plane, pair


def enclosure(
    *, gain: float = 1.30, fraction: float = 0.83, extra_logic: float = 0, pitch: int = 3
) -> int:
    """Side in um, keeping all three bands, 50 columns and 288 via groups.

    Let the bank aspect ratio change within 2:1. Via groups can move
    between rows but their 13 sites stay together. Keep the original
    clearance at the edges and between successive bands.
    """
    bank = 37.47e6 * fraction * (1240 * 2048) / (2**31 * gain)
    logic = ceil(1000 * sqrt(70.265204032 + extra_logic))
    best = []
    for across in range(1, 289):
        width = 16 * (13 * across + 2) * pitch + 36
        lane = (ceil(288 / across) + 2) * pitch + 1
        for h in range(ceil(sqrt(bank / 2)), ceil(sqrt(2 * bank)) + 1):
            w = ceil(bank / h)
            if max(w, h) <= 2 * min(w, h):
                best.append(max(ACTIVE, logic, width, 50 * w, 3 * (16 * h + lane)))
    return min(best) + 2 * 24


class Design(NamedTuple):
    slots: int = 16
    act: int = 100
    lookahead: int = 40
    refresh: int = 100
    ghz: float = 2.0
    tick: int = 178
    slices: int = 4
    payload: float = 0.90
    hop: int = 200

    def exchange(self, size: int) -> int:
        """Both directions run in parallel. Each has its own transmitter and receiver."""
        return self.hop + ceil(ceil(size / 2) / (32 * self.slices * self.payload))

    def reduce(self) -> int:
        return 6 * self.exchange(32 * 8192 * 2 // 4) + 64


def openings(start: int, count: int) -> list[bool]:
    """One 13-pair and one 12-pair visit per plane."""
    return [i == 0 or (start + i) % LINE in (0, 13, 26, 39, 52, 64, 76, 88) for i in range(count)]


class Transfer(NamedTuple):
    pages: int
    duration: int  # exclusive SRAM read interval
    tail: int = 0  # further delay before the next packet can start
    reduce: bool = False


def projection(
    c: Design, k: int, tiles: list[int], drain: int, *, head: bool = False
) -> list[Transfer]:
    """One page per panel for each 64 consecutive input rows."""
    packets = []
    inject = ceil(64 / c.ghz)
    for width in tiles:
        end = 8 + ceil((31 + 63 + 8) / c.ghz)
        if head:
            end += 3 * c.exchange(width * 32 * 64 * 2)
        packets.extend([Transfer(width, inject)] * (k // 64 - 1))
        packets.append(Transfer(width, inject, end))
    packets[-1] = packets[-1]._replace(tail=packets[-1].tail + drain)
    return packets


def packets(c: Design, head: bool) -> list[Transfer]:
    if head:
        return projection(c, 8192, [26] + [25] * 19, 128, head=True)
    width = [26, 26, 26, 25, 25]
    stages = [Transfer(22, 32)]  # layer metadata at the front of the first stripe
    stages += projection(c, 8192, [20, 20], 160 + 320)  # rotary, seed with current KV
    tick = max(c.tick, 8 + ceil(256 / c.ghz) + ceil(70 / c.ghz))
    # K(i), V(i-2). Read, score, value product and online merge are
    # pipelined. The last merge takes another tick with no external read.
    for i in range(130):
        pages = 64 * (int(i < 128) + int(i >= 2))
        stages.append(Transfer(pages, tick, tick + 160 if i == 129 else 0))
    stages += projection(c, 2048, width, 128 + c.reduce())
    stages[-1] = stages[-1]._replace(reduce=True)
    stages += projection(c, 8192, [26] * 4 + [24] * 5, 160)
    stages += projection(c, 7168, width, 128 + c.reduce())
    stages[-1] = stages[-1]._replace(reduce=True)
    return stages


def stream(c: Design, phase: int, steps: list[Transfer]) -> tuple[int, list[int], list[int]]:
    """Return duration, write-start times and last use of each stripe.

    Advance the producer up to the last stripe needed by the next packet.
    Its earliest write depends only on the previous write and the previous
    occupant of the same slot. Both times are known at this point.
    """
    total = sum(x.pages for x in steps)
    rows = openings(phase, ceil(total / PORTS))
    resume = 0
    writes: list[int] = []
    free = [0] * len(rows)
    now = cursor = 0
    for req in steps:
        first = cursor // PORTS
        cursor += req.pages
        last = (cursor - 1) // PORTS
        if last - first >= c.slots:
            raise ValueError("one packet needs more stripe slots")
        for s in range(len(writes), last + 1):
            credit = free[s - c.slots] + 2 if s >= c.slots else 0
            next_issue = writes[-1] + 64 if writes else 0
            if resume or rows[s]:
                # ACT waits for a free slot and cannot precede the last
                # stripe of the previous group. Never overlap data.
                start = max(resume, credit, next_issue - c.lookahead)
                writes.append(max(next_issue, start + c.act))
                resume = 0
            else:
                writes.append(max(credit, next_issue))
        done = max(now, writes[last] + 64 + 2) + req.duration
        for s in range(first, last + 1):
            free[s] = done
        now = done + req.tail
        if req.reduce:
            resume = now - c.reduce() + 31 * c.refresh
    return max(now, resume), writes, free


def replay(c: Design | None = None) -> float:
    """Whole decode in ms. Keep the actual phase frequencies of all 80 layers."""
    if c is None:
        c = Design()
    layer = packets(c, False)

    @lru_cache(None)
    def elapsed(start: int) -> int:
        return stream(c, start, layer)[0]

    ns = 660_000 + 80 * 5_000
    scales = openings(114_400 + 1336, 3)
    ns += sum(scales) * c.act + 3 * 64 + 2  # both tables and final norm
    ns += 32 * (c.act + 64) + c.reduce() + 128  # input lookup and distribution
    for i in range(80):
        ns += elapsed(1430 * i % LINE) + c.act + 64  # separate, masked append
    return (ns + stream(c, 114_400 % LINE, packets(c, True))[0]) / 1e6


if __name__ == "__main__":
    for label, case in [
        ("nominal", Design()),
        ("no early ACT", Design(lookahead=0)),
        ("32 ns early", Design(lookahead=32)),
        ("24 ns early", Design(lookahead=24)),
        ("150 ns refresh", Design(refresh=150)),
        ("110 ns both", Design(act=110, refresh=110)),
        ("three slices", Design(slices=3)),
        ("85% payload", Design(payload=0.85)),
        ("1.95 GHz", Design(ghz=1.95)),
        ("eight slots", Design(slots=8)),
    ]:
        print(f"{label:16} {replay(case):.6f} ms")
    print("Complete sites by half-row", wafer_rows(), "total", 2 * sum(wafer_rows()))
    print(f"Two array passes {sweep_ns(20 * 48 * 25 * 1240) * 1e-9:.6f} s")
    print(f"Interface sweep {sweep_ns(48 * 2 * 1024 * 2) * 1e-9:.6f} s")
    print("Ring, changing one input per row")
    for side, street, edge, test in [
        (ACTIVE, 0.20, 5, 10.0),
        (SIDE, 0.20, 5, 10.0),
        (SIDE, 0.08, 5, 10.0),
        (SIDE, 0.08, 3, 10.0),
        (SIDE, 0.08, 3, screen((SIDE / 1000) ** 2)),
    ]:
        sites, usd = bill((side / 1000) ** 2, street=street, edge=edge, test=test)
        print(f"  {side} um, street {street}, edge {edge}, test {test:.2f}: {sites}, {usd:.2f}")
    for count, side in [(4, SIDE), (2, 11568)]:
        area = (side / 1000) ** 2
        fee = screen(area)
        print(f"{count} stacks, fee per stack USD {fee:.2f}")
        for price in [5.0, 10.0, 15.0, fee, fee * 2, fee + 5]:
            standard = bill(area, test=price, stacks=count)[1]
            wide = bill(area, test=price, stacks=count, edge=5)[1]
            print(f"  test {price:.2f}, 3 mm {standard:.2f}, 5 mm {wide:.2f}")
    for layers, side in [(4, 9012), (4, SIDE), (5, 8112)]:
        area = (side / 1000) ** 2
        sites, usd = bill(area, layers)
        alt = bill(area, layers, independent=True)[1]
        print(f"{layers} planes, {sites} sites, USD {usd:.2f}, independent DRAM USD {alt:.2f}")
    for label, side in [
        ("1.25x", enclosure(gain=1.25)),
        ("1.20x", enclosure(gain=1.20)),
        ("full die", enclosure(fraction=1)),
        ("4 um", enclosure(pitch=4)),
        ("2x SRAM", enclosure(extra_logic=1.580204032)),
        ("10% MAC tax", enclosure(extra_logic=3.575)),
        ("extra NoC", enclosure(extra_logic=6.6)),
    ]:
        print(f"{label:12} {side} um, USD {bill((side / 1000) ** 2)[1]:.2f}")
