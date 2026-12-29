"""Timing, placement and cost audit of the TP4 card. Integer ns, pages of 4 KiB."""

from __future__ import annotations

from functools import lru_cache
from math import ceil, floor, pi, sqrt
from typing import NamedTuple

PORTS = 32
ACTIVE = 8076  # um inside the seal
SIDE = ACTIVE + 2 * 24
ROWS = 1290
LINE = 144  # two groups of 18 bank pairs per plane, four planes
GROUPS = ROWS * 8
AREA = (SIDE / 1000) ** 2
DENSITY = 0.59  # projected Gb per mm2 of the full DRAM die


def locate(port: int, stripe: int) -> tuple[int, int, int, int, int]:
    """Physical row, plane, band, distance in bank rows and bank column."""
    band, offset = divmod(port, 16)
    row, stripe = divmod(stripe, LINE)
    group, within = divmod(stripe, 18)
    half, plane = divmod(group, 4)
    distance, column = divmod(18 * half + within, 4)
    return row, plane, band, distance, 4 * offset + column


# One interval for logic. Two per plane spread across the array ports.
# The separate line tests use one hundredth of an interval per bond.
ARRAY = 44 * 4 * 36 * ROWS
LINKS = 2 * 1024 * 2 * 4 * PORTS + 16
BLOCK = 65536


def screen(area: float, intervals: float = 1 + 8 / PORTS + 4 / 100) -> float:
    """Tester time billed per diced stack before yield. Round up to cents."""
    return ceil(100 * (0.0382 * 321.943 / 218.056) * (6 * area / 50) * intervals) / 100


def sweep_ns(operations: int, slot: int = 200, refresh: int = 100) -> int:
    """Full refresh after each block, including the last partial one."""
    return operations * slot + ceil(operations / BLOCK) * GROUPS * refresh


def enclosure(
    *, density: float = DENSITY, fraction: float = 0.83, logic: float = 0.0, pitch: int = 3
) -> int:
    """Side in um without reducing the nominal field, bank or guard dimensions.

    Keep two bands. Repack 288 groups per field without splitting a group.
    Search bank width in 0.1 um steps from 126.18, height rounded up
    to 0.1 um, aspect ratio at most 2:1. Rewiring is not priced here.
    """
    area = ROWS * 2048 * 8 * fraction * 1e6 / (density * 2**30)
    min_logic = 14.275 + 0.16 + 26 * 1.375 + 3.66 + 10 + 0.274 * 4.718592
    # Keep both dimensions of the field coupled. Increasing the
    # number of groups across can make the field shallower.
    fields = set()
    for across in range(1, 289):
        width = 16 * max(504, (13 * across + 2) * pitch) + 12
        depth = max(78, (ceil(288 / across) + 2) * pitch)
        if not any(x <= width and y <= depth for x, y in fields):
            fields.add((width, depth))
    sides = []
    for w in range(12618, 100 * ceil(sqrt(2 * area)) + 1, 10):
        h = max(2198, ceil(area * 1000 / w))
        if max(w, 10 * h) <= min(2 * w, 20 * h):
            sides.extend(
                max(64 * w + 48, 100 * x, 360 * h + 200 * (y + 2) + 320) for x, y in fields
            )
    return max(ACTIVE, ceil(min(sides) / 100), ceil(1000 * sqrt(min_logic + logic))) + 48


def wafer_rows() -> list[int]:
    """Count whole pitch squares inside 147 mm on a grid straddling both axes."""
    pitch = SIDE + 80
    n = 147000 // pitch
    # The farthest corner from the center is at (x*pitch, y*pitch).
    return [
        2 * sum((x * x + y * y) * pitch**2 <= 147000**2 for x in range(1, n + 1))
        for y in range(1, n + 1)
    ]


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
    charge = screen(area) if test is None else test
    return sites, stacks * ((gross + charge) / good + 0.025253 * area)


class Design(NamedTuple):
    slots: int = 16
    act: int = 100
    transfer: int = 32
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
    """Two visits per plane, 18 pages each."""
    return [i == 0 or (start + i) % 18 == 0 for i in range(count)]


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
            next_issue = writes[-1] + c.transfer if writes else 0
            if resume or rows[s]:
                # No overlap. ACT waits for the previous transfer, any
                # intervening refresh, and a free destination in SRAM.
                writes.append(max(resume, credit, next_issue) + c.act)
                resume = 0
            else:
                writes.append(max(credit, next_issue))
        done = max(now, writes[last] + c.transfer + 2) + req.duration
        for s in range(first, last + 1):
            free[s] = done
        now = done + req.tail
        if req.reduce:
            resume = now - c.reduce() + 33 * c.refresh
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
    scales = openings(171_600 + 2004, 2)
    ns += sum(scales) * c.act + 2 * c.transfer + 2  # both tables and final norm
    ns += 32 * (c.act + c.transfer) + c.reduce() + 128  # input lookup and distribution
    for i in range(80):
        ns += elapsed(2145 * i % LINE) + c.act + c.transfer  # separate, masked append
    return (ns + stream(c, 171_600 % LINE, packets(c, True))[0]) / 1e6


if __name__ == "__main__":
    for label, case in [
        ("nominal", Design()),
        ("0.8 Gb/s", Design(transfer=40)),
        ("41 ns", Design(transfer=41)),
        ("150 ns refresh", Design(refresh=150)),
        ("110 ns both", Design(act=110, refresh=110)),
        ("three slices", Design(slices=3)),
        ("85% payload", Design(payload=0.85)),
        ("1.95 GHz", Design(ghz=1.95)),
        ("eight slots", Design(slots=8)),
    ]:
        print(f"{label:16} {replay(case):.6f} ms")
    print("Sites per half-wafer row", wafer_rows(), "total", 2 * sum(wafer_rows()))
    for title, ops in [("arrays", ARRAY), ("lines", LINKS)]:
        print(f"{title} {ops} slots {ceil(ops / BLOCK)} sweeps {sweep_ns(ops) / 1e9:.6f} s")
    for stacks, depth, side in [(4, 4, SIDE), (8, 3, 6672), (4, 4, 8436), (4, 4, 8144)]:
        a = (side / 1000) ** 2
        print(f"TP{stacks}, {depth} planes, {side} um side")
        tests = [
            ("before test", 0),
            ("serial", screen(a, 1 + 2 * depth)),
            ("flat", 10),
            ("three blocks", screen(a, 3)),
            ("eight ports", screen(a, 1 + 2 * depth / 8 + depth / 100)),
            ("all ports", screen(a, 1 + 2 * depth / (8 * depth) + depth / 100)),
        ]
        for label, fee in tests:
            for independent, lost in ((False, 3), (False, 5), (True, 3)):
                sites, usd = bill(
                    a, depth, stacks=stacks, edge=lost, independent=independent, test=fee
                )
                print(
                    f"  {label:13} {fee:.2f} edge {lost} sites {sites} "
                    f"independent {independent!s:5} USD {usd:.2f}"
                )
    for label, side in [
        ("nominal", enclosure()),
        ("previous density", enclosure(density=16 * 1.3 / 37.47)),
        ("full die", enclosure(fraction=1)),
        ("4 um pitch", enclosure(pitch=4)),
        ("prior controllers", enclosure(logic=5)),
        ("controllers at 2x", enclosure(logic=10)),
        ("10% MAC tax", enclosure(logic=3.575)),
        ("extra network", enclosure(logic=6.6)),
    ]:
        print(f"{label:18} {side} um, USD {bill((side / 1000) ** 2)[1]:.2f}")
