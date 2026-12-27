"""Repack successive pairs of TP8 stacks, preserving each bus and both page halves."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

BASE = runpy.run_path(str(Path(__file__).with_name("replay.py")))
CHANNELS, ROWS, PAGES = BASE["CHANNELS"], BASE["ROWS"], BASE["PAGES"]
PAIRS = 78
# Old start, new start, number of bank pairs. Reuse four groups whole.
# The two 15-pair groups each send one pair to the last 14-pair group.
RUNS = (
    (0, 0, 12),
    (12, 26, 12),
    (24, 12, 14),
    (38, 76, 1),
    (39, 52, 12),
    (51, 64, 12),
    (63, 38, 14),
    (77, 77, 1),
)
FOLD = tuple(dst + i for _, dst, size in RUNS for i in range(size))
BACK = tuple(FOLD.index(i) for i in range(PAIRS))
# Control: transpose the plane and the pair column within each bank row.
TRANSPOSE = tuple(26 * (i % 3) + 2 * ((i % 39) // 3) + i // 39 for i in range(PAIRS))


def locate(page: int) -> tuple[int, int, int, int]:
    """Page p in the second shard has index PAGES + p on this device."""
    shard, local = divmod(page, PAGES)
    channel, plane, even, row = BASE["decode"](local)
    z, pair = divmod(FOLD[39 * plane + even // 2], 26)
    return CHANNELS * shard + channel, z, 2 * pair, row


def inverse(channel: int, plane: int, bank: int, row: int) -> int:
    shard, c = divmod(channel, CHANNELS)
    z, pair = divmod(BACK[26 * plane + bank // 2], 39)
    return shard * PAGES + BASE["encode"](c, z, 2 * pair, row)


def check_pages() -> None:
    assert [src + i for src, _, size in RUNS for i in range(size)] == list(range(PAIRS))
    for page in range(2 * PAGES):
        c, z, b, r = locate(page)
        assert 0 <= c < 60 and 0 <= z < 3 and 0 <= r < 1280
        assert 0 <= b < 52 and b % 2 == 0
        assert inverse(c, z, b, r) == inverse(c, z, b + 1, r) == page


def before(pair: int) -> int:
    return 3 * (pair // 39) + min(2, pair % 39 // 12)


def after(pair: int) -> int:
    return 2 * (pair // 26) + int(pair % 26 >= 12)


def worst_extra(mapping: tuple[int, ...]) -> int:
    """Worst extra cold group touches in one row on one channel, over every subset."""
    edges = {(before(i), after(j)) for i, j in enumerate(mapping)}
    # Fix the active old groups. Taking all pairs in those groups maximizes
    # the new count. Thus 64 masks suffice instead of 2**78 subsets.
    worst = 0
    for mask in range(64):
        opened = {dst for src, dst in edges if (1 << src) & mask}
        worst = max(worst, len(opened) - mask.bit_count())
    return worst


def touches(start: int, length: int, batch: int) -> tuple[int, int, int]:
    """Distinct cold (channel, row, group) keys, both shards together."""
    original, transpose, folded = set(), set(), set()
    for offset in range(start, start + length):
        for request in range(batch):
            page = BASE["packed"](offset, request)
            q, c = divmod(page, CHANNELS)
            row, pair = divmod(q, PAIRS)
            original.add((c, row, before(pair)))
            transpose.add((c, row, after(TRANSPOSE[pair])))
            folded.add((c, row, after(FOLD[pair])))
    # The second KV head has the same trace on a disjoint set of buses.
    return 2 * len(original), 2 * len(transpose), 2 * len(folded)


def budget() -> tuple[int, int, int]:
    """Keep both shards page aligned. Drop one copy of each norm and its scale page."""
    pages, scales, _ = BASE["budget"]()
    norms = BASE["LAYERS"] * 2
    data, extra = 2 * pages - 2 * norms, 2 * scales - norms
    return data, extra, 2 * PAGES * 95 // 100 - data - extra


def layout(density: float, *, fixed_grid: bool = False) -> tuple[int, int, int, int, int]:
    """Minimize side over regular grids of identical, unrotated 4 x 13 tiles."""

    def tile(w: int) -> tuple[int, int]:
        return math.ceil(20 * 2**20 / (9 * density * w)), math.ceil(3264 / (4 * w))

    height, pads = tile(59)
    best = max(15 * 4 * 59, 4 * (13 * height + 2 * pads)), 15, 59, height, pads
    # Even one tile spans 4*w sites. No wider candidate can improve this bound.
    for w in range(1, best[0] // 4 + 1):
        h, gap = tile(w)
        for across in range(1, 61):
            if 60 % across == 0 and (not fixed_grid or across == 15):
                side = max(4 * w * across, (13 * h + 2 * gap) * (60 // across))
                best = min(best, (side, across, w, h, gap))
    return best


def bill(
    area: float, wafer: float = 5992, *, layers: int = 3, independent: bool = False
) -> tuple[int, float]:
    """Recompute card cost for a four-device card, including a yield stress."""
    ratio = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (ratio**2 - math.sqrt(2) * ratio))
    dram = 0.975 * (1 + 0.08 * area / 1000) ** -10
    logic = (1 + 0.09 * area / 1000) ** -10
    good = logic * dram ** (layers if independent else 1) * 0.95**layers * 0.99
    one = ((9500 + layers * (wafer + 1000)) / sites + 10) / good + area * 0.025253
    return sites, 4 * one


def main() -> None:
    check_pages()
    print("verified pages", 2 * PAGES, "budget", *budget())
    print("worst extra, transposed and folded", worst_extra(TRANSPOSE), worst_extra(FOLD))
    print("batch, window, total cold touches: original, transposed, folded")
    for batch in (1, 8, 16, 32):
        for length in (8, 30, 64, 256):
            # Prefix and suffix at each layer. Count the full layer only once.
            starts = sorted({256 * layer + j for layer in range(80) for j in (0, 256 - length)})
            traces = [touches(s, length, batch) for s in starts]
            print(batch, length, *(sum(col) for col in zip(*traces, strict=True)))
    for density in (590, 580, 560.5, 531):
        for fixed in (False, True):
            grid = layout(density, fixed_grid=fixed)
            print("density", density, fixed, grid, *bill((0.003 * grid[0]) ** 2))
    for extra in (0, 2.5, 10, 15, 23.04):
        area = max(10.788**2, 116.27690048 + extra)
        print("logic adder", extra, *bill(area))
    print("wafer $7000", *bill(10.788**2, 7000))
    # #440 has the same footprint and wafer-site count but four $4,988 DRAM wafers.
    area = 10.788**2
    control = bill(area, 4988, layers=4)[1]
    slope = bill(area, 5993)[1] - bill(area)[1]
    print("control", control, "break-even DRAM wafer", 5992 + (control - bill(area)[1]) / slope)
    for layers, wafer in ((3, 5992), (4, 4988)):
        print(
            "independent DRAM yields", layers, *bill(area, wafer, layers=layers, independent=True)
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active.")
    main()
