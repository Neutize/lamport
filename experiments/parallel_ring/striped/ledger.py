"""Rebuild the area and cost outside Lamport. Prices in recurring USD.

Run with python -B ledger.py next to layout.py. The other two sites use
their authors' original geometry and test quotes. Vary prices explicitly.
"""

from __future__ import annotations

import math
from pathlib import Path
from runpy import run_path

if not __package__:
    _plan = run_path(str(Path(__file__).with_name("layout.py")))
    DIE, HEIGHT, WIDTH = _plan["DIE"], _plan["HEIGHT"], _plan["WIDTH"]
else:
    from .layout import DIE, HEIGHT, WIDTH


def up(x, places=2):
    return math.ceil(x * 10**places) / 10**places


def areas(width=WIDTH, height=HEIGHT):
    """Physical area ledger per device. The two counts use the same site."""
    active = 16 * width * height / 1e6
    outer = (4 * width + 48) * (4 * height + 48) / 1e6
    checks = up(16 * 370.244520 * 1.1 / 0.4 / 1e6, 3)
    lanes = 0.625 + up(16 * 1028 * 20 * 0.2916 / 0.4 / 1e6, 3)
    fixed = {
        "feed": 0.39483293184,
        "control": 6 * 0.00126251136,
        "checks": checks,
        "supervisors": 0.46,
        "commands": 0.04,
        "vectors": 1.92,
        "pads": 16 * 8 * 24 * width / 1e6,
        "noncore": active * (1 - 16 * 45.43 / 800),
        "screen": 0.06,
        "index": 0.01,
        "rim": outer - active,
    }
    # Scratch is in decimal MB for the unit rate.
    return {
        "site": outer,
        "fixed": sum(fixed.values()),
        "breakdown": fixed,
        "lanes": lanes,
        "logic": sum(fixed.values()) + lanes + 60.11334 * 0.114688 + 0.274 * 3.93216 + 0.84,
    }


def dollars(
    area,
    test,
    memory=5008,
    bond=0.995,
    dram_good=0.969,
    edge=2,
    diversity=0.09,
    logic=8576,
    street=0.0125,
    joins=1285,
    attach=0.99,
    site_limit=None,
):
    """One logic die on two memory wafers, with an area-priced substrate."""
    ratio = (150 - edge) / (math.sqrt(area) + street)
    n = math.floor(math.pi * ratio * (ratio - math.sqrt(2)))
    if site_limit is not None:
        n = min(site_limit, n)
    yield_logic = (1 + diversity * area / 1000) ** -10
    good = yield_logic**2 * dram_good * bond**2 * attach
    set_cost = logic + 2 * (memory + joins)
    return 8 * ((set_cost / n + test) / good + 0.025253 * area)


def test_floor(area=DIE):
    interval = 6 * area / 50
    rate = 0.0382 * 321.943 / 218.056
    return rate * (interval * (1 + 14 / 8) + max(interval * 0.108, 0.174))


def study():
    variants = {
        "#455 b43a55b": (17.712, 0.37),
        "#474 871fc43": (17.4048, 0.23),
        "This layout": (DIE, up(test_floor())),
    }
    for label, control in [
        ("whole disk", {"memory": 5308}),
        ("complete sites", {}),
        ("10% lower unit", {"memory": 5008 * 0.9}),
        ("10% higher unit", {"memory": 5008 * 1.1}),
        ("loss per attach group", {"attach": 0.99**8}),
        ("per memory loss", {"dram_good": 0.969**2}),
        ("low bond", {"bond": 0.95}),
        ("scribe 15 um", {"street": 0.015}),
        ("defect 2x", {"diversity": 0.18}),
        ("SF7 high", {"logic": 9576}),
        ("3mm edge", {"edge": 3}),
    ]:
        yield label, [dollars(a, t, **control) for a, t in variants.values()]


def limits():
    t = up(test_floor())
    rival = dollars(17.4048, 0.23)
    ours = dollars(DIE, t)
    slope = dollars(DIE, t, memory=5009) - ours
    return {
        "wafer premium to erase savings": (rival - ours) / slope,
        "140 versus 128 pro rata": dollars(DIE, t, memory=5008 * 140 / 128),
        "extra 150 um": dollars(DIE, t, site_limit=3900),
        "15 um actual field": dollars(DIE, t, street=0.015, site_limit=3900),
        "3 mm actual field": dollars(DIE, t, edge=3, site_limit=3852),
        "0.46 test price": dollars(DIE, 0.46),
    }


if __name__ == "__main__":
    print(areas())
    print("Test floor", test_floor())
    print(limits())
    for name, estimates in study():
        print(name, *(f"{p:.6f}" for p in estimates))
