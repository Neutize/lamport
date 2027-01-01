"""A full pad and feed allocation. Origin is the south-west corner, in um.

Coordinates only. The point-to-point allotment is a congestion check.
It does not account for escape, impedance, crosstalk or metal density.
"""

from collections import Counter
from math import hypot

W, H = 2784, 6032


def pillars():
    # Keep peers mirrored (three TX and three RX on each edge).
    labels = {}
    for j in range(6):
        for t in range(10):
            x = (t % 2) * 3 + (t // 2) % 3
            y = j * 6 + t // 2 + 1
            labels[x, y] = f"west{j}"
            labels[38 - x, y] = f"east{j}"
    for i in range(20):
        labels[i + 9, 36 - i % 2] = f"host{i // 10}"
    for i in range(13):
        labels[1 + 3 * i, 0] = "controls"
    assert sorted(Counter(labels.values()).values()) == [10] * 14 + [13]
    pairs = {}
    for col in range(39):
        for j in range(37):
            x = round(73.4 + 69.4 * col, 1)
            y = 76 + 160 * j + 40 * (col % 2)
            pairs[col, j] = (x, y), (x, y + 80)
    assert min(80, hypot(69.4, 40)) >= 80
    assert min(min(x, W - x, y, H - y) for pair in pairs.values() for x, y in pair) >= 72
    return pairs, labels


def allocate():
    pads, labels = pillars()
    # The 684 um strip is centered on 56 sites, with 12 um from
    # either side to its nearest center. Reserve the whole first 12 um.
    vias = {}
    for col in range(4):
        for k in range(28):
            for band in range(32):
                x, y = 36 + 684 * col + 24 * k, 30 + 187 * band
                vias[28 * col + k, band] = (x, y), (x + 12, y)
    consumed = {}
    reach = 0
    for key in labels:
        p, q = pads[key]

        def distance(k, p=p, q=q):
            a, b = vias[k]
            return max(abs(x - u) + abs(y - v) for (x, y), (u, v) in ((p, a), (q, b)))

        v = min((k for k in vias if k not in consumed), key=distance)
        reach = max(reach, distance(v))
        consumed[v] = key
    assert len(set(consumed.values())) == len(consumed) == len(labels) == 153

    def rails(sites, reserved):
        # Alternate the polarity of the first site of a pair.
        return [
            [pair[(i + j + r) % 2] for (i, j), pair in sites.items() if (i, j) not in reserved]
            for r in (0, 1)
        ]

    incoming, through = rails(pads, labels), rails(vias, consumed)
    for pair, n in ((incoming, 1290), (through, 3431)):
        assert len(pair[0]) == len(pair[1]) == n
        assert len(set(pair[0] + pair[1])) == 2 * n
    return incoming, through, reach


if __name__ == "__main__":
    p, t, reach = allocate()
    print("Pillars per rail:", len(p[0]), "vias:", len(t[0]), "max L1 signal reach:", reach)
    for watts in (94.65, 98, 103.83):
        print(
            watts, "W, mean at 0.63 V in mA", *(1000 * watts / (0.63 * len(r[0])) for r in (p, t))
        )
