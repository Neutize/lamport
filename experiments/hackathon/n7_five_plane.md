# Five DRAM planes on a 9 mm square logic die

[Machine](ch8_n7_five_plane.yaml) · [Silicon prices](../../silicon/n7-five-plane.yaml) · [Sizing result](ch8_n7_five_plane_sizing.json) · [Replay](../../tests/python/test_silicon_n7_five_plane.py)

Eight devices cost **$662.00** at **9.2102 ms/token** in the Challenge 8 model.
This is a design study. The main uncertainty is whether the banks, their decoders
and the vertical connections fit. Keeping the bank area from #394 would push
the same five-plane design to $763.45. The cost advantage depends on density.

## Where the extra area goes

Use the 16 Gb, 15.7 nm Samsung D1z die (K4L6E165YB) in the first
[TechInsights comparison](https://www.techinsights.com/blog/samsung-12gb-d1z-lpddr5-euv-lithography-applied).
That sample used non-EUV lithography. Its full die occupies 61.20 mm², including
its original peripherals. Use the 16 nm wafer price and defect model from #394.
Custom wafers could cost more. This design borrows the density of planar DRAM.
It makes no use of the LPDDR5 bus or its bandwidth.

* [ATLAS, Section 3.1 and Table 3](https://arxiv.org/pdf/2604.08044#page=7)
  supplies the 1,280 rows of 2 KiB per physical bank and the 32 banks
  per logical row. A 2.5 MiB bank at the reference density takes
  `61.20 × 2.5 / 2048 = 0.07470703125 mm²`. This scales the whole
  die linearly. Bank count and wiring can break that approximation.
* Divide a plane into six columns and five rows of channels, with
  4 × 8 banks per channel. The two controller regions each serve 3 × 5
  channels. To make the full plane square, bank width to height must be
  `40 : 24`. Use the 3 µm hybrid bond pitch in ATLAS Section 2.2 as the grid unit.
* Give each group of four consecutive banks in a horizontal strip space for
  a 1,024-wide bus plus an equal number of supply and return sites each.
  This is a layout budget. All eight strips in a channel share **one**
  data path. With bank dimensions `5k × 3k` pitches, `k = 24` leaves only
  `72 − ceil(74707.03125 / (120 × 9)) = 2` pitch rows, or 960 sites
  across the strip. At `k = 25` the reference fits in 125 × 67 pitches.
  The remaining eight pitch rows give `4 × 125 × 8 = 4000` sites,
  including 928 beyond the three groups of 1,024 for control, spares or
  clearance. No area discount for sharing. This counts grid locations,
  without assuming every one can be routed.
* A plane spans `24 × 125 × 3 = 40 × 75 × 3 = 9000` µm on each side.
  The 960 planar bank equivalents occupy 71.71875 mm² of the 81 mm².
  The 9.28125 mm² balance includes rounding and vertical wiring.
  Mini-TSV keep-out regions, extra sense amplifiers, redundancy and power
  delivery have to fit this allowance. No physical layout or thermal
  validation is available.

Use the five-layer point in [DeepStack, Fig. 14](https://arxiv.org/pdf/2604.04750#page=11).
Each of the five layers contributes one 64 KiB logical row per row index
and channel. Each channel holds 400 MiB, giving 12,000 MiB per device.
A 4 KiB page spans two neighboring banks. For zero-based page `p`,
`p % 16` selects the pair, `(p // 16) % 30` the channel, `(p // 480) % 5`
the layer and `p // 2400` the row. The last page, 3,071,999, uses banks
30 and 31 on channel 29, layer 4, row 1,279. The stack exposes
30 × 62.5 GB/s. The pin ceiling is 1,024 × 0.5 Gb/s per channel.

## Compute and limits

Retain #394's two controllers, 8 MiB SRAM, 3 TB/s SRAM bandwidth, eight
112 Gb/s lanes to each ring neighbor and five host lanes. The stock host
path remains capped at 64 GB/s. Use two clusters of three BF16 arrays
with 96 rows and a multiple of 16 columns. At the [TPUv4i clock
of 1.05 GHz](https://users.cs.duke.edu/~lkw34/papers/tpu-lessons-isca2021.pdf#page=2),
112 columns yield `6 × 96 × 112 × 2 × 1.05 = 135475.2` GFLOP/s. Feeding
two BF16 edges at that rate takes 2.6208 TB/s before partial sums or
other traffic. The simulation inherits the stock efficiencies. Sustaining
them across the model's shapes is an open hardware question.

The estimated logic areas in mm² are 43.195 for the arrays, 2.298 for
SRAM, 10 for controllers, 13.23 for links and 9.14 fixed. That leaves
3.137 mm² for unmodeled costs such as extra control and vector logic.
Peak power in the model is 70.08 W per device, about 0.87 W/mm².
The static estimate of 11.14 W applies to 81 mm². Recompute it before
comparing energy across footprints.

At 32 requests the TP8 plan keeps all data on device through context 4,793.
The next token puts 131,334,144 bytes per device on the host. At context
4,096, multiplying BF16 peak, stack bandwidth and ring bandwidth together
by 0.95 gives 9.616 ms. At 0.90 the step takes 10.066 ms.

## Where the saving ends

These are one-variable controls using the [same cost formula](../../docs/design/silicon-cost.md).
The 81 mm² point gives 710 bonded sites per wafer. The comparison rows use
the bank counts from #394, #401 and the [seven-layer ring](../paired_banks/README.md)
in #404. All four use the same wafer prices.

| Geometry | Layers | Area per die (mm²) | Cost for eight (USD) |
| --- | ---: | ---: | ---: |
| This design | 5 | 81 | 662.00 |
| Last 0.01 mm² step below the ring cost | 5 | 88.00 | 717.27 |
| First step above it | 5 | 88.01 | 717.28 |
| Larger wiring allowance | 5 | 88.17 | 718.37 |
| One fewer site on the wafer | 5 | 88.18 | 719.27 |
| Original ATLAS area per bank | 5 | 93.75 | 763.45 |
| 660 banks per layer, as in #404 | 7 | 64.453125 | 717.28 |
| 769 banks per layer, as in #401 | 6 | 75.09765625 | 718.41 |
| 780 banks per layer, as in #394 | 6 | 76.171875 | 728.15 |

The five-layer design saves $55.28 (7.71%) against #404 using unrounded
totals. The two values that round to $717.28 differ by less than a cent.
At 88.01 mm² the cost is $717.28135, just above $717.27943 for #404.
Both 88.00 and 88.01 mm² still fit 652 sites. The difference comes from
yield and packaging.

At the nominal 81 mm², raising only the custom DRAM wafer price from
$3,925 to $3,926 takes the total from $717.23 to $717.32, also crossing
the cost of #404. A 20% premium on $3,275.23 gives $717.68. At $3,939
the saving against #401 disappears too. These tests leave timing fixed.
They do not model a larger die and a different process together.

```python
from math import floor, pi, sqrt


def card(area, layers, dram=3275.23):
    r = 145 / (sqrt(area) + 0.2)
    sites = floor(pi * (r**2 - sqrt(2) * r))
    logic_yield = (1 + 0.09 * area / 1000) ** -10
    dram_yield = 0.975 * (1 + 0.058 * area / 1000) ** -10
    good = logic_yield * dram_yield * 0.95**layers * 0.99
    stack = ((9500 + layers * (dram + 1000)) / sites + 10) / good
    return sites, round(8 * (stack + area * 0.025253), 5)


for a, n in [
    (81, 5),
    (88, 5),
    (88.01, 5),
    (660 * 800 / 8192, 7),
    (88.17, 5),
    (88.18, 5),
    (93.75, 5),
    (769 * 800 / 8192, 6),
    (780 * 800 / 8192, 6),
]:
    print(a, n, card(a, n))
for w in (3925, 3926, 3275.23 * 1.20, 3938, 3939):
    print(w, card(81, 5, w))
```

## Reproduce from the repository root

```sh
uv run lamport check experiments/hackathon/ch8_n7_five_plane.yaml
uv run lamport size --model models/llama-3.1-70b \
  --machine experiments/hackathon/ch8_n7_five_plane.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=96.768e12,116.1216e12,135.4752e12,154.8288e12,174.1824e12 \
  --prices silicon/n7-five-plane.yaml \
  -o experiments/hackathon/ch8_n7_five_plane_sizing.json
uv run python experiments/hackathon/score.py chip \
  experiments/hackathon/ch8_n7_five_plane_sizing.json silicon/n7-five-plane.yaml
uv run pytest -q tests/python/test_silicon_n7_five_plane.py
```

The replay checks all 15 combinations twice, starting from the fixed input
and from `machines/fractile-like.yaml`. The second path keeps the stock FP8
compute option available and explicitly requests BF16 in every call. The
test compares the resulting steps and costs before choosing the cheapest
point under 10 ms.
