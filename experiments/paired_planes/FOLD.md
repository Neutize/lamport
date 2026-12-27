# Fold two stacks onto one device

[Machine](folded.yaml) · [Silicon inputs](../../silicon/n7-folded-pairs.yaml) · [Sizing result](folded.json) · [Address replay](fold.py) · [Tests](../../tests/python/test_n7_paired_planes.py)

**$438.13 per card at 9.8322 ms/token.** This is the lower-cost point
in the [paired-plane study](README.md). Both cards store 93,600 MiB,
have 240 independent buses and provide 15 TB/s of aggregate stack reads.
Both run Llama-3.1-70B with FP8 weights and KV, BF16 compute, batch 32,
context 4,096 and one group in flight. Folding turns an eight-device TP8 card
into a four-device TP4 card and saves $60.91. Each package now handles two
KV heads. The selected configuration has **only 0.104 mm² of spare logic
area** and misses 10 ms if all three delivery rates fall 2%.

The machine is hypothetical. The scorer counts zero assumed figures in
the silicon file. Of the 36 figures, 24 are estimates, ten cite papers
and two cite vendor documents. Four use range midpoints. Density, layout,
sustained bandwidth and thermal feasibility need physical validation.

## Where the price difference comes from

[#437](https://github.com/inferphysics/lamport/pull/437) and
[#440](https://github.com/inferphysics/lamport/pull/440) motivated a
four-device control. In particular, [#440 at 3264511](https://github.com/xieshubin2020/lamport/tree/3264511fc822f227770e5700536ed70350cb3280/experiments/kv_stripes)
has the **same die side** and the same number of wafer sites as this
fold. I reproduced its $498.35 and 9.4411 ms with the same upstream
engine at `f92ef20`. That makes the cost comparison unusually direct.

| Per stack | Two planes | #440 | Folded |
| --- | ---: | ---: | ---: |
| Devices per card | 8 | 4 | 4 |
| Channels | 30 | 58 | 60 |
| Planes × banks per channel per plane | 2 × 78 | 4 × 40 | 3 × 52 |
| Capacity (MiB) | 11,700 | 23,200 | 23,400 |
| Side (mm) | 9.288 | 10.788 | 10.788 |
| Bonded sites per wafer | 665 | 488 | 488 |
| DRAM wafer ($) | 5,992 | 4,988 | 5,992 |
| Card ($) | 499.04 | 498.35 | 438.13 |

On a four-device card, the DRAM and bonding bill per wafer set falls
from 4 × ($4,988 + $1,000) to 3 × ($5,992 + $1,000). One fewer bonding
step also removes a factor of 0.95 from the yield denominator. At fixed
footprint and yields the fold breaks even with #440 at $7,656.49 per
DRAM wafer. The $5,992 proxy and the density projection have separate
sources, explained in the [baseline](README.md#where-the-savings-come-from).

[Lamport's model](../../python/lamport/silicon.py) charges the DRAM
wafer and defect yield factor once per stack. If instead every DRAM
plane has to yield independently, the four-device totals become $551.61
for the fold and $705.02 for #440. That is a sensitivity calculation.
Neither number is the contest score.

## Retaining the request distribution

For each original device pair, assign shard `g` to channels
`30*g + c`. A page stays on its channel and row. The two 2 KiB halves
stay in an even/odd pair of banks. Thus every per-channel page count
in the [original permutation](README.md#a-page-permutation-without-padding)
carries over to each of the two heads separately, including partial
batches and unaligned windows. There is no extra bandwidth for the
third plane.

The harder part is keeping adjacent pages in the same *group*. Count
a cold touch once per distinct (channel, plane, bank group, row) in
a window. This counts neither individual DRAM commands nor cycles.
The old arrangement has 39 bank pairs on each of two planes. A simple
transpose maps plane `z` and pair `3*r+j` to plane `j` and pair `2*r+z`.
It is bijective but can spread one old group across all six new groups.

The alternative in [fold.py](fold.py) uses these eight runs. Flatten
old pairs as `39*z + pair` and new pairs as `26*z + pair`. Each interval
includes both ends.

| New plane | First group (12 pairs) | Second group (14 pairs), in order |
| ---: | --- | --- |
| 0 | 0–11 | 24–37 |
| 1 | 12–23 | 63–76 |
| 2 | 39–50 | 51–62, 38, 77 |

**One extra group is optimal** for this geometry within a fixed row
and channel. Each old 15-pair group must split because the largest new
group holds 14. Taking that entire old group therefore needs at least
one extra touch. In the table each old group gets its own destination
and both spills use the same last destination. Any subset of pairs
costs at most one additional touch. The script checks all 64 subsets
of old groups. For a fixed set of active old groups, including every
pair they contain maximizes the new count. It also decodes and inverts
both halves of all 5,990,400 pages per device.

At batch 32, the following totals include both heads, starting cold at
the prefix and suffix of each of 80 layers. A full layer appears once.
One page holds 16 tokens of K and V per head. The fold gives up some
locality relative to the original card, particularly on short reads.

| Pages per request | Original | Transpose | Fold |
| ---: | ---: | ---: | ---: |
| 8 | 15,180 | 39,240 | 19,980 |
| 30 | 32,400 | 62,864 | 34,800 |
| 64 | 58,740 | 91,664 | 61,140 |
| 256 | 105,180 | 120,464 | 107,580 |

## Memory and geometry

Two payloads of 2,808,768 pages minus 160 duplicate two-page norms give
5,617,216 pages (23,008,116,736 bytes). Forcing every byte onto the
stack reproduces that number and the same TPOT. The default plan uses
some SRAM and zero host bytes. Allow 44,044 additional pages for one
FP16 scale per 256 payload bytes, rounding each part up separately
and dropping one scale page per duplicate norm. Of 5,690,880 usable
pages at 95%, 29,620 remain. Scale traffic is outside the score.
Without that extra scale allowance the all-stack capacity runs through
context 4,326 at batch 32 (320 pages per added token across the batch).
Using SRAM extends it to 4,332. At 4,333 the default plan touches host.

The 3 µm grid and 1,280 × 2 KiB bank come from
[ATLAS](https://arxiv.org/pdf/2604.08044#page=7). At the
[projected 590 Mb/mm²](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo),
a bank needs at least 3,950 sites. Use 59 × 67. Arrange four banks
across and 13 down, grouped into six and seven rows. Each group has
a 236 × 14 band for 1,024 data sites, as many each for supply and
return, and 232 spare sites. Both bands on all three planes tap the
same bus. Tile 15 channels across and four down, requiring 3,540 × 3,596
sites. The enclosing square measures 116.380944 mm². The script
minimizes the side over integral bank widths and factor pairs of 60
for this regular, unrotated tile with at least 192 spare sites per band.

Holding the 15 × 4 grid and resizing the banks, a 5% density shortfall
costs $466.38, a 10% shortfall $489.15. Changing the grid can lower
those estimates to $461.00 and $485.60, respectively. The latter needs
a 314 × 14 bank, an extreme aspect ratio. These are packing bounds.
Routing, redundancy, refresh and via keep-outs could raise the cost.

## Delivery and area tests

[ATLAS, Table 4](https://arxiv.org/pdf/2604.08044#page=10) shows
10.04 mm² of memory control per Stratum core, 32 channels and 2 TB/s.
Budget two controllers, each using 30 channels at 62.5 GB/s. The
0.5 Gb/s per data site ceiling gives 64 GB/s per bus before losses.
Two ring neighbors each get eight [112 Gb/s lanes](https://doi.org/10.1109/JSSC.2023.3313524).
One more lane serves the host. All 17 lanes cost 10.71 mm² in total.

Each device uses twelve BF16 arrays of 96 rows, two operations per MAC
and the [TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
of 1.05 GHz. Supplying both edges at the widest point takes
12 × (96 + 112) × 2 B × 1.05 GHz = 5.2416 TB/s of the 6 TB/s SRAM
target before partial sums. The score includes the logical machine
only. The physical replay does not change allocator behavior or TPOT.

| Columns | TFLOP/s | Logic mm² | Card $ | TPOT ms | At 98% | At 90% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 193.5360 | 103.936 | 438.13 | 11.3236 | | |
| 88 | 212.8896 | 110.106 | 438.13 | 10.5101 | | |
| 96 | 232.2432 | 116.277 | 438.13 | 9.8322 | 10.0073 | 10.7856 |
| 104 | 251.5968 | 122.448 | 463.17 | 9.2586 | 9.4220 | 10.1482 |
| 112 | 270.9504 | 128.618 | 489.17 | 8.7670 | 8.9203 | 9.6020 |

The last two columns give TPOT in ms after reducing BF16 throughput, stack read
bandwidth and ring bandwidth at fixed purchase cost. The **112-column**
point gives a 10% delivery margin at a $51.03 premium. The grid search
evaluates nine of 15 points. The tests replay all 15 separately.
Two devices spill to host. Eight cost at least $876.26.

The 96-column design uses 74.048 mm² of arrays, 2.298 mm² of SRAM,
9.14 mm² fixed, 20.08 mm² of memory control and 10.71 mm² of links.
The model gives 108.73 W per device. The array proxy excludes vector
and sequencer area. The fixed allowance has to cover unpriced support
logic. An extra 10 mm² raises the price to $479.66 and 15 mm² to
$501.29. A stress case adding two complete sets of ATLAS vector,
core-control and network areas (2 × (1.25 + 3.67 + 6.60) mm²) above
the fixed allocation reaches $536.64. This is why the low price
depends on integration as well as density.

## Reproduce

From the repository root with the release extension installed, run

```sh
uv run --no-sync lamport check experiments/paired_planes/folded.yaml
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/paired_planes/folded.yaml --prices silicon/n7-folded-pairs.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 2 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=193.5360e12,212.8896e12,232.2432e12,251.5968e12,270.9504e12 \
  -o /tmp/lamport-folded.json
uv run --no-sync python experiments/hackathon/score.py chip \
  /tmp/lamport-folded.json silicon/n7-folded-pairs.yaml
uv run --no-sync python experiments/paired_planes/fold.py
uv run --no-sync pytest -q tests/python/test_n7_paired_planes.py
```

Compare the resulting JSON with [folded.json](folded.json).
The [original commands](README.md#reproduce) reproduce the TP8 control.
