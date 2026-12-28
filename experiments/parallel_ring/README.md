# A four-stack card with two short, opposite ring streams

**$326.34 per card at 9.92884 ms per decode step.** The stock engine
selects TP4, DP1, PP1. An independent memory and compute schedule
with integer times gives **9.876172 ms**. Both evaluate Llama 3.1 70B
with 32 active requests and 4,096 cached positions, FP8 weights and KV,
and BF16 compute. This is a proposed machine. There are no measurements
of this combination of die area, link, clock, energy or cooling.

The main change since [#442](https://github.com/inferphysics/lamport/pull/442) is to use both
directions of the square. Each edge carries two streams on the same
set of short wires. This cuts the budget for high-speed IO enough to
fit the compute beside four planes of memory. Row commands go to a
different plane while the previous plane finishes its last page.
Taking either a slice off each edge or all of that overlap out of the
schedule misses 10 ms.

## Compare at the same revision

I ran the stock engine and scorer at
[0dde64e](https://github.com/inferphysics/lamport/commit/0dde64e14a047a09db50c14a8dd5f6b3499b442a)
on the machine and price files of each linked commit. Each control
keeps the device and peak grids in its PR. I used the public input
files only. The replay below covers this entry alone.

| Revision | Devices | Peak TFLOP/s each | USD per card | Engine ms |
| --- | ---: | ---: | ---: | ---: |
| [#442](https://github.com/Neutize/lamport/tree/10fd3333a65f6462682f6e2ae9cf002b03b558c2) | 4 | 225.792 | 420.21 | 9.79560 |
| [#448](https://github.com/Memnant/lamport/tree/45f75895a2391c93a587b04e44d6f8b94be00d99) | 4 | 219.3408 | 409.32 | 9.91555 |
| [#454](https://github.com/luxujing0/lamport/tree/228be010e5b2a75b11e2dcda76a3164958a355dd) | 4 | 221.184 | 371.48 | 9.88841 |
| [#455](https://github.com/strongkeep-debug/lamport/tree/ac1f6f2d0ea810a92c6352b06fecbcc184312a82) | 2 | 417.792 | 347.55 | 9.85768 |
| [Parallel ring](grid.json) | 4 | 212.992 | **326.34** | 9.92884 |

The TP2 entry pays for two fewer stack tests. Here four smaller
sites give 820 stacks per wafer before yield loss, against 394 on
the TP2 layout. The difference after yield, test and substrate is
$21.21 per card. The price comparison depends on the array density
and how much logic fits under it.

I used [#448](https://github.com/inferphysics/lamport/pull/448) for the cost comparison,
[#454](https://github.com/inferphysics/lamport/pull/454) for the pipelined attention and
[#455](https://github.com/inferphysics/lamport/pull/455) for the density transfer, clock,
staggered openings and refresh. The 48-port mapping here uses
50 columns per band, an asymmetric 13 / 12 split and one physical
bank per queue page. [ring.py](ring.py) gives the placement,
producer credits, packet order and traffic on the two rings.
[Tests](../../tests/python/test_parallel_ring.py) reconstruct the
bank visits, lifetimes, communication and costs separately.

## Start at the edge of the logic die

Put four equal stacks at the corners of a square on an organic
substrate. Rotate each so that the two card edges face its two
neighbors. There is no diagonal hop. A 1 mm gap gives a 17.776 mm
square before margins. Leave room for escape routing around the
outside. Keep the channel shorter than 50 mm including any meander.

Use the simultaneous bidirectional **Turbo proposal** in the
[June 2019 ODSA slides](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf)
(pp. 3–6, 12 and 15). This uses the proposed physical layer
specifically. Ordinary unidirectional
slices would need a different wire count.

* One slice has 16 wires at 16 Gb/s **each way**. Four slices per
  neighbor leave 115.2 GB/s per direction at 90% payload. With two
  transmit bundles and two receive bundles a stack can inject 230.4 GB/s
  while accepting the same amount. Keep a ninth slice for 12 GB/s
  of host control. No weights or KV traverse it at decode.
* Budget 16 data, two clock, one mode, four supply and four return
  bumps per slice. Each of the three links also gets four auxiliary
  signals and eight supply/return bumps. In total this uses 279 C4
  positions. The tests place them on three edges at 130 µm pitch.
  Forty columns of three pads span 5.20 mm including pad pitch.
  This is a bump count and a placement, with power distribution,
  signal integrity, escape layers and simultaneous switching open.
* Charge 183 signal IOs at 0.02 mm² each, the ceiling used for the
  14 nm area claim. There is no shrink credit. For energy charge
  0.7 pJ for both sending and receiving each raw bit at all nine
  slices, even on the control link. This gives 1.67 pJ per modeled
  bit after rounding. The PHY estimate does not size the protocol,
  buffering, retries or conversion fabric.

A hidden vector for the batch occupies 524,288 bytes. Split it in
half. Each stream visits four ranks in the opposite order to the
other, and divides its half into four chunks. Reduce-scatter and
all-gather take three rounds each. Charge a full 200 ns hop per
round, including forwarding. Per direction this costs

~~~text
6 × (200 + ceil(65536 / 115.2)) + 64 = 4678 ns
~~~

Use the last 64 ns for the scalar reduction and inverse RMS. During
the gather, update the residual and accumulate squares as chunks
arrive. At 230.4 B/ns, five operations per BF16 value cost 576 GOP/s.
Four such byte streams fit inside 1,024 B/ns. At the output head
consume a wave of logits after three gathering hops. The input
lookup serializes all 32 requests, then pays one reduction and
128 ns. Keep the 660 µs CPU charge and 5 µs per layer outside
all overlap.

## One port, 100 pages per physical row

The stack has 48 ports in three bands. The footprint in µm follows
from fitting eight pairs of bank rows around each bond strip.

~~~text
width    50 × 167 = 8350                          ≤ 8388
height   3 × (8 × 170 + 75 + 8 × 170 + 1)         = 8388
strip    18 + 16 × 522 + 18                       = 8388
banks    3 bands × 2 sides × 8 rows × 50 columns  = 2400 per plane
~~~

At 3 µm pitch a 522 × 75 field has 174 × 25 sites. Keep a one-site
rim. Group 13 sites for four signals, four supplies, four returns
and one spare. A 13 × 23 array of groups fits. Populate 288 groups
to carry 1,024 shared data lines and 32 command/control signals
per plane across four planes. This requires vertical connections
through the intermediate planes and independent command paths.
[Wang et al., section 2.1](https://www.mdpi.com/2079-9292/12/5/1077)
describe the hybrid bond pitch. A bond pitch alone cannot validate
a feed-through via, keep-out zone, clock or repair route.

In each bank row assign three mirrored pairs to each port, in
order. Give the two ports numbered `2r` and `2r+1` an extra pair
in row `r`, starting at zero. This accounts for all 50 columns.
A port owns 25 pairs. Order them by distance in rows from the
strip, then column. The longest center-to-center Manhattan distance
in this drawing is 1,802 µm, before any detour.

Each bank has 1,240 rows of 2,048 bytes. One pair supplies a
4 KiB page. Page `p` goes to port `p % 48` and stripe `p // 48`.
Divide the stripe by 100 for the physical row. In the first 52
offsets, each plane in order opens 13 pairs, the half with the
extra pair. In the next 48, each plane opens the remaining 12.
Thus the wider half is near the strip on ports 0–7 and far on
8–15 in each band. One opening covers 52 or 48 KiB. Adjacent
groups always lie on different planes.

### Command lead and refresh

Follow the shared data path in [ATLAS, Fig. 3 and Table 3](https://arxiv.org/pdf/2604.08044).
Only one bank drives the bus at a time. At 0.5 Gb/s on each of 1,024 pins
a port reads 64 B/ns. Each bank sends for 32 ns. A page takes 64 ns.
A cold opening takes 100 ns including precharge. For a transition
to another plane allow the new opening to start 40 ns before the
preceding page ends. Wait for a free destination before issuing it.
These timing budgets require independent plane commands and enough
current for concurrent activation.

~~~text
100 pages with 8 openings = 100 × 64 + 8 × (100 − 40) = 6880 ns
48 × (100 × 4096) / 6880 = 2857.67 GB/s
~~~

For any starting phase, 1,430 stripes need at most 116 openings.
Even adding two full cold penalties to the 60 ns gaps leaves
`1430 × 4096 / (1430 × 64 + 116 × 60 + 200) ≥ 59` B/ns per port.
Use **2,832 GB/s** in Lamport. This is the active burst rate.
The replay also pays for actual stalls, barriers and refresh.

After each of the two layer reductions starts, issue 31 refreshes
of 100 ns to all ports in parallel. A rotating count covers
`1240 × 4 × 2 = 9920` groups including spares in exactly two steps
(320 reductions). Charge the next cold opening after refresh. Any
unread pages from a partially consumed stripe stay in SRAM. Even allowing one step of timing skew, three
10 ms steps stay below the
[32 ms refresh target, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
Independent refresh is required during idle time, long prefill or
stalls. This schedule tests steady decoding only.

### Capacity per stack

The engine places 23,008,116,736 bytes in DRAM. Here is a concrete
allocation with BF16 norms, scales, padding and a separate append area.

| Use | Stripes of 48 pages |
| --- | ---: |
| 80 layers × 1,430 | 114,400 |
| Untied vocabulary head, then three metadata stripes | 1,339 |
| Input embedding | 1,336 |
| Append, nine stripes per layer | 720 |
| Unused | 5 |
| Available after holding 62 physical rows back | **117,800** |

Each layer starts with 22 metadata pages. The two norms need 32,768
bytes, FP32 scales per 128 × 128 weight block need 52,224 and fixed
K/V scales per request and KV head take 512. Follow with 52,224
weight pages and 16,384 KV pages in packet order, leaving ten pad
pages. Both tables have 32,064 rows of 8,192 weights. Their
`2 × 251 × 64` scales and the final BF16 norm occupy 36 pages.

At each append use 32 distinct ports, one page per request. Mask a
512-byte write into each page, charging a full stripe and a cold
opening after every layer. Eight writes fit on each such page, so
the layout has space for 72 further positions. Only the **first**
write and the 4,096-position scan are timed. The engine alone still
fits at 4,212 and fails at 4,213. The packed schedule makes no
timing claim for a longer context.

## Check the schedule without the planner

`python experiments/parallel_ring/ring.py` walks the ten distinct
starting phases of the 80 layers and the output head. For a request
ending at page `k`, only generate write times through the stripe
containing `k`. A write can use time before the current instruction
if it already had a credit. A consumer cannot start until **all**
its pages have landed. This models a concurrent producer without
allowing it to overwrite live data.

* A 16-slot FIFO has 48 single-ported 4 KiB banks per slot. A stripe
  owns a slot until the last packet touching it finishes reading.
  Wait two ns for visibility in both directions. Ingress takes
  3,072 B/ns. Allow up to 4,096 B/ns of FIFO reads. No bank reads
  and writes in the same interval. No slot is reused across a layer
  boundary until the consumer has drained.
* Reserve another 3,072 B/ns for local traffic, 10,240 in all.
  The read width at each queue bank must be 128 B/ns with masked
  64 B writes. The 768 banks have independent enables. Steering
  a page to a panel and forwarding partial sums must fit within
  the power, area and pipeline estimates.

### Dense waves

A panel has 32 × 64 MACs. At 2 GHz each 64-row weight tile
occupies one FP8 page for 32 ns of injection. Up to 26 panels
read in parallel. Charge eight ns to reach the arrays and
`ceil((31 + 63 + 8) / 2)` ns to drain and steer each wave.

| Projection | Input width | Active panels by wave |
| --- | ---: | --- |
| Q, K and V | 8,192 | 20 twice |
| Attention output | 2,048 | 26 three times, then 25 twice |
| Gate and up | 8,192 | 26 four times, then 24 five times |
| Down | 7,168 | Same as attention output |
| Head | 8,192 | 26 once, then 25 nineteen times |

Use double-buffered FP32 outputs. Charge 160 ns for the last
rotary or gated operations. For instance four operations on
20 × 32 × 64 values require 114 ns at 1.44 TOP/s. After an
output or down projection allow 128 ns before starting the ring.
The final 25 panels need 2,400 B/ns over that interval for FP32
reads and BF16 writes. Use power-of-two block scales, including
for FP8 expansion on the ingress path. The design requires
pipelined conversion by exponent adjustment. Even one general
vector operation for every KV byte would exceed the vector budget.
Accuracy under this quantization is outside the timing test.

### Attention

Use the current token to initialize the maximum, denominator and
numerator. Allow 320 ns for the dot products and broadcast of V.
For each cached window of 128 positions, process four groups of
eight requests. Each group has two KV heads and eight queries per
head. One cohort reads 64 K pages and 64 V pages at different times.

| Work in tick `i` | Cohort | Resources |
| --- | --- | --- |
| QK product | `i` | eight panels |
| Update maximum, compute weights and sum | `i−1` | two vector units |
| Weighted values | `i−2` | eight panels |
| Rescale and add previous output | `i−3` | one vector unit |

Ignore indices outside 0–127. The pipeline uses 131 ticks of
178 ns each, stalling together on a late input. A cohort finishes
before its request group returns four ticks later. The final
tick has no input read. Allow another 160 ns after it, including
128 ns for normalizing the whole local result and 32 ns of drain.

Each product splits eight panels into 32 paths of 8 × 64 MACs.
Each path gets two pages **in succession**, consuming 64 B/ns
for 128 ns. For QK, two paths serve two position ranges. For PV
they serve two output ranges. Store K in consumption order.
Eight ns of routing, 256 clocks for injection and 70 clocks for
drain take 171 ns. The score units must sustain one 128-value
row per ns, allowing seven FP16-equivalent operations per value.
Use 128 two-byte banks for each probability tile, selecting
`(row + column) % 128` so that no row or column collides.
This assumes pipelined exponentials and reductions.

With `a = exp(old_max − new_max)`, multiply the old numerator
and denominator by `a` before adding the new weighted sum and
weight sum. The FP32 merge of 16,384 values takes at least 137 ns
at 240 GOP/s counting multiply and add separately. Budget 512 B/ns
each for forwarding scores, forwarding PV, and reading and writing
the running numerator. Q and both probability directions take
256 B/ns each. This leaves 256 B/ns for scalar state. A second
pass through SRAM for an entire tile would break that budget.
The softmax test checks the recurrence including a change of
maximum, without claiming FP8 accuracy.

| Simultaneous scratch allocations | 4 KiB pages |
| --- | ---: |
| FIFO, current KV, control, both tables' metadata | 768 + 4 + 16 + 36 |
| Dense peaks including activations, intermediates and scales | 256 + 112 + 104 + 22 |
| Attention peaks including score, probability and value buffers | 128 + 32 + 64 + 32 + 16 + 32 + 2 + 22 |
| Reduction with incoming and outgoing chunks | 384 + 64 + 22 |
| Vocabulary output including exchange buffers | 128 + 104 + 52 |

The first row persists and the next four share memory. The high
water mark is 1,318 pages, below the 1,337 whole pages available
at 95% of 5.5 MiB. This is a manual reservation. The engine reports zero
bytes placed in scratch and charges weights and KV to the stacked tier.

## What sets the price

[prices.yaml](prices.yaml) includes a source and a confidence tag
for each input. Zero `assumed` silicon tags is the scorer's count.
The rates in [machine.yaml](machine.yaml) are explicitly marked
`assumed`. In particular the quoted work does not demonstrate
the following density and frequency at once.

* [TechInsights on Y52P](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
  and its [floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis)
  give a starting footprint of 37.47 mm² for 16 Gb. Keep 83%
  including local circuitry, moving common functions to logic.
  Apply a 1.30× gain from
  [Micron's 1γ brief](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1).
  This transfers a DDR5 bits-per-wafer estimate to LPDDR array
  density with yield and edge effects held fixed. A bank then
  needs 28,290.47 µm² against 28,390 in the drawing. There is
  very little room for peripheral growth.
* The [TPUv4i MXU share](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf)
  gives 1.375 mm² per panel. The separate
  [D1 clock, slide 13](https://hc2024.hotchips.org/assets/program/conference/day2/17_HC2024_Tesla_TTPoE_v5.pdf#page=13)
  gives 8.192 TFLOP/s per panel. Transferring both assumes the
  smaller arrays can clock faster without extra pipelining area.
* Use [ATLAS, Tables 3–4](https://arxiv.org/pdf/2604.08044#page=10)
  for sequencer, vector and controller estimates. One sequencer
  broadcasts a fixed schedule. Budget three 16-port controllers
  and three vector blocks. Allow 1.5 shares of the gap between
  core and chip, `1.5 × (800 / 16 − 45.43) = 6.855` mm², for
  routing, conversion, common functions, repair and test. This
  layout uses point-to-point paths, with no general mesh.

| Logic item | mm² |
| --- | ---: |
| 26 panels | 35.750 |
| Controllers | 15.000 |
| Sequencer, vector and non-core share | 14.275 |
| Links | 3.660 |
| SRAM, 0.274 mm² per decimal MB | 1.580 |
| Total / available | **70.265 / 70.359** |

For area `A` in mm² set `r = 145 / (√A + 0.2)`. The bonded site
count is `floor(π × (r² − √2 r))`. Apply the
[stock cost law](../../docs/design/silicon-cost.md).
`bill` reconstructs it separately. Per stack the logic yield
is 0.93883 and the DRAM factor is 0.92178. Multiply both by
`0.95⁴ × 0.99` for 0.69782 combined yield. The raw charge is
`(9500 + 4 × (5992 + 1000)) / 820 + 10` dollars. After yield,
four stacks cost $319.24 and organic packaging adds $7.11
(rounding each separately).

If each DRAM die instead pays independent yield loss, this card
costs $414.70. Applying that change to the four-plane 8.964 mm
control gives $483.25. The stock yield interpretation matters.

### Would another plane help?

Even with no bond strips, the four-plane array floor is 67.8971
mm². For `n` planes keep the byte count and charge at least
`max(70.265204032, 67.897134634 × 4 / n)` mm² per stack.
At two, three and five planes respectively the bounds are
$398.35, $336.75 and $394.13. All exceed the actual four-plane
bill. Even granting five planes an undersized 8.064 mm logic
die brings the bill only to $365.42. The other depths are
cost bounds, without any timing or layout claim.

`enclosure` searches integer bank dimensions at aspect ratios up
to 2:1 and integral rows of 13-site groups. Keep the edge guards
and at least the nominal side. Repacking would need a fresh wire,
timing and thermal check. Vary one item at a time.

| Change | Side, mm | USD/card |
| --- | ---: | ---: |
| 1.25× density gain | 8.550 | 338.44 |
| 1.20× density gain | 8.724 | 352.05 |
| Start with the full 1β die at 1.30× | 9.186 | 390.15 |
| 4 µm pitch | 8.475 | 332.84 |
| Double SRAM area | 8.477 | 332.87 |
| 10% more panel area | 8.594 | 342.10 |
| Add a 6.6 mm² network | 8.768 | 355.64 |

### Heat and timing limits

Peak power per stack is 94.344 W, about 1.34 W/mm². Applying
[DeepStack, section III](https://arxiv.org/pdf/2604.04750#page=6) gives
`R = 0.56 + 4 × 0.01 = 0.60` K/W. At 20 °C ambient the 85 °C
junction limit permits 108.33 W. At 25 °C the predicted junction
temperature is 81.61 °C. At 30 °C it reaches 86.61 °C.

**Cooling is a condition of this design.** Scaling the 100 mm²
reference resistance inversely with area would give 100.45 °C
even at 20 °C. With a 25 °C inlet and a separate 10 K hot-spot
reserve, the entire thermal path must fit within
`50 × 70.358544 / 94.344432 = 37.29` mm² K/W. This is a target
for a cold plate and stack together. The scorer excludes the
cooler and board. At 0.88 pJ/bit on all 3,072 GB/s of raw DRAM
traffic the estimate rises to 98.53 W. With the separate BF16
multiply and FP32 add energies of Jouppi et al., Table 2,
`(0.210 + 0.380) / 2` pJ/FLOP would give 113.73 W and exceed
the cap. Voltage, refresh and hot spots need measurement.

The two timing models charge different costs. Lamport uses
efficiencies and bulk service rates. The replay instead schedules
the stated waves and transfers. Each has to meet the target on
its own. A dash indicates an input specific to one model.

| Change | Engine ms | Replay ms |
| --- | ---: | ---: |
| Selected | 9.92884 | 9.876172 |
| Three slices per neighbor | 10.11089 | 10.068610 |
| 85% payload | 9.96097 | 9.910579 |
| 1.95 GHz | 10.13732 | 9.914475 |
| 1.98 GHz | 10.01097 | — |
| 2,776 GB/s | 10.01787 | — |
| Eight slots | — | 9.977216 |
| 150 ns refresh | — | 9.960332 |
| 110 ns opening and refresh | — | 9.955218 |
| 24 ns command lead | — | 9.998604 |
| No command lead | — | 10.193732 |

In particular, the 24 ns trace alone does not justify the nominal
bandwidth. The proposed machine needs the 40 ns lead.

## Reproduce

Run from the repository root after the
[development build](../../CONTRIBUTING.md). The saved grid covers
15 configurations. Lamport plans nine and prunes the rest. The
test rechecks all 15 with an explicit engine search. The eight-rank
cases use the same degree-two topology as cost and throughput
controls. Only the four-rank card has a physical drawing.

~~~sh
d=experiments/parallel_ring
uv run --no-sync lamport check "$d/machine.yaml"
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine "$d/machine.yaml" --prices "$d/prices.yaml" \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine --jobs 2 \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=196.608e12,204.800e12,212.992e12,221.184e12,229.376e12 \
  -o "$d/grid.json"
uv run --no-sync python experiments/hackathon/score.py chip "$d/grid.json" "$d/prices.yaml"
uv run --no-sync python "$d/ring.py"
uv run --no-sync pytest -q tests/python/test_parallel_ring.py
~~~

Prepared and tested by OpenAI Codex for Neutize.
