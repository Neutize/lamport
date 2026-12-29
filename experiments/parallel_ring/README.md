# Four stacks with a 32-port memory bus and two counter-rotating streams

**$239.46 per card at 9.92884 ms per decode step.** The stock engine
selects TP4, DP1, PP1. A separate, integer-ns schedule takes
**9.461324 ms**. Both cover Llama 3.1 70B with 32 requests, 4,096
cached positions, FP8 weights and KV, and BF16 compute.

The change from [the 48-port ring][old] is to give each port four
columns of banks and make it twice as wide in bytes per second.
This frees one controller, a third of the FIFO and one band of
vertical connections. The new controller clock has to fit in the
same area per port. The schedule now waits for the entire row
opening before any transfer on the port.

This is a design exercise. Its price depends on a projected memory
density and a proposed parallel screen. No cited part demonstrates
the complete set of area, clock, yield, test and cooling targets.

## Separate the geometry from the tester bill

The [eight-stack entry][tp8] prompted a closer look at memory
density. Thanks to #455 for that lead, the seal, street and refresh
references, the 2 GHz comparison, and the idea of checking the
tester allowance against an explicit program with coordinate tags
and wire signatures. This ring keeps the two streams, wafer inputs
and tester rate from [b7f35d3][old]. It also builds on
[#448](https://github.com/inferphysics/lamport/pull/448) for pricing
and [#454](https://github.com/inferphysics/lamport/pull/454) for
the pipelined attention.

| Design | Side, mm | Stacks × planes | Engine ms | USD as submitted |
| --- | ---: | ---: | ---: | ---: |
| [Previous ring][old] | 8.436 | 4 × 4 | 9.92884 | 282.47 |
| [#455 at b4c47c3][tp8] | 6.672 | 8 × 3 | 9.79603 | 242.87 |
| [32-port ring](grid.json) | 8.124 | 4 × 4 | 9.92884 | **239.46** |

The middle row quotes the pinned submission. [ring.py](ring.py)
reconstructs the bills and [tests](../../tests/python/test_parallel_ring.py)
cover the controls, layout, packet lifetimes, reductions and engine
search. The following checks isolate different parts of the $3.41 gap.

* With the **old serial test** on both, the smaller ring costs
  **$259.09** against $259.24. The previous ring cost $282.47 under
  the same rule.
* At **eight ports** on both, the ring costs **$241.39** against
  $242.87. The remaining $1.93 comes from feeding all 32 ports.
  The [test controller](bist/) schedules 8,697,744 commands. Its
  predictive cell area is charged separately from the controllers.
* The stock law charges one DRAM yield factor for the stack.
  Charge that factor per plane, using each entry's own test price,
  and **TP8 wins** at $273.14 against $300.81. The production ranking
  is sensitive to how losses across planes are correlated.

[old]: https://github.com/Neutize/lamport/tree/b7f35d350bca81fd0c8697c636e209e44dba67c1/experiments/parallel_ring
[tp8]: https://github.com/strongkeep-debug/lamport/tree/b4c47c31f18d5536fa29def375fbe696733c4492/experiments/split_rows

## Start at the edge of the logic die

Put four equal stacks at the corners of a square on an organic
substrate. Rotate each so that the two card edges face its two
neighbors. There is no diagonal hop. A 1 mm gap gives a 17.248 mm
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

## From 32 ports to 9,216 banks

Each stack holds four DRAM planes on one logic die. Two identical
horizontal bands contain 16 ports each. All dimensions below are µm,
inside the seal. Put each strip between two mirrored sets of banks.

~~~text
width    0.24 + 64 × 126.18 + 0.24                      = 8076
height   2 × (9 × 219.8 + 1 + 78 + 1 + 9 × 219.8) + 3.2 = 8076
strip    6 + 16 × 504 + 6                               = 8076
banks    2 bands × 2 sides × 9 rows × 64 columns        = 2304 per plane
~~~

Center the bands with 1.6 µm left at top and bottom. At 3 µm pitch a
504 × 78 field has 168 × 26 sites. Leave one site at each edge.
The 166 × 24 interior fits 12 × 24 groups of 13 sites. Each group
has four signals, four supplies, four returns and a spare. Populate
288 groups for 1,024 shared data signals and another 32 command and
control signals per plane. This assumes separate commands and
feed-throughs across the intermediate planes. [Wang et al., section
2.1](https://www.mdpi.com/2079-9292/12/5/1077) describe the hybrid
bond pitch. Via keep-out, power distribution and repair routes
would still have to fit.

Each port owns four adjacent columns in each of the nine rows,
36 mirrored pairs per plane. Number pairs by distance from the
strip, then by column. The longest Manhattan distance from a bank
center to its field center is 2,102.97 µm before routing detours.

Each bank holds 1,290 rows of 2,048 bytes. A mirrored pair supplies
one page. Page `p` uses port `p % 32` and stripe `p // 32`. Divide
the stripe by 144 for the physical row. On that row, cycle through
planes 0–3 with 18 pairs per plane, then cycle through them again
with the other 18. Each burst opens 36 banks for 72 KiB at a port.
After 144 stripes every bank has supplied one row. The capacity per
stack is `4 × 2304 × 1290 × 2048 = 24,347,934,720` bytes.

### A cold start for every burst

Follow the shared bus in [ATLAS, Fig. 3 and Table 3](https://arxiv.org/pdf/2604.08044#page=7).
Only one bank drives each 1,024-bit port at a time. The pin rate
comes from the 128 GB/s, four-high example in
[SK hynix, Hot Chips 26, slide 12](https://old.hotchips.org/wp-content/uploads/hc_archives/hc26/HC26-11-day1-epub/HC26.11-3-Technology-epub/HC26.11.310-HBM-Bandwidth-Kim-Hynix-Hot%20Chips%20HBM%202014%20v7.pdf#page=12).
At 1 Gb/s per pin, 128 B/ns takes 16 ns per bank and 32 ns per
page. Replicating that rate on 32 bonded buses with ATLAS controller
area is an extrapolation. A cold opening, including precharge,
takes 100 ns. It waits for both the previous transfer and space in
the destination queue. Simultaneous openings on all 32 ports require
enough current and local row drivers.

For **every** start offset a layer of 2,145 stripes has at most 121
openings. Budget two additional starts at reduction boundaries.

~~~text
2145 × 4096 / (2145 × 32 + 123 × 100) = 108.54855 B/ns per port
32 × 108 = 3456 GB/s of active service in Lamport
~~~

The replay charges actual stalls, barriers and refresh separately.
At the start of each of the two reductions per layer, refresh 33
groups on all ports in parallel, at 100 ns each. Walk a rotating
counter over `1290 × 4 × 2 = 10,320` groups including spares.
Two steps give 320 reductions and 10,560 refreshes. After a refresh
pay a cold opening even for an interrupted burst. Partly consumed
stripes stay in SRAM.

With one step of skew, three 10 ms steps stay inside the
[32 ms interval, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
This is a steady decode schedule. Stalls outside that schedule,
idle periods and prefill require a separate refresh mechanism.

### Capacity per stack

Lamport places 23,008,116,736 bytes in DRAM. Its FP8 accounting
includes four 4 KiB pages of norm coefficients per layer. The layout
reserves eight for BF16 norms and includes scales, padding and writes.

| Use | Stripes of 32 pages |
| --- | ---: |
| 80 layers × 2,145 | 171,600 |
| Untied vocabulary head | 2,004 |
| Metadata for both tables and the final norm | 2 |
| Input embedding | 2,004 |
| Append, nine stripes per layer | 720 |
| Unused | 70 |
| Available after reserving 65 physical rows | **176,400** |

The first 22 pages of each layer allow 32,768 bytes for two norms,
52,224 for FP32 scales per 128 × 128 weight block and 512 for fixed
K/V scales per request and KV head. Then come 52,224 weight pages
and 16,384 KV pages in packet order, with ten pad pages. Each
vocabulary table has 32,064 rows of 8,192 weights. Their
`2 × 251 × 64` FP32 scales and the final BF16 norm need 36 pages.

An append uses all 32 ports, one page per request. Mask a 512-byte
write into each page. Charge a full stripe and a cold opening for
each layer. Eight writes per page leave room for 72 further positions.
Only the **first** write and the 4,096-position scan are timed.
Lamport alone still fits at 4,189 and fails at 4,190. The physical
layout and replay make no claim at that longer context.

## Check the schedule without the planner

`python experiments/parallel_ring/ring.py` walks the 48 distinct
starting phases of the 80 layers and the output head. For a request
ending at page `k`, only generate write times through the stripe
containing `k`. A write can use time before the current instruction
if it already had a credit. A consumer cannot start until **all**
its pages have landed. This models a concurrent producer without
allowing it to overwrite live data.

* A 16-slot FIFO has 32 single-ported 4 KiB banks per slot. A stripe
  owns a slot until the last packet touching it finishes reading.
  Wait two ns for visibility in both directions. Ingress takes
  4,096 B/ns. Allow up to 4,096 B/ns of FIFO reads. No bank reads
  and writes in the same interval. No slot is reused across a layer
  boundary until the consumer has drained.
* Reserve another 3,072 B/ns for local traffic, 11,264 in all.
  Each queue bank reads or writes at 128 B/ns. The 512 banks
  have independent enables. Steering a page to a panel and forwarding
  partial sums must fit within the power, area and pipeline estimates.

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
| FIFO, current KV, control, both tables' metadata | 512 + 4 + 16 + 36 |
| Dense peaks including activations, intermediates and scales | 256 + 112 + 104 + 22 |
| Attention peaks including score, probability and value buffers | 128 + 32 + 64 + 32 + 16 + 32 + 2 + 22 |
| Reduction with incoming and outgoing chunks | 384 + 64 + 22 |
| Vocabulary output including exchange buffers | 128 + 104 + 52 |

The first row persists and the next four share memory. The high
water mark is 1,062 pages, below the 1,094 whole pages available
at 95% of 4.5 MiB. This is a manual reservation. The engine reports zero
bytes placed in scratch and charges weights and KV to the stacked tier.

## What sets the price

The hackathon scorer counts zero `assumed` silicon figures. Its
30 inputs include estimates. [prices.yaml](prices.yaml) gives the
sources and arithmetic. The rates in [machine.yaml](machine.yaml)
have `assumed` confidence. The following transfers matter most.

* [SK hynix](https://news.skhynix.com/en/1c-lpddr6-development-2026/)
  announced a 16 Gb 1c part. [SemiAnalysis](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
  projects **0.59 Gb/mm²**. The vendor announcement gives no die
  area. Following [#455][tp8], transfer that density to the full die.
  Retain 83% including local circuitry from the
  [Y52P floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis).
  This is larger than the cell area alone. It moves common functions
  to logic. Using binary Gb for DRAM capacity gives
  `1290 × 2048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰) = 27,690.82` µm²
  against 27,734.36 in one bank. That leaves 0.16% for rounding.
* The [TPUv4i MXU share](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf)
  gives 1.375 mm² per panel. At the separate
  [Tesla D1 clock, slide 13](https://hc2024.hotchips.org/assets/program/conference/day2/17_HC2024_Tesla_TTPoE_v5.pdf#page=13)
  one panel supplies 8.192 TFLOP/s. Both have to hold at once.
  The estimate gives the faster, smaller arrays no extra pipeline area.
* Use [ATLAS, Tables 3–4](https://arxiv.org/pdf/2604.08044#page=10)
  for two controllers of 16 ports each, one 3.67 mm² sequencer
  broadcasting a fixed schedule and three 1.25 mm² vector blocks.
  Retain `1.5 × (800 / 16 − 45.43) = 6.855` mm² for routing, conversion,
  common functions, repair and test access. Add 0.16 mm² for
  [the memory test logic](bist/README.md). A separate synthesis
  run for one sequencer and one lane replicated 32 times gives
  0.05440 mm² of cells on ASAP7. Allow 40% utilization and 10%
  extra before rounding up. There is no timing or routing signoff.
  The design has point-to-point paths in place of a general mesh.
  There is no place-and-route evidence that this allowance suffices.

| Logic item | mm² |
| --- | ---: |
| 26 panels | 35.750 |
| Controllers | 10.000 |
| Sequencer, vector and non-core share | 14.275 |
| Links | 3.660 |
| SRAM, 0.274 mm² per decimal MB | 1.293 |
| Memory test logic | 0.160 |
| Total / active area | **65.138 / 65.222** |
| Seal and guard on logic | 0.778 |
| Total / bonded footprint | **65.915 / 65.999** |

Keep 24 µm on every edge of both logic and DRAM for the seal.
[Dialog, US20200185337A1, Background](https://patents.google.com/patent/US20200185337A1/en)
gives about 20 µm. Allow the additional 4 µm as in #455. The 27th
panel would need another 1.375 mm² against only 0.084 mm² of slack.
The cost per device then rises even with the same DRAM capacity.

### Count whole bonded sites

Take the 80 µm midpoint of the conventional 60–100 µm region in
[ITRS 2011, Wafer Singulation, PDF p. 77](https://www.semiconductors.org/wp-content/uploads/2018/08/2011AP.pdf#page=77).
This is the lane between sites, separate from the two seals.
Use 3 mm of edge exclusion on all 300 mm wafers per
[Taouil and Hamdioui, DTIS 2012, p. 4](https://scispace.com/pdf/on-optimizing-test-cost-for-wafer-to-wafer-3d-stacked-ics-4u003512qc.pdf#page=4).
[DISCO, Fig. 8 and accompanying text](https://disco.co.jp/eg/solution/technical_review/doc/TR16-09_The%20effects%20of%20edge%20trimming_20160610.pdf#page=2)
recommends a 3 mm trim for oxide bonding. [Bensalem and Chabourel](https://nccavs-usergroups.avs.org/wp-content/uploads/2023/01/P26-SBensalem.pdf#page=2)
also report a 2 mm trim before bonding. None of these establishes
edge yield on five thinned wafers at this pitch. The table below
keeps the 5 mm case from AccelStack as a control.

For area `A` in mm² put `r = 147 / (√A + 0.08)`. The
[stock formula](../../docs/design/silicon-cost.md) gives
`floor(π × (r² − √2 r)) = 929` sites. Can those sites actually fit?
Center the streets on both axes. For positive integers `i, j` in
one quadrant include an entire pitch square if its outer corner
satisfies `8204² × (i² + j²) ≤ 147000²` in µm². Mirror about the axes.
There are 936 complete squares. Use only 929 for cost. A 3 × 4 group
uses 24.612 × 32.816 mm of the 26 × 33 mm field. This
geometry allows partial shots at the edge and omits the notch,
alignment marks and probe restrictions. Losing more than seven
positions would take the count below the model.

### How long to keep a stack on the tester

The stock model adds one tester charge per diced stack before
assembly. Keep the rate in [the earlier program][old]. Following
[Taouil, Lefter and Hamdioui, IDT 2013, MC5](https://doi.org/10.1109/IDT.2013.6727132),
put built-in self-test on logic. Here a shared timer drives a
generator and checker per port. Each port visits all four planes
in turn. The logic and external links get their own full interval.

As in [#455][tp8], reserve two intervals per plane divided by the
number of simultaneous ports, plus 1% of an interval per interface.
The reference is [Taouil et al., ATS 2010, Secs. III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6),
including their interconnect ratio and six seconds for a 50 mm² die.
Transferring seconds per area and assuming linear parallelism are
proposals. Index only the tester rate by the
[BLS annual US CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm)
from 2010 to 2025.

~~~text
Seconds per interval   6 × 65.999376 / 50 = 7.91992512
Intervals              1 + 2 × 4 / 32 + 4 / 100 = 1.29
USD per tested stack   1.29 × 7.91992512 × 0.0382 × 321.943 / 218.056
                       = 0.576216, rounded up to 0.58
~~~

The [RTL, reproduction and fault checks](bist/README.md) are a
separate test of that time assumption. At 200 ns per 4 KiB command
including turnaround, the arrays take **1.763688 s** of 1.979981 s
and the interfaces take **0.114149 s** of 0.316797 s, including
refresh. The array allowance breaks at **227 ns**. The tester
reads sticky status bits. No page data has to cross the host link.
The estimate assumes that the remaining probe, scan, diagnosis and
setup work fits the budget. It is not an ATE quote.

| Test policy, USD/card | Ring, 3 mm | TP8, 3 mm | Ring, 5 mm | TP8, 5 mm |
| --- | ---: | ---: | ---: | ---: |
| Before test | 236.16 | 237.24 | 243.02 | 243.82 |
| Serial, 1 + 2 per plane | 259.09 | 259.24 | 265.96 | 265.81 |
| Three intervals on each | 243.84 | 246.73 | 250.71 | 253.30 |
| Eight ports on each | 241.39 | **242.87** | 248.26 | 249.45 |
| All ports, 32 and 24 | **239.46** | 241.30 | 246.33 | 247.88 |
| Flat $10 per stack | 293.06 | 341.49 | 299.93 | 348.07 |

Bold marks the two submitted policies. The controls change tester
occupancy or edge clearance alone. The all-port calculation for
TP8 assumes a hypothetical 24-lane implementation without charging
extra area or claiming equivalent fault coverage. The flat rate
uses the midpoint of the [Silicon Analysts KGD estimate](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026).

Logic yield is 0.94250 and the stock DRAM factor is 0.92498.
With `0.95⁴ × 0.99` this gives 0.70298 combined yield. Divide
`(9500 + 4 × (5992 + 1000)) / 929 + 0.58` by that yield. On
four stacks, wafers and bonding cost $229.49 and screening costs
$3.30. Organic packaging adds $6.67. Round once on the total.

### How much does the layout depend on the estimates?

Change one assumption at a time. [ring.py](ring.py) recomputes
a bounding square and reprices the tester time at the new area.
For each bond pitch, repack whole 13-site groups with the same
one-site rim. Increase bank width and height in 0.1 µm
steps from the nominal values, with aspect ratios at most 2:1. Keep the nominal
minimum bank, strip and guard dimensions. These are price controls
only. Moving a bank would require checking routing and timing again.

| Change | Side, µm | USD/card |
| --- | ---: | ---: |
| Previous density, `16 × 1.30 / 37.47` | 8,368 | 256.50 |
| Keep 100% of the full-die footprint per bit | 8,899 | 295.56 |
| Increase pitch to 4 µm | 8,240 | 247.40 |
| Keep the previous 15 mm² controller budget | 8,423 | 260.13 |
| Double controller area to 20 mm² | 8,717 | 281.91 |
| Add 10% to the MAC area | 8,338 | 254.23 |
| Reserve an additional 6.6 mm² for routing | 8,518 | 267.03 |

The previous density combines [TechInsights on Y52P](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
with [Micron’s 1γ brief](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1).
Whether the ring has any price advantage depends in particular
on controller area at the higher rate. At the previous density
even the nominal controller estimate gives a higher cost than
the pinned entry at the newer density.

### Heat and timing limits

Lamport gives **99.42232 W per stack**, about 1.51 W/mm².
Keep the 11.71 W idle estimate from a larger 8.144 mm draft.
The direct area scaling at 8.124 mm would give 11.67 W.
Using [DeepStack, section III](https://arxiv.org/pdf/2604.04750#page=6)
gives `R = 0.56 + 4 × 0.01 = 0.60` K/W. At 20 °C ambient the
85 °C junction limit allows 108.33 W. At 25 °C the estimate is
84.65 °C. A 30 °C inlet takes it to 89.65 °C.

Cooling is a condition of this design. Scaling the 100 mm² reference
resistance inversely with footprint would give 110.38 °C even at
20 °C. At 25 °C inlet with a separate 10 K hot-spot reserve, the
whole path through the stack and cold plate must meet
`50 × 65.999376 / 99.42232 = 33.19` mm² K/W. The scorer excludes
the board and cooler.

* At 0.88 pJ/bit on all 4,096 GB/s of raw DRAM traffic, add `8 × (4096 × 0.88 − 3456 × 0.77) / 1000` W
  to the stock result. This gives **106.97 W**. At 25 °C inlet it
  would miss the junction target even at 0.60 K/W.
* Using the separate BF16 multiply and FP32 add energies in
  [Jouppi et al., Table 2](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=3)
  gives `(0.210 + 0.380) / 2` pJ/FLOP. That would give **118.80 W**,
  over the cap even at nominal memory energy.

Lamport applies efficiencies and bulk service rates. The replay
schedules packets and waits for each transfer. Each model must
meet the target separately. In particular, at 41 ns per page
the replay misses even if the bulk model passes. At 1.95 GHz the
failure is the other way around. A dash marks an unchanged input
or a check specific to one model.

| Change | Engine ms | Replay ms |
| --- | ---: | ---: |
| Nominal | 9.92884 | 9.461324 |
| 40 ns per page (0.8 Gb/s), 89 GB/s per port | 9.92884 | 9.881842 |
| 41 ns per page, 87 GB/s per port | 9.99460 | 10.026908 |
| Three slices per edge | 10.11089 | 9.653762 |
| 85% payload | 9.96097 | 9.495731 |
| 1.95 GHz | 10.13732 | 9.637419 |
| 1.98 GHz | 10.01097 | — |
| Eight slots | — | 9.899180 |
| 150 ns refresh | — | 9.518008 |
| 110 ns opening and refresh | — | 9.463534 |

The two slower page controls use the same 123-opening bound,
rounding the active GB/s per port down. Timing controls change
one engine rate at a time and hold area fixed. A four-stack design
with fewer than 26 panels fails the target at nominal clock.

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

The [optional hardware checks](bist/README.md) need separate tools.
The planner and Python tests do not need them.

Prepared and tested by OpenAI Codex for Neutize.
