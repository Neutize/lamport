# A four-stack card with two short, opposite ring streams

**$282.47 per card at 9.92884 ms per decode step.** The stock engine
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
| [Previous ring](https://github.com/Neutize/lamport/tree/97f9977d6e661ff626035e82ef6ea68add164d0c/experiments/parallel_ring) | 4 | 212.992 | 326.34 | 9.92884 |
| [#455, revised](https://github.com/strongkeep-debug/lamport/tree/bcd6634a2122639e9751c9366c0cac8aa34d1e55/experiments/split_rows) | 2 | 417.792 | 315.93 | 9.86759 |
| [Parallel ring](grid.json) | 4 | 212.992 | **282.47** | 9.92884 |

The two ring entries use identical machine files. The revised #455
prompted the seal and street checks. Its machine and prices reproduced
its published sizing file byte for byte. Here is what changed in
the ring price, one input at a time. Each row carries the previous
changes forward.

| Ring, 4 stacks | Complete sites charged per wafer | USD per card |
| --- | ---: | ---: |
| Original, 8.388 mm side, 200 µm street, 5 mm edge, $10 test | 820 | 326.34 |
| Add the seal, 8.436 mm side | 811 | 329.77 |
| Use an 80 µm street | 835 | 322.15 |
| Trim 3 mm from the wafer edge | 859 | 314.95 |
| Budget 76.86 seconds on the tester per stack | 859 | 282.47 |

**The ordering depends on the test contract.** Give both designs
a 3 mm edge exclusion and charge the historical $10 per stack.
The ring costs $314.95 and the revised two-stack card costs $307.82.
Scale tester time with silicon area instead and the same comparison
becomes $282.47 vs $301.95. The [test budget](#how-long-to-keep-a-stack-on-the-tester)
shows the intermediate numbers and the case where every part needs
a second pass.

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
neighbors. There is no diagonal hop. A 1 mm gap gives a 17.872 mm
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
| Total / active area | **70.265 / 70.359** |
| Seal and guard on logic | 0.808 |
| Total / bonded footprint | **71.073 / 71.166** |

As in the [new TP2 layout](https://github.com/inferphysics/lamport/pull/455),
allow 24 µm on each side for a seal around the active square.
[Dialog, US20200185337A1, Background](https://patents.google.com/patent/US20200185337A1/en)
gives about 20 µm. Price the extra 4 µm per side and include
the whole rim in both the logic area and the memory denominator.
The allowance on logic matters for the first larger compute point.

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
`floor(π × (r² − √2 r)) = 859` sites. Can those sites actually fit?
Center the streets on both axes. For positive integers `i, j` in
one quadrant include an entire pitch square if its outer corner
satisfies `8516² × (i² + j²) ≤ 147000²` in µm². Mirror about the axes.
There are 872 complete squares. Use only 859 for cost. Three pitches
take 25.548 mm, so a 3 × 3 group fits the 26 × 33 mm field. This
geometry allows partial shots at the edge and omits the notch,
alignment marks and probe restrictions. Losing more than 13
positions would take the count below the model.

### How long to keep a stack on the tester

The stock cost model charges one test per diced stack before
attach. My [initial comparison](https://github.com/inferphysics/lamport/issues/39#issuecomment-8152141896)
held wafer and test prices fixed. This follow-up keeps all three
wafer prices and compares two ways to buy that test.

1. Use $10 per stack, the midpoint of the
   [Silicon Analysts KGD estimate](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
   of $5–15 per chiplet. The charge per card doubles before yield
   when moving from two stacks to four.
2. Price a fixed program per stack from tester occupancy. For the
   submitted grid use the tester model of [Taouil et al., ATS 2010,
   Secs. III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6).
   It budgets 6 s per reference die, 50 mm² in the reference
   process, at $0.0382 per tester second. I project a constant
   0.12 s/mm² at equal test parallelism. Index only the historical
   tester rate to 2025 dollars via [BLS annual US CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
   The ratio accounts for currency erosion, leaving tester
   throughput and fault coverage as separate risks.

Test after stacking. Give each of the five dies one full interval.
Give each of the four bond interfaces another full interval for a
data-path check and re-reading the plane above it. Skip no intervals
on a failed part. This is our program. It makes no use of a short
interconnect multiplier or of pre-sorted wafers.

~~~text
Seconds per interval    6 × 71.166096 / 50 = 8.53993152
Intervals per site      5 + 4 = 9
USD per second          0.0382 × 321.943 / 218.056
USD per tested stack    4.33482, rounded up to 4.34
~~~

Use spare rows too. For each plane, test one port at a time.
At every 4 KiB location start with a background write. Traverse
upwards reading and inverting, then reading and restoring.
Repeat both operations downwards and finish with a background
read. This is ten accesses per location. Run it with a uniform
and a checkerboard background. Charge 164 ns each for a cold
open and 4 KiB transfer, even on a consecutive access. After
at most 15 ms of full accesses spend 992 µs refreshing all
9,920 groups. The last block includes a full refresh too.

* `48 × 25 × 1240 × 20` operations take 5.204032 s per die.
* Across one boundary exercise the 1,024 bus lines per port with
  a walking one and a walking zero. Write then read a full page per
  pattern. This takes 0.035220 s over all 48 ports. Even repeating
  the entire array sequence fits into that same interface interval.
* Reuse the controller, counter and local comparison logic. The
  tester supplies patterns and reads status. At 12 GB/s the host
  cannot run continuous full-width array traffic. This requires
  local generation and comparison. Logic scan, probe contact,
  repair, loading, margins for writes and turnaround, fault
  coverage and retest all need validation. The traffic check
  does not establish a production test time.

All grid points pay for the same screening program. Above 26
panels the logic can grow beyond the memory footprint. Extending
test time with that growth could only raise those losing prices.

| Same rules for both cards | Ring, 3 mm | TP2, 3 mm | Ring, 5 mm | TP2, 5 mm |
| --- | ---: | ---: | ---: | ---: |
| $5 flat | 286.25 | 291.87 | 293.45 | 299.99 |
| $10 flat | 314.95 | 307.82 | 322.15 | 315.93 |
| $15 flat | 343.65 | 323.76 | 350.85 | 331.88 |
| One screen, $4.34 / $8.16 | **282.47** | 301.95 | 289.66 | 310.07 |
| Two full screens, $8.68 / $16.32 | 307.38 | 327.97 | 314.57 | 336.09 |

The TP2 control uses the 11.568 mm square from #455. The four
separate 8.436 mm stacks need less tester time *per stack*, owing
to their smaller area. Their combined area actually exceeds that
of the two large stacks by 6.36%. The ring saves money on wafer
utilization and yield. A supplier's fixed charge can change which
design wins. With 3 mm of edge exclusion there are two cases.

* If a flat fee replaces all tester time, TP2 wins above about
  $7.20 per stack.
* If the supplier charges by area and adds a handling fee per
  stack, each extra dollar adds $5.74 to the four-stack card and
  $3.19 to TP2 after yield. With $5 of handling the totals are
  $311.17 and $317.89. TP2 takes the lead between $7.63 and $7.64
  of handling. These two cutoffs answer different pricing questions.

Per ring site logic yield is 0.93815 and the DRAM factor is
0.92119. Multiply by `0.95⁴ × 0.99` for 0.69687 combined yield.
The raw charge is `(9500 + 4 × (5992 + 1000)) / 859 + 4.34`.
After yield, four stacks cost $250.37 in wafers and $24.91
in test. Packaging adds $7.19. If each DRAM plane pays independent
yield loss, the ring costs $359.34 and TP2 costs $445.11 at
the same 3 mm edge with area-based screening.

### Would another plane help?

Even with no bond strips, the four-plane array floor is 67.8971
mm². For `n` planes keep the byte count and charge at least
`max(70.265204032, 67.897134634 × 4 / n)` mm² per stack.
Include the 48 µm total seal allowance on top of the square root
of that area. With the same screen rate and one more pair of
intervals per additional plane, the two-, three- and five-plane
bounds are $354.56, $293.50 and $351.51. Even allowing the
five-plane case an undersized 8.112 mm total side gives $321.92.
These are cost bounds without a schedule for the other depths.

`enclosure` searches integer bank dimensions at aspect ratios up
to 2:1 and integral rows of 13-site groups. Keep the edge guards
and at least the nominal active side. Add the seal on both edges.
Repacking would need a fresh wire, timing and thermal check.
Vary one item at a time.

| Change | Side, mm | USD/card |
| --- | ---: | ---: |
| 1.25× density gain | 8.598 | 295.06 |
| 1.20× density gain | 8.772 | 309.17 |
| Start with the full 1β die at 1.30× | 9.234 | 348.52 |
| 4 µm pitch | 8.523 | 289.19 |
| Double SRAM area | 8.525 | 289.52 |
| 10% more panel area | 8.642 | 298.62 |
| Add a 6.6 mm² network | 8.816 | 312.73 |

### Heat and timing limits

Peak power per stack is 94.454 W, about 1.33 W/mm². Applying
[DeepStack, section III](https://arxiv.org/pdf/2604.04750#page=6) gives
`R = 0.56 + 4 × 0.01 = 0.60` K/W. At 20 °C ambient the 85 °C
junction limit permits 108.33 W. At 25 °C the predicted junction
temperature is 81.67 °C. At 30 °C it reaches 86.67 °C.

**Cooling is a condition of this design.** Scaling the 100 mm²
reference resistance inversely with area would give 99.63 °C
even at 20 °C. With a 25 °C inlet and a separate 10 K hot-spot
reserve, the entire thermal path must fit within
`50 × 71.166096 / 94.454432 = 37.67` mm² K/W. This is a target
for a cold plate and stack together. The scorer excludes the
cooler and board. At 0.88 pJ/bit on all 3,072 GB/s of raw DRAM
traffic the estimate rises to 98.64 W. With the separate BF16
multiply and FP32 add energies of Jouppi et al., Table 2,
`(0.210 + 0.380) / 2` pJ/FLOP would give 113.84 W and exceed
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
