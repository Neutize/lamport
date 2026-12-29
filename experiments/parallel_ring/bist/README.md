# A page test with one checker per port

[Back to the design and prices](../README.md) · [RTL](bist.v) ·
[Command reference](oracle.cc) · [Fault checks](check.v) ·
[Mapping](map.sh) · [Area audit](area.py)

Can one tester site screen the memory on a four-plane stack in
**2.297 s**? In a fixed-slot model it can, with **0.419 s** to spare
across the array and interface phases. The stack also gets 7.920 s
for logic and external I/O. The timer below does not schedule that
part. All three are occupancy budgets, with no credit for early exit.

The comparison uses the tester policy in
[#455 at b4c47c3](https://github.com/strongkeep-debug/lamport/blob/b4c47c31f18d5536fa29def375fbe696733c4492/experiments/split_rows/screen/README.md).
Thanks for the coordinate and wire checks and for separating the
interface allowance. This implementation drives 32 ports with one
sequencer, staggers the selected plane across ports and keeps the
full-width address and data tests on the logic die.

## Contract with the memory controller

Use a 500 MHz clock. On `issue`, each port selected by `mask` accepts
one 4 KiB command. Port `p` addresses plane `(rotation + p) % 4`.
Divide `page` by 36 for the physical row, taking the remainder as
the mirrored pair within that port. Thus each port names all 46,440
pages of a plane including spare rows. Every all-port slot addresses
eight ports per plane, four in each horizontal band. No two commands
share a vertical bus. At full rate the burst demand is 2,048 GB/s,
half the raw bus budget used for decode.

| Ticks | Elapsed time | Work |
| --- | ---: | --- |
| 0–49 | 100 ns | Accept, precharge and activate |
| 50–81 | 64 ns | Send or check 32 beats of 1,024 bits |
| 82–99 | 36 ns | Drain comparisons, allow turnaround, check acknowledgement |

The timer issues `prepare` two clocks before each beat. Every lane
registers the pattern twice, records mismatches by 32-bit slice
and reduces those bits into a sticky failure flag. Missing read
data or a missing acknowledgement on tick 99 also sets the flag.
The tester can read the flags after `done`. A bad response cannot
stall other ports. No scan path, repair controller or PHY is in
the RTL. The memory port has to meet this fixed latency.

## Operations

1. Run a six-element march. Write the background, sweep up reading
   and inverting, sweep up reading and restoring, repeat those two
   sweeps downwards, then read the background. Each read/write pair
   stays at one address. This is ten accesses per page. Use all-zero
   and alternating-bit backgrounds and perform both passes twice.
2. Write a tag on **all** pages before reading any. Each 64-bit word
   holds a 32-bit tag and its complement. Concatenate the page (16),
   port (5), plane (2), beat (5) and word index (4). Invert and repeat.
   Aliased addresses that map to the same storage can no longer
   silently return the one uniform background.
3. Walk a one and a zero separately over the 1,024 lines, writing
   and reading page zero of each port and plane. Only that port is
   enabled. Then write and read all ports together for each rotation
   and polarity. For a given line the first 16 beats are the bits of
   `1024 × port + line`, low first. The other 16 are their complements.
   This gives 32,768 distinct signatures, each with 16 ones. A wired-AND
   or wired-OR between unequal lines changes at least one sample in
   a simple digital read-path model.

Four marches plus tags use `44 × 4 × 36 × 1290` slots. The walk uses
`32 × 4 × 2 × 1024 × 2`, the simultaneous signatures another 16.
After each 65,536 slots or the end of either phase, issue a full
refresh sweep. Each group refreshes the same row, plane and half
of the pairs on all ports, as in decode. Spend 50 ticks on each
of 10,320 groups. The longest gap between equivalent group refreshes
is `65536 × 200 + 10320 × 100` ns or **14.1392 ms**, below 32 ms.

| Work | Slots | Sweeps | Seconds | Allowance |
| --- | ---: | ---: | ---: | ---: |
| Arrays | 8,173,440 | 125 | 1.763688 | 1.979981 |
| Interfaces | 524,304 | 9 | 0.114149 | 0.316797 |
| Total | 8,697,744 | 134 | 1.877837 | 2.296778 |

Holding refresh fixed, 226 ns per command takes 1.976197 s for
the arrays. At 227 ns it takes 1.984371 s and misses that budget.
This sensitivity changes the slot duration in [ring.py](../ring.py).
The actual timer uses 200 ns. Refresh current, thermal limits,
power-on training and timing across the stack still need measurement.
In particular, symmetrical faults on write and read can cancel.
This is not a production coverage claim.

## Reproduce in a scratch directory

Use a fresh copy of this folder. None of these tools are required
by Lamport. I used Icarus Verilog 13.0, a C++17 compiler, Python 3.14
and `yowasp-yosys==0.72.0.0.post1310` (Yosys 0.72, fef57373c). The
first two checks need no process library. Leave assertions enabled.

~~~sh
iverilog -g2012 -Wall -s check -o rtl.out bist.v check.v
vvp rtl.out

YOWASP_MOUNT="/work=$PWD" yowasp-yosys -Q -p '
    read_verilog -sv /work/bist.v
    hierarchy -top ring_order
    proc
    opt
    write_cxxrtl /work/order.cc
'
pkg=$(python3 -c 'import pathlib,yowasp_yosys as y; print(pathlib.Path(y.__file__).parent)')
c++ -std=c++17 -O2 -I. -I"$pkg/share/include/backends/cxxrtl/runtime" oracle.cc -o oracle
./oracle
~~~

* [check.v](check.v) exercises a 1,024-bit lane and one memory
  model at port 19 with the real slot, two pages per plane, a block
  every seven commands and three refresh groups. It checks 352 array
  commands and 51 sweeps through the transition to the serial walk.
  A second instance checks 5,127 cases, including the 1,024 possible
  single-bit read corruptions, a lost acknowledgement and a missing
  data beat. It also checks that a disabled lane ignores bad inputs.
* [oracle.cc](oracle.cc) checks the full-size order at command
  boundaries against independent loops. It checks **8,173,440 array
  and 524,304 interface slots**, both end markers and the idle mask
  after retirement. This runs one clock per command, skipping the
  fixed delay and refresh clocks that the first test covers.

## Predictive area

Use the RVT typical libraries from [OpenROAD-flow-scripts at
b57f399](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/b57f399ddc169b18491ebf8d9550a790b1b0c3bb/flow/platforms/asap7/lib/NLDM).
Unpack the two gzip files. [area.py](area.py) checks SHA-256 on
all three unpacked inputs before synthesis. No library is bundled.

| File at that revision | Local name |
| --- | --- |
| `asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz` | `lib/SIMPLE.lib` |
| `asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz` | `lib/INVBUF.lib` |
| `asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib` | `lib/SEQ.lib` |

~~~sh
sh map.sh
sed 's/^module ring_lane (/module reference_lane (/' bist.v > ref.v
iverilog -g2012 -Wall -s check -o cells.out ref.v mapped.v check.v
vvp cells.out
~~~

[map.sh](map.sh) maps with ABC, using only simple gates, inverters,
buffers and sequential cells. It keeps state names for matching.
ABC warns about a missing buffer and inverter while reading SIMPLE
alone. INVBUF is appended before mapping. The separate counter reads
each cell type from JSON, ignores only Yosys hierarchy metadata and
rejects any type absent from the pinned libraries. Use `sh map.sh yosys`
for a native build. Different builds or mapping options can change area.

| Module | Cells | Cell area, µm² | Multiplicity |
| --- | ---: | ---: | ---: |
| Shared timer including order | 880 | 79.169400 | 1 |
| Lane with variable port number | 16,275 | 1,697.432760 | 32 |

One stack needs **54,397.01772 µm²** of mapped cells. At 40%
utilization and another 10% overhead that gives 149,591.80 µm².
Charge **0.16 mm²**. This allowance requires at least 37.4%
utilization for that overhead. It excludes clock tree and detailed
wiring verification. The test runs at half the data beat rate of
decode. No delay, signoff power or process equivalence to a foundry
N7 library is implied.

The mapping check reimports the Liberty cell functions. Yosys
proves 209 timer and 4,613 lane equivalence points with no remaining
points. Induction checks that the circuits stay in agreement once
synchronized. It does not establish initial synchronization. The
last two commands compile the mapped lane with the original timer
and repeat the reset and fault tests.

For the [ASAP7](https://github.com/The-OpenROAD-Project/asap7) process and library, see
[Clark et al., Microelectronics Journal 53, 105–115 (2016)](https://doi.org/10.1016/j.mejo.2016.04.006)
and [Vashishtha, Vangala and Clark, ICCAD, 992–998 (2017)](https://doi.org/10.1109/ICCAD.2017.8203889).
