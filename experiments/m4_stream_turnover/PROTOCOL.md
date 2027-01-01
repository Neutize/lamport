# How quickly can a caller reuse a slot?

[Challenge 1 registration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8281345751).
Freeze before looking at timings. Use Lamport 023d9a9f98adaa254d6fbec25b0dac2abccb7363.
This is separate from [#370](../m4_pro_prompt_mix/README.md), where clients ran to
completion. One device, no offload, no changes to Lamport or the serving engine.

## Score first

Use the earlier public **vLLM** calibration and machine as published in
[m4_pro_prompt_mix](../m4_pro_prompt_mix/) with the same machine, model, and
engine stack. The new measured BF16 profile has a synchronous MLX calibration
but no bundled public vLLM fit for that name. Check the exported arguments
against that profile both with its own fit and without calibration. No refits.

| Fixed input | Value |
|---|---|
| Hardware | One 20-core M4 Pro GPU, 48 GiB, AC power |
| Serving | Qwen3-1.7B-Base, BF16, vLLM 0.35.0+cpu and vLLM Metal 0.35.0 on MLX GPU |
| Plan | 4 clients, mean context 128, max length 2048, 2 GiB KV per server |
| Stock bench | 96 input IDs, 64 new tokens, 4 warm-up and 128 timed requests, seed 732401 |
| A / B | Vendor default / planner, expected sequence limits 256 / 4 |

Only the **first valid** stock A then B is scored. Run B then A once for order
sensitivity. No custom counters, prompt tail, cutoffs, or changes to prefix
caching in either stock run. Retain both results even if their signs disagree.
Use stock `score.py bench`. Its interval resamples within a run. Two starts do
not estimate run-to-run variability. Forward and reverse must use matching
seeds if the forward run needed a retry.

## Separately, replay client turnover

A closed-loop throughput test rarely has a fifth caller fighting for four
slots. Can the next caller get text sooner if one of the four leaves? Does
knowing the short budget up front buy more than closing a connection?

1. Open five loopback HTTP connections. Release four clients together. The
   same predetermined stream (client 0) is the target, even if it starts last.
   Three guards run to 64 tokens. All prompts have 96 IDs. In this diagnostic
   only, end each random prompt in a short counting sequence to encourage
   visible text. Disable prefix caching so the same prompts can recur without
   getting a free prefill. Use greedy decoding and ignore EOS.
2. Trigger a waiting fifth client on the first target event reaching **8
   cumulative returned token IDs**. In **short** request 8 up front. In
   **cut** request 64 and shut the socket in both directions at this event
   before notifying the follower. In **full** read all 64. In all three,
   dispatch without waiting for a usage event or a terminal frame. The
   follower asks for 16. Keep any overshoot, late starts and early releases.
3. Time the follower from that eighth-ID event through its first nonempty
   text fragment, including dispatch and shutdown. Record ID and text clocks
   separately. Cap at 5 seconds for the primary calculation, assigning 5
   seconds to a complete stream with no text. Show the count affected,
   uncapped finite latencies, and a first-ID sensitivity check. No trimming.
   The time origin is an application event, not a synchronized GPU step.
4. Scrape metrics only outside waves. Require two equal idle snapshots at
   least 150 ms apart and at least four normal completions (five outside
   cut). Record all finish reasons even when an abort is absent. Keep the
   scheduled context and decode counts per iteration using vLLM's standard
   iteration logger. Check total prompt work, preemptions, cache hits and
   continuity. The extra scheduled decode tokens in cut minus short are a
   **whole-wave contrast**. They include work in flight, cannot be assigned
   to a kernel or timed relative to the close, and need not appear in API
   generation counters. Never infer hardware execution from an abort count.

## Fixed design and analysis

See [turnover.py](turnover.py) for the executable schedule. Each block has
two fresh, sequential server launches. Each launch runs one warm-up full wave
then three triples of short, cut, full. The triples rotate all three ordinal
positions. The six possible starting permutations each occur twice in the
12 main blocks. Within each triple and across its two launches, all conditions
share the five prompts. Different triples have disjoint seeds. Use the mean
over three measured repetitions per condition per launch. Preserve warm-ups
separately. Never treat 5 streams, 3 repetitions, or individual tokens as
independent blocks.

The one primary contrast in milliseconds is the mean over 12 restart pairs of

    (full − cut) at B minus (full − cut) at A.

Positive means stopping saved more waiting time under the four-slot plan.
Predict a positive contrast. Assign exactly three AB orders per six consecutive
main blocks, chosen using Python Random seed 731977. Use the two-sided exact
randomization test over all 400 assignments for the sharp null of no arm
effect on the within-launch contrast. It assumes no carryover between fresh
servers. Require p < 0.05, a positive mean in each launch order and a mean
of at least 50 ms to call this a useful incremental effect on this workload.
The 50 ms bar is a design choice, not a perceptual standard. Report a 95%
percentile interval by resampling paired block contrasts within each half
(20,000 replicates, seed 48127), plus every block and leave-one-out means.
The interval describes repeatability on this host. It is not a fleet estimate.

Show cut minus short at both settings, server queue sums, response prefix
agreement, scheduler work, guards still active at the trigger, and the time
from dispatch as diagnostics. Check four instrumented same-arm sham pairs
(AA, BB, BB, AA) and two additional AB/BA pairs without iteration logging.
Report sham second-minus-first differences and the quiet interactions
separately, without pooling. Flag disagreement if either quiet interaction
has opposite sign or a sham magnitude reaches the absolute main estimate.
No secondary significance claims.

## Failures and scope

Pause between blocks for power or memory pressure. Never discard a valid
slow run. Missing requests, HTTP/protocol errors, startup failures, incomplete
normal lengths, inconsistent launch settings or broken instrumentation
invalidate a run. Stock additionally requires zero bench warnings. Allow
at most two stock retries per direction, increasing the original seed by
one per invalid attempt. For diagnostics, allow one full repeat of an invalid
block with identical prompts and order. Log every failure, including partial
work, and stop confirmatory inference if any main block stays incomplete.
Correct collection bugs explicitly in the history. No changes to the question,
contrasts, scores, orders, or stopping rules in response to observations.

This tests one artificial fifth arrival on one dense checkpoint. It does
not establish effects at other traffic levels, for public networks or MoE,
and cannot estimate savings in dollars or energy. OpenAI Codex designed and
implemented this experiment for Neutize with authorization.
