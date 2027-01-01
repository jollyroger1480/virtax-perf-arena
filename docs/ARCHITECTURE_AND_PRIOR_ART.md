# Architecture and prior art

`virtax-perf-arena` borrows ideas from research on microVM snapshots and from virtual machine timing tests,
and applies them to comparing performance patches on Virtax.

## Where the ideas come from

| Source | Idea | Use here |
|---|---|---|
| Catalyzer (ASPLOS '20) | Start sandboxes by cloning one that is already initialized | One golden machine is captured as a Point, and every candidate is forked from it |
| REAP (ASPLOS '21), FaaSnap (EuroSys '22) | Load the working set before it is needed, to avoid slow page faults after a restore | The golden machine compiles the source and runs the benchmark once before it is captured |
| [deterministic-vmm](https://github.com/hashbrowncipher/deterministic-vmm), [BetterTiming](https://github.com/SamuelTulach/BetterTiming) | Check the clock and timer behavior of a virtual machine before trusting its timings | `bench-virtax` reports the clocksource, backward jumps, timer jitter, and syscall and page-touch cost for host and guest |

## Keeping other work out of the measurements

- Boot disks for the forks are copied in parallel before the candidates start.
- One benchmark is measured at a time by default (`--bench-slots 1`), even when candidates are prepared in
  parallel.
- Forks are removed after all measurements are done, so their disk writes do not overlap a benchmark.
- Warmups and measured runs happen in one exec call, so the round trip is not part of each sample.
- `--interleave` alternates baseline and candidate samples, so slow drift on the host affects both.

## Why results need a noise threshold

The same code timed twice gives two different numbers. In the canary run listed in the README, two forks
running identical code differed by 0.82%, and five samples each could only resolve differences of about 5%.
A 2% "win" from that setup means nothing.

The gate therefore reports `PASS_PROMOTE` only when a candidate is correct and faster by more than the
resolution. A correct candidate inside the resolution gets `UNDECIDED_TO_BARE_METAL`: measure it again with
more runs or on a quiet physical machine.
