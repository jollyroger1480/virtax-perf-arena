# virtax-perf-arena

[![CI](https://github.com/jollyroger1480/virtax-perf-arena/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jollyroger1480/virtax-perf-arena/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jollyroger1480/virtax-perf-arena?color=22c55e)](https://github.com/jollyroger1480/virtax-perf-arena/releases/latest)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

![Buccaneer Salvage — Cap'n Jules](assets/hero.jpg)

**Support and links.** Free to use. If it saved you time, a tip is welcome but never expected.

- Tip (Cash App): [$jollyroger1480](https://cash.app/$jollyroger1480)
- Bitcoin: `bc1qydycnf5pjhez5d0mrgmmumyv2g5nc63mwet89j`
- eBay store: [Buccaneer Salvage](https://www.ebay.com/str/buccaneersalvage)
- YouTube: [@BuccaneerSalvage](https://www.youtube.com/@BuccaneerSalvage)
- X: [@jollyroger1480](https://x.com/jollyroger1480)

[![Virtax Perf Arena v0.9.2 Arcade Demo (click to watch)](assets/arcade-demo-poster.jpg)](https://youtu.be/9M3sC5gO2gA)

*44-second 1080p Arcade Demo — [Watch on YouTube](https://youtu.be/9M3sC5gO2gA) or [download MP4](https://github.com/jollyroger1480/virtax-perf-arena/releases/download/v0.9.2/virtax-perf-arena-v0.9.2-arcade-demo.mp4).*

Evaluates candidate performance patches in isolated copy-on-write microVMs on a
[Virtax](https://pypi.org/project/virtax/) cluster, and shows the cluster and the results on a live
dashboard. It also measures how much timing noise a microVM adds compared with bare metal.

One golden microVM is booted, seeded with the source tree and captured as a `Point`. Every candidate
then runs in its own fork of that Point, so all candidates start from the same memory and disk state,
and a broken one cannot affect the others.

Requires Python 3.11 or newer. The results below were measured on a Virtax v0.1.21 cluster; the test suite
runs against version 0.1.30 of the Python SDK.

## Quickstart

Install from a source checkout. The demo suite is read from `examples/`, so use an editable install:

```sh
pip install -e '.[dev]'
export VIRTAX_API=198.51.100.1        # a control node: name or IP address, no port
export VIRTAX_API_KEY=...         # your API key

virtax-arena status               # check that the cluster answers
virtax-arena demo                 # run the demo patches
virtax-arena serve                # dashboard on port 8740
```

| Command | What it does | Main options (defaults) |
|---|---|---|
| `--version` | Prints the version | |
| `status` | Prints version, totals, nodes, machines and points | `--json` |
| `demo` | Runs the demo suite, prints a table and saves JSON | `--cpus 1 --memory 512 --runs 5 --concurrency 2 --out results/latest_arena.json` |
| `variance` | Compares microVM and bare-metal timing, prints Markdown and saves JSON | `--iterations 7 --fork-trials 3 --out results/latest_variance.json` |
| `canary` | Times the same code in two forks, alternating, to measure the noise floor | `--iterations 15 --out results/latest_canary.json` |
| `gate` | Tests and times candidates, then decides which to promote (`--demo`, `--spec` or `--patch-dir`) | `--runs 5 --noise-floor 1.5 --out results/latest_gate.json` |
| `bench-virtax` | Compares host and guest timers, syscalls and page touches, and times concurrent forks | `--scales 1,2 --out results/latest_virtax_bench.json --md results/latest_virtax_bench.md` |
| `serve` | Serves the dashboard | `--host 127.0.0.1 --port 8740 --results-dir results --poll-sec 2.0` |
| `cleanup` | Removes leftover arena machines and points (`--purge-cache` to drop cached Points) | `--namespace virtax-perf-arena` |

`demo` writes progress to stderr and the result to stdout. Commands exit with 0 on success, 1 on
failure and 2 on bad usage. A candidate that fails its tests is a result, not a command failure.

## Architecture

```text
   virtax-arena CLI                          browser
         |                                      ^
         |                      JSON + SSE      |
         |                +---------------------+--+
         |                | server.py (FastAPI)    |
         |                |  demo trigger, stream  |
         |                +----+--------------+----+
         |                     |              |
         v                     v              v
   +-----------------------------+   +--------------------+
   | engine.py     PatchArena    |-->| telemetry.py       |
   | variance.py   noise         |   |  snapshot history  |
   | virtax_bench.py  host/guest |   |  event ring buffer |
   | gate.py stats.py  verdicts  |   |                    |
   +--------------+--------------+   +---------+----------+
                  |        Virtax SDK (gRPC)   |
                  v                            v
   +------------------------------------------------------+
   | Virtax cluster                                       |
   |                                                      |
   |  golden microVM --capture--> Point (pinned)          |
   |                                |                     |
   |                 +--------------+--------------+      |
   |                 v              v              v      |
   |              fork: A        fork: B        fork: C   |
   +------------------------------------------------------+
```

## The life of an evaluation

1. **Boot.** A golden microVM boots from an OCI image. The image's boot disk stays on the cluster, so later
   runs start from a copy of it.
2. **Seed.** The source tree is written into the guest, and an optional setup command runs.
3. **Capture.** The machine is captured as a Point and pinned, so workers keep the Point's data on
   their own disks. The golden machine is then removed. The Point is cached under a hash of the image, the
   source files and the setup, and a later run with the same inputs skips steps 1 to 3.
4. **Fork.** Each candidate gets a new microVM made from the Point. At most `--concurrency` candidates
   are evaluated at once.
5. **Apply.** The candidate's files and unified diff are applied. Images without `patch` use a bundled
   Python applier.
6. **Test.** The correctness tests run. A candidate that fails them is never benchmarked.
7. **Benchmark.** One warmup run is discarded, then the measured runs follow. A benchmark can time itself
   by printing `BENCH_MS=<milliseconds>`; otherwise the wall time of the command is used, which includes
   process start and the exec round trip.
8. **Remove.** The forks are removed once the measurements are done, whatever happened to them. The Point
   stays for the next run unless `--no-point-cache` is given.

If the process is killed partway, `virtax-arena cleanup` finds what is left by label. It removes the
machines and disks in the namespace, so do not run it while another arena is using the same one. Cached
Points and image boot disks are kept unless you add `--purge-cache`.

## Statistics

Each candidate is summarised by its median, which a single slow run barely moves. Spread is reported as:

- **IQR:** the 75th percentile minus the 25th, in milliseconds.
- **CV%:** the standard deviation as a percentage of the mean.

Speedup is the baseline median divided by the candidate median, so 2.0x means half the time. A speedup
only counts if it is larger than the noise:

```text
u(series)  = max( IQR / (2 * median),  CV / sqrt(n) )
threshold  = max( 1.5%,  sqrt( u(baseline)^2 + u(candidate)^2 ) )
```

| Verdict | Meaning |
|---|---|
| `baseline` | The reference: the candidate named `baseline`, or the first that passes if none has that name |
| `win` | Faster than the baseline by more than the threshold |
| `neutral` | Within the threshold either way |
| `regression` | Slower than the baseline by more than the threshold |
| `failed` | Did not apply, failed its tests or could not be benchmarked, or the candidate named `baseline` did |

Forks that run at the same time compete for the same host. Use `--concurrency 1` when small differences
matter, and raise `--runs` to narrow the threshold.

## Gate

`virtax-arena gate` turns a run into a decision for each candidate. It checks in order and stops at the
first failure:

1. **P0:** the patch applies.
2. **P1:** the tests pass, and the benchmark prints the same `RESULT_CHECKSUM=<value>` as the baseline.
3. **P2:** the change in median time is larger than the resolution, which is computed from the spread and
   the number of runs (95% confidence, 80% power) and is never below `--noise-floor`.

| Verdict | Meaning |
|---|---|
| `PASS_PROMOTE` | Correct, and faster by more than the resolution |
| `UNDECIDED_TO_BARE_METAL` | Correct, but the difference is too small to call in a microVM |
| `NOISY_WINDOW_DEFER` | The A/A canary was too noisy to judge timing; run it again |
| `REJECT_APPLY_FAIL`, `REJECT_TEST_FAIL`, `REJECT_CHECKSUM_MISMATCH`, `REJECT_REGRESSION` | Failed that check |

`--canary-samples N` runs the A/A canary first. In a git checkout, `--repo` copies only files that git tracks
or would add, so ignored files such as `.env` stay on your machine. Symbolic links are skipped.

## Virtax vs bare metal

`virtax-arena variance` runs one deterministic CPU and memory workload in two places: on the machine where
you run the command, and inside a forked microVM. It reports:

- **Overhead:** how much slower the microVM median is, in percent.
- **CV delta:** the microVM's CV% minus the host's, in percentage points.
- **Fork speedup:** the cold boot time divided by the median fork time.

"Bare metal" means the machine running the command. The overhead figure only isolates virtualization if
that machine is the Virtax worker, or has the same CPU, and uses the same Python version as the guest
image. The cold boot is timed once per run, so repeat the benchmark before relying on the fork speedup.

## Dashboard

The dashboard is a single HTML file with no external dependencies, so it works offline. The server polls
the cluster every `--poll-sec` seconds and pushes changes to the browser as Server-Sent Events. It keeps
the last 120 snapshots and 500 events in memory. An outage is shown on the page and logged as one event,
and polling continues until the cluster answers again.

Saved arena and variance results are loaded from `--results-dir` when the server starts, so new ones from the
CLI appear after a restart. Canary, gate and benchmark results are read again whenever the page loads. Runs
started from the dashboard appear at once.

**The server has no authentication.** It listens on `127.0.0.1` by default. With `--host 0.0.0.0`, anyone
who can reach the port can see cluster details and start the demo, so only do that on a trusted network.
Open the page by IP address, `localhost` or the name given to `--host`; other host names are refused, which
keeps other websites from reaching it through your browser.

| Endpoint | Returns |
|---|---|
| `GET /api/health` | Server status, package version, and `results_loaded` flags (`arena`, `variance`, `canary`, `gate`, `bench`) |
| `GET /api/cluster` | Latest snapshot, or 503 if none could be taken |
| `GET /api/history` | Snapshots, oldest first |
| `GET /api/events?limit=100` | Recent events, oldest first |
| `GET /api/arena/latest` | Latest arena report, or 404 |
| `GET /api/variance/latest` | Latest variance comparison, or 404 |
| `GET /api/canary/latest` | Latest A/A noise canary report, or 404 |
| `GET /api/gate/latest` | Latest gate verdicts, or 404 |
| `GET /api/bench/latest` | Latest host and guest timing benchmark, or 404 |
| `GET /api/fs/browse` | Directory listing (`?path=...&mode=dir\|toml\|file&show_hidden=false`) for the dashboard file browser |
| `POST /api/arena/demo` | Start a demo run (also aliased at `POST /api/demo`); 202 when started, 409 if active, 403 for cross-origin |
| `POST /api/gate` | Start a gate run from the dashboard; 202 when started, 409 if active, 422 on invalid params, 403 for cross-origin |
| `GET /api/stream` | SSE: `snapshot`, `event`, `report`, `variance` |

The stream starts with the current state. For scripts, `?limit=N` closes it after N messages and
`?timeout=S` after about S seconds.

## Measured results

Measured on 2026-12-25 with v0.2.0 (variance) and v0.3.0 (the rest), on a single-host Virtax 0.1.21 cluster
(AMD, build `8c7846ee18fee6db`). Versions 0.9.2–0.9.4 have been tested offline only, so these numbers have not been
repeated with them.

### Demo (`virtax-arena demo --runs 5`, `python:3.12-alpine`, 1 vCPU, 512 MiB)

| Candidate | Verdict | Median ms | IQR / CV | Speedup | Checksum |
|---|---|---:|---:|---:|---|
| `baseline` | `baseline` | 766.99 | 6.61 ms / 1.64% | 1.00x | `cf3592a7` |
| `fast_index_opt` | `win` | 220.69 | 3.88 ms / 3.95% | **3.48x** | `cf3592a7` |
| `broken_logic_bug` | `failed` | - | - | - | tests failed, never timed |

The Point was cached from an earlier run, so nothing was booted or captured. The whole run took 23.0 s.

### Canary and gate

- `virtax-arena canary --iterations 5`: the same code in two forks differed by **-0.82%**, with CVs of 2.04%
  and 2.42%. The recommended noise floor was 4.98%.
- `virtax-arena gate --demo --runs 5`: `fast_index_opt` was `PASS_PROMOTE` (+71.02% against a resolution of
  5.24%) and `broken_logic_bug` was `REJECT_TEST_FAIL`.

### Host and guest (`virtax-arena bench-virtax --scales 1,2,4`)

| Metric | Host | Guest | Guest / host |
|---|---:|---:|---:|
| Clocksource / backward jumps | `tsc` / 0 | `tsc` / 0 | - |
| Timer jitter, median (µs) | 57.6 | 61.8 | 1.07x |
| `os.getpid()` (ns per call) | 607.9 | 217.9 | 0.36x |
| Touching 16 MiB of pages (ms) | 8.80 | 11.65 | 1.32x |

The host and the guest may have different kernels and Python builds, so the `os.getpid()` row does not mean that
system calls are faster in a microVM.

| Concurrent forks | Disk copies ms | Fork p50 ms | Fork p95 ms | Wall ms | Forks per second |
|---:|---:|---:|---:|---:|---:|
| 1 | 247.4 | 2135.5 | 2135.5 | 2135.8 | 0.47 |
| 2 | 449.9 | 2755.0 | 2948.0 | 2970.0 | 0.67 |
| 4 | 432.5 | 3055.9 | 3561.3 | 3561.9 | 1.12 |

### Variance (`virtax-arena variance`, `python:3.12-slim`, 7 runs)

| Environment | Median ms | IQR ms | P95 ms | CV |
|---|---:|---:|---:|---:|
| Bare metal | 194.15 | 1.93 | 200.72 | 2.12% |
| microVM (fork) | 218.51 | 7.61 | 221.34 | 2.11% |

The microVM was 12.5% slower with the same CV. Forking was 2.30x faster than one cold boot.

## Demo videos

Both `v0.9.2` 1080p walkthroughs of the CLI workflow and live Pit-Wall dashboard are on YouTube and attached to
[Release `v0.9.2`](https://github.com/jollyroger1480/virtax-perf-arena/releases/tag/v0.9.2):

| Video | Length | MP4 |
|---|---:|---|
| [Arcade Demo (`v0.9.2`)](https://youtu.be/9M3sC5gO2gA) | 44s | [1080p](https://github.com/jollyroger1480/virtax-perf-arena/releases/download/v0.9.2/virtax-perf-arena-v0.9.2-arcade-demo.mp4) |
| [Demo (`v0.9.2`)](https://youtu.be/E2xJJeI-fm0) | 56s | [1080p](https://github.com/jollyroger1480/virtax-perf-arena/releases/download/v0.9.2/virtax-perf-arena-v0.9.2-demo.mp4) |

## Development

```sh
pytest                                    # needs no cluster
ruff check src/virtax_arena tests/ examples/
mypy src/virtax_arena tests/
```

The tests use a fake client. Design notes are in
[docs/ARCHITECTURE_AND_PRIOR_ART.md](docs/ARCHITECTURE_AND_PRIOR_ART.md).

This project was built for the Virtax Holiday Hackathon in December 2026.

## License

[MIT](LICENSE)
