# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Updated `README.md` with a dynamic GitHub release badge, Python/license badges, current offline-testing note, and full dashboard API table (`GET /api/fs/browse`, `POST /api/gate`).
- Added `[project.urls]` and PyPI classifiers to `pyproject.toml`.

## [0.9.4] - 2027-01-02

### Fixed

- Exclude sensitive files (`.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx` case-insensitively, SSH keys, `.virtax-state/`) even when `_collect_repo_files` falls back outside a git checkout.
- Enforce scheme matching in `_check_same_origin` and catch `PermissionError`/`OSError` cleanly in `/api/gate`.
- Ensure unattached pre-made probe disks are cleaned up in `run_virtax_benchmark`'s `finally` block if creation fails before attachment.
- Close a lock race in `PatchArena._defer_or_destroy` / `_drain_pending_teardowns` by checking and clearing `_defer_active` under `_state_lock`.
- Deep-copy report and variance payloads across `ClusterTelemetry` boundaries so subscriber mutations cannot alias cached state.
- Replace machine-specific placeholder paths in `src/virtax_arena/static/index.html` with generic `/path/to/...` placeholders.

### Changed

- Updated GitHub Actions workflow (`actions/checkout` and `actions/setup-python`) to v7 (Node 24).

## [0.9.3] - 2027-01-01

### Fixed

- The New Run directory browser modal (`mode="dir"`) now shows files alongside subdirectories for reference so folders containing `.py` scripts, `.patch` files, or configs no longer appear empty.
- Resolved `mypy` typing errors in `src/virtax_arena/server.py` (`SimpleNamespace` vs. `argparse.Namespace` and mapping types).

### Changed

- Updated `assets/hero.jpg` to the optimized `1920x823` banner.
- Polished the `README.md` demo videos section and added local `scripts/build_arcade_demo.py` to `.gitignore`.

## [0.9.2] - 2027-01-01

This version goes back to the original timing bench: `status`, `demo`, `variance`, `canary`, `gate`,
`bench-virtax`, `serve` and `cleanup`.

### Removed

- Every command, dashboard panel, script and document added between 0.4.0 and 0.9.1.
- The log parsing command.

### Added

- `virtax-arena --version`.

### Changed

- The CLI loads the Virtax SDK only when a command needs it, so `--help` and usage errors return faster.
- `serve` listens on `127.0.0.1` by default. Use `--host` to listen elsewhere.
- If the candidate named `baseline` fails, no other candidate is scored.

### Fixed

- A benchmark that prints contradictory checksums counts as a mismatch.
- The checksum line is kept when long benchmark output is cut.
- Cached Points that are unusable or still being created are no longer reused, and the cache key covers the
  whole guest driver.
- A timed-out evaluation waits briefly for its running calls before cleaning up, and starts no queued benchmark.
- `bench-virtax` removes the golden machine it created.
- `gate --repo` no longer copies files that git ignores, or files reached through symbolic links.
- The dashboard server refuses unknown host names, and answers 400 to a malformed `Origin` header and 413 to a request body over 1 MiB.

## [0.3.0] - 2026-12-25

### Added

- `canary`, `gate` and `bench-virtax` commands, with their dashboard panels and endpoints.
- Fork disks copied in parallel, one exec call per candidate, removal of forks after the measurements, and
  `--interleave`.

### Fixed

- `gate` fails when the baseline or all candidates are missing.
- Aborted and cancelled runs no longer leave machines or disks behind.

## [0.2.0] - 2026-12-25

### Added

- Points and image boot disks are cached between runs. `cleanup --purge-cache` removes them.
- Warmups and measured runs share one exec call.
- `--bench-slots`, `--noise-floor` and `--image` options.

## [0.1.1] - 2026-12-25

### Fixed

- Boot disks, machines and Points left behind when a create or capture call fails.
- Patch lines starting with `--- ` or `+++ ` inside a hunk are applied as content.
- The dashboard shows the worker of each machine.

## [0.1.0] - 2026-12-25

### Added

- Patch evaluation in copy-on-write microVM forks of one Point, with verdicts based on median times and noise.
- Comparison of microVM and bare-metal timing, and of fork and cold boot times.
- Dashboard with live cluster state, results and events.
- `virtax-arena` command with `status`, `demo`, `variance`, `serve` and `cleanup`.
