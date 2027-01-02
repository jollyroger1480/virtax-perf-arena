"""Copy-on-write patch evaluation arena on Virtax microVMs.

A *golden* microVM is booted once from an OCI image, seeded with the target
source tree and captured into a Point. Every candidate patch is then evaluated
in its own microVM forked copy-on-write from that Point: the patch is applied,
the correctness tests run, and only candidates that pass are benchmarked.
Forks never share state with each other or with the golden machine, so a broken
candidate cannot disturb its neighbours, and every fork is removed in a
``finally`` block whatever happens to it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import inspect
import json
import math
import os
import posixpath
import re
import shlex
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import virtax

from .gate import RESULT_CHECKSUM_RE
from .models import ArenaConfig, ArenaReport, CandidateResult, PatchSpec
from .stats import compute_timing_stats, evaluate_verdict, parse_bench_ms, parse_bench_ms_all

__all__ = [
    "APPLY_MARKER_FAIL",
    "APPLY_MARKER_OK",
    "ArenaError",
    "BATCH_ITER_SENTINEL",
    "BENCH_ENV",
    "BENCH_MARKER_FAIL",
    "DRIVER_SCRIPT_PATH",
    "DriverOutput",
    "ExecResult",
    "LABEL_CANDIDATE",
    "LABEL_ID",
    "LABEL_IMAGE",
    "LABEL_MANAGED",
    "LABEL_MANAGED_VAL",
    "LABEL_NAMESPACE",
    "LABEL_POINT_KEY",
    "LABEL_ROLE",
    "ROLE_BASE_DISK",
    "ROLE_DISK",
    "STAGE_MS_MARKER",
    "TEST_MARKER_FAIL",
    "TEST_MARKER_OK",
    "WARMUP_RECIPE_VERSION",
    "PatchArena",
    "build_batched_bench_cmd",
    "build_single_exec_cmd",
    "compute_point_key",
    "load_demo_suite",
    "parse_batched_bench_ms",
    "parse_bench_ms",
    "parse_bench_ms_all",
    "parse_driver_output",
]

LABEL_NAMESPACE = "arena_ns"
LABEL_ID = "arena_id"
LABEL_ROLE = "arena_role"
LABEL_CANDIDATE = "arena_candidate"
LABEL_IMAGE = "arena_image"
LABEL_POINT_KEY = "arena_point_key"
LABEL_MANAGED = "arena_managed"
LABEL_MANAGED_VAL = "true"

BATCH_ITER_SENTINEL = "__VIRTAX_ITER_END__"
DRIVER_SCRIPT_PATH = "/tmp/_arena_driver.sh"
APPLY_MARKER_OK = "__ARENA_APPLY_OK__"
APPLY_MARKER_FAIL = "__ARENA_APPLY_FAIL__"
TEST_MARKER_OK = "__ARENA_TEST_OK__"
TEST_MARKER_FAIL = "__ARENA_TEST_FAIL__"
BENCH_MARKER_FAIL = "__ARENA_BENCH_FAIL__"
STAGE_MS_MARKER = "__ARENA_STAGE_MS__"
BENCH_ENV: dict[str, str] = {"PYTHONHASHSEED": "0", "MALLOC_ARENA_MAX": "1"}

ROLE_GOLDEN = "golden"
ROLE_FORK = "fork"
ROLE_POINT = "point"
ROLE_DISK = "oci-disk"
ROLE_BASE_DISK = "base-disk"

WARMUP_RECIPE_VERSION = "v2"
_PIN_WAIT_TIMEOUT_SEC = 30.0
_PIN_POLL_INTERVAL_SEC = 0.25
# After a timeout, workers still in a call get this long to clean up their own forks.
_TIMEOUT_DRAIN_SEC = 5.0

GOLDEN_COMMAND = ("sleep",)
GOLDEN_ARGS = ("3600",)
"""The golden machine only has to stay alive long enough to be captured; forks
carry the same idle process on. ``args`` is always given explicitly, otherwise
the image's default CMD would be appended to the command."""

TAIL_CHARS = 4000
PATCH_FILE = ".arena_patch.diff"
APPLY_SCRIPT_FILE = ".arena_apply_patch.py"
DEMO_DIR_ENV = "VIRTAX_ARENA_DEMO_DIR"

_SETTLED_PHASES = frozenset({"stopped", "hibernated"})
_SLUG = re.compile(r"[^a-z0-9]+")

# Pure-Python unified diff applier, used inside the microVM when the image has
# no `patch` binary. It applies the whole diff or nothing: every file is
# patched in memory first and written only once all hunks have matched.
_PY_APPLY_SCRIPT = r'''
import os
import re
import sys

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def strip_path(raw, strip):
    name = raw.split("\t")[0].strip()
    if name == "/dev/null":
        return None
    parts = name.split("/")
    if len(parts) > strip:
        parts = parts[strip:]
    name = os.path.normpath("/".join(parts))
    if os.path.isabs(name) or name == ".." or name.startswith("../"):
        raise SystemExit("refusing to patch outside the working directory: %s" % raw)
    return name


def parse(lines, strip):
    files = []
    current = None
    hunk = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if (
            (hunk is None or (hunk["old_left"] == 0 and hunk["new_left"] == 0))
            and line.startswith("--- ")
            and index + 1 < len(lines)
            and lines[index + 1].startswith("+++ ")
        ):
            old = strip_path(line[4:], strip)
            new = strip_path(lines[index + 1][4:], strip)
            current = {"old": old, "new": new, "hunks": []}
            files.append(current)
            hunk = None
            index += 2
            continue
        match = HUNK.match(line)
        if match and current is not None:
            hunk = {
                "start": int(match.group(1)),
                "old_left": int(match.group(2) or 1),
                "new_left": int(match.group(4) or 1),
                "old": [],
                "new": [],
            }
            current["hunks"].append(hunk)
            index += 1
            continue
        if line.startswith("\\") and hunk is not None:
            # "\ No newline at end of file" refers to the line just before it.
            previous = lines[index - 1][:1]
            for side, tags in (("old", " -"), ("new", " +")):
                if previous in tags and hunk[side]:
                    hunk[side][-1] = hunk[side][-1].rstrip("\r\n")
            index += 1
            continue
        if hunk is not None and (hunk["old_left"] > 0 or hunk["new_left"] > 0):
            tag, body = line[:1], line[1:]
            if tag == " " or line in ("\n", "\r\n"):
                body = body if tag == " " else line
                hunk["old"].append(body)
                hunk["new"].append(body)
                hunk["old_left"] -= 1
                hunk["new_left"] -= 1
            elif tag == "-":
                hunk["old"].append(body)
                hunk["old_left"] -= 1
            elif tag == "+":
                hunk["new"].append(body)
                hunk["new_left"] -= 1
            else:
                raise SystemExit("malformed hunk line %d: %r" % (index + 1, line))
            index += 1
            continue
        index += 1
    return files


def locate(content, block, expected):
    if not block:
        return min(expected, len(content))
    limit = len(content) - len(block)
    for distance in range(0, len(content) + 1):
        for position in (expected - distance, expected + distance):
            if 0 <= position <= limit and content[position:position + len(block)] == block:
                return position
    return -1


def main(argv):
    with open(argv[1], encoding="utf-8", newline="") as handle:
        files = parse(handle.read().splitlines(keepends=True), 1)
    if not files:
        raise SystemExit("no file headers found in the patch")
    writes = []
    for entry in files:
        source = entry["old"]
        target = entry["new"]
        content = []
        if source is not None:
            with open(source, encoding="utf-8", newline="") as handle:
                content = handle.read().splitlines(keepends=True)
        shift = 0
        for number, hunk in enumerate(entry["hunks"], 1):
            if hunk["old_left"] or hunk["new_left"]:
                raise SystemExit("truncated hunk #%d for %s" % (number, target or source))
            expected = max(hunk["start"] - 1, 0) + shift if hunk["old"] else hunk["start"] + shift
            position = locate(content, hunk["old"], expected)
            if position < 0:
                raise SystemExit("hunk #%d does not apply to %s" % (number, target or source))
            content[position:position + len(hunk["old"])] = hunk["new"]
            shift += len(hunk["new"]) - len(hunk["old"])
        writes.append((source, target, content))
    for source, target, content in writes:
        if target is None:
            os.remove(source)
            continue
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="") as handle:
            handle.write("".join(content))
        if source is not None and source != target:
            os.remove(source)
        print("patched %s" % target)


if __name__ == "__main__":
    main(sys.argv)
'''

# Self-contained POSIX shell driver baked into the golden VM at DRIVER_SCRIPT_PATH.
# Executes patch apply (with embedded Python fallback), setup_cmd, test_cmd, and
# the batched warmup+measured bench loop in a single inside.exec round trip.
_ARENA_DRIVER_SCRIPT = (
    """#!/bin/sh
export PYTHONHASHSEED=0
export MALLOC_ARENA_MAX=1

_vx_patch_file=$1
_vx_total=$2
_vx_setup_sh=$3
_vx_test_sh=$4
_vx_bench_sh=$5

_vx_now_ms() {
    _vx_t=$(date +%s%N 2>/dev/null)
    case "$_vx_t" in
        ''|*[!0-9]*)
            if [ -r /proc/uptime ]; then
                read -r _vx_up _ < /proc/uptime
                _vx_s=${_vx_up%.*}
                _vx_f=${_vx_up#*.}00
                _vx_c1=$(printf '%.1s' "$_vx_f")
                _vx_c2=$(printf '%.2s' "$_vx_f")
                _vx_c2=${_vx_c2#?}
                [ -z "$_vx_c1" ] && _vx_c1=0
                [ -z "$_vx_c2" ] && _vx_c2=0
                printf '%s\\n' "$((_vx_s * 1000 + _vx_c1 * 100 + _vx_c2 * 10))"
            else
                printf '0\\n'
            fi
            ;;
        *)
            _vx_ms=${_vx_t%??????}
            [ -z "$_vx_ms" ] && _vx_ms=0
            printf '%s\\n' "$_vx_ms"
            ;;
    esac
}

_vx_timeout_bin=""
if [ -n "${ARENA_STAGE_TIMEOUT:-}" ] && command -v timeout >/dev/null 2>&1; then
    case "$ARENA_STAGE_TIMEOUT" in
        ''|0|0.*|*[!0-9.]*|*.*.*)
            case "$ARENA_STAGE_TIMEOUT" in
                0.[0-9]*[1-9]*) _vx_timeout_bin=$(command -v timeout) ;;
            esac
            ;;
        *) _vx_timeout_bin=$(command -v timeout) ;;
    esac
fi

_vx_run_stage() {
    _vx_stage_cmd=$1
    if [ -n "$_vx_timeout_bin" ]; then
        "$_vx_timeout_bin" "$ARENA_STAGE_TIMEOUT" sh -c "$_vx_stage_cmd"
    else
        eval "$_vx_stage_cmd"
    fi
}

_vx_t0=$(_vx_now_ms)
if [ -n "$_vx_patch_file" ]; then
    if command -v patch >/dev/null 2>&1; then
        patch -p1 --batch -i "$_vx_patch_file"
        _vx_rc=$?
    else
        _vx_rc=127
    fi
    if [ "$_vx_rc" -eq 126 ] || [ "$_vx_rc" -eq 127 ]; then
        python3 - "$_vx_patch_file" <<'__ARENA_PY_APPLY__'
"""
    + _PY_APPLY_SCRIPT
    + """
__ARENA_PY_APPLY__
        _vx_rc=$?
    fi
    if [ "$_vx_rc" -ne 0 ]; then
        _vx_t1=$(_vx_now_ms)
        _vx_apply_ms=$((_vx_t1 - _vx_t0))
        [ "$_vx_apply_ms" -lt 0 ] && _vx_apply_ms=0
        printf '\\n__ARENA_APPLY_FAIL__ %s\\n' "$_vx_rc"
        printf '__ARENA_STAGE_MS__ apply=%s test=0 bench=0\\n' "$_vx_apply_ms"
        exit "$_vx_rc"
    fi
fi

if [ -n "$_vx_setup_sh" ]; then
    _vx_run_stage "$_vx_setup_sh"
    _vx_rc=$?
    if [ "$_vx_rc" -ne 0 ]; then
        _vx_t1=$(_vx_now_ms)
        _vx_apply_ms=$((_vx_t1 - _vx_t0))
        [ "$_vx_apply_ms" -lt 0 ] && _vx_apply_ms=0
        printf '\\n__ARENA_APPLY_FAIL__ setup:%s\\n' "$_vx_rc"
        printf '__ARENA_STAGE_MS__ apply=%s test=0 bench=0\\n' "$_vx_apply_ms"
        exit "$_vx_rc"
    fi
fi

_vx_t1=$(_vx_now_ms)
_vx_apply_ms=$((_vx_t1 - _vx_t0))
[ "$_vx_apply_ms" -lt 0 ] && _vx_apply_ms=0
printf '\\n__ARENA_APPLY_OK__\\n'

_vx_test_ms=0
if [ -n "$_vx_test_sh" ]; then
    _vx_t0=$(_vx_now_ms)
    _vx_run_stage "$_vx_test_sh"
    _vx_rc=$?
    _vx_t1=$(_vx_now_ms)
    _vx_test_ms=$((_vx_t1 - _vx_t0))
    [ "$_vx_test_ms" -lt 0 ] && _vx_test_ms=0
    if [ "$_vx_rc" -ne 0 ]; then
        printf '\\n__ARENA_TEST_FAIL__ %s\\n' "$_vx_rc"
        printf '__ARENA_STAGE_MS__ apply=%s test=%s bench=0\\n' "$_vx_apply_ms" "$_vx_test_ms"
        exit "$_vx_rc"
    fi
    printf '\\n__ARENA_TEST_OK__ 0\\n'
fi

_vx_bench_ms=0
if [ -n "$_vx_bench_sh" ]; then
    _vx_t0=$(_vx_now_ms)
    _vx_iter=0
    while [ "$_vx_iter" -lt "$_vx_total" ]; do
        _vx_run_stage "$_vx_bench_sh"
        _vx_rc=$?
        if [ "$_vx_rc" -ne 0 ]; then
            _vx_t1=$(_vx_now_ms)
            _vx_bench_ms=$((_vx_t1 - _vx_t0))
            [ "$_vx_bench_ms" -lt 0 ] && _vx_bench_ms=0
            printf '\\n__ARENA_BENCH_FAIL__ %s %s\\n' "$((_vx_iter + 1))" "$_vx_rc"
            printf '__ARENA_STAGE_MS__ apply=%s test=%s bench=%s\\n' "$_vx_apply_ms" "$_vx_test_ms" "$_vx_bench_ms"
            exit "$_vx_rc"
        fi
        printf '\\n__VIRTAX_ITER_END__\\n'
        _vx_iter=$((_vx_iter + 1))
    done
    _vx_t1=$(_vx_now_ms)
    _vx_bench_ms=$((_vx_t1 - _vx_t0))
    [ "$_vx_bench_ms" -lt 0 ] && _vx_bench_ms=0
fi

printf '\\n__ARENA_STAGE_MS__ apply=%s test=%s bench=%s\\n' "$_vx_apply_ms" "$_vx_test_ms" "$_vx_bench_ms"
exit 0
"""
)


@dataclass(slots=True)
class DriverOutput:
    """Structured sections and timings parsed from :data:`DRIVER_SCRIPT_PATH` stdout."""

    has_markers: bool
    apply_ok: bool
    apply_fail_reason: str = ""
    test_seen: bool = False
    test_ok: bool = False
    test_exit_code: int | None = None
    bench_fail_iter: int | None = None
    bench_fail_code: int | None = None
    stage_apply_ms: float = 0.0
    stage_test_ms: float = 0.0
    stage_bench_ms: float = 0.0
    has_stage_ms: bool = False
    apply_output: str = ""
    test_output: str = ""
    bench_output: str = ""


_RE_APPLY_OK = re.compile(rf"^[ \t]*{APPLY_MARKER_OK}[ \t]*\r?$", re.M)
_RE_APPLY_FAIL = re.compile(rf"^[ \t]*{APPLY_MARKER_FAIL}[ \t]+(\S+)[ \t]*\r?$", re.M)
_RE_TEST_OK = re.compile(rf"^[ \t]*{TEST_MARKER_OK}[ \t]+(\d+)[ \t]*\r?$", re.M)
_RE_TEST_FAIL = re.compile(rf"^[ \t]*{TEST_MARKER_FAIL}[ \t]+(\d+)[ \t]*\r?$", re.M)
_RE_BENCH_FAIL = re.compile(rf"^[ \t]*{BENCH_MARKER_FAIL}[ \t]+(\d+)[ \t]+(\d+)[ \t]*\r?$", re.M)
_RE_STAGE_MS = re.compile(
    rf"^[ \t]*{STAGE_MS_MARKER}[ \t]+apply=(\d+)[ \t]+test=(\d+)[ \t]+bench=(\d+)[ \t]*\r?$",
    re.M,
)


class ArenaError(RuntimeError):
    """The arena could not carry out a step it needs before any candidate runs."""


@dataclass(slots=True)
class ExecResult:
    """Outcome of one command run inside a microVM."""

    code: int | None
    """Exit code; ``None`` when the command was ended by a signal (a timeout kills it) or never reported an exit."""
    stdout: str
    stderr: str
    wall_ms: float
    signal: str | None = None

    @property
    def ok(self) -> bool:
        return self.code == 0

    def describe(self) -> str:
        if self.signal is not None:
            return f"ended by signal {self.signal}"
        if self.code is None:
            return "ended without an exit code"
        return f"exited with code {self.code}"


def build_batched_bench_cmd(bench_cmd: Sequence[str], runs: int) -> list[str]:
    """Wrap ``bench_cmd`` in a POSIX shell loop executing it ``runs`` times in fresh processes."""
    count = max(1, int(runs))
    loop = (
        f'_vx_iter=0; while [ "$_vx_iter" -lt {count} ]; do "$@" || exit $?; '
        f"printf '\\n{BATCH_ITER_SENTINEL}\\n'; _vx_iter=$((_vx_iter+1)); done"
    )
    return ["sh", "-c", loop, "_", *(str(part) for part in bench_cmd)]


def build_single_exec_cmd(
    *,
    patch_file: str = "",
    setup_cmd: Sequence[str] | None = None,
    test_cmd: Sequence[str] | None = None,
    bench_cmd: Sequence[str] | None = None,
    total_bench_runs: int = 0,
    driver_path: str = DRIVER_SCRIPT_PATH,
) -> list[str]:
    """Build the single ``inside.exec`` invocation for the baked guest driver."""
    setup_sh = shlex.join([str(part) for part in setup_cmd]) if setup_cmd else ""
    test_sh = shlex.join([str(part) for part in test_cmd]) if test_cmd else ""
    bench_sh = shlex.join([str(part) for part in bench_cmd]) if bench_cmd and total_bench_runs > 0 else ""
    total = max(0, int(total_bench_runs)) if bench_sh else 0
    return ["sh", driver_path, patch_file, str(total), setup_sh, test_sh, bench_sh]


def _trim_marker_newline(text: str) -> str:
    return text[:-1] if text.endswith("\n") else text


def parse_driver_output(stdout: str) -> DriverOutput:
    """Split stdout emitted by :data:`DRIVER_SCRIPT_PATH` into sections and stage timings."""
    apply_ok_m = _RE_APPLY_OK.search(stdout)
    apply_fail_m = _RE_APPLY_FAIL.search(stdout)
    test_ok_m = _RE_TEST_OK.search(stdout)
    test_fail_m = _RE_TEST_FAIL.search(stdout)
    bench_fail_m = _RE_BENCH_FAIL.search(stdout)
    stage_m = _RE_STAGE_MS.search(stdout)

    has_markers = any(
        m is not None for m in (apply_ok_m, apply_fail_m, test_ok_m, test_fail_m, bench_fail_m, stage_m)
    )
    out = DriverOutput(has_markers=has_markers, apply_ok=apply_ok_m is not None)
    if stage_m is not None:
        out.has_stage_ms = True
        out.stage_apply_ms = float(stage_m.group(1))
        out.stage_test_ms = float(stage_m.group(2))
        out.stage_bench_ms = float(stage_m.group(3))

    if apply_fail_m is not None:
        out.apply_ok = False
        out.apply_fail_reason = apply_fail_m.group(1)
        out.apply_output = _trim_marker_newline(stdout[: apply_fail_m.start()])
        return out

    if apply_ok_m is not None:
        out.apply_output = _trim_marker_newline(stdout[: apply_ok_m.start()])
        after_apply = apply_ok_m.end()
        if stdout[after_apply : after_apply + 1] == "\n":
            after_apply += 1
    else:
        after_apply = 0

    if test_fail_m is not None:
        out.test_seen = True
        out.test_ok = False
        out.test_exit_code = int(test_fail_m.group(1))
        out.test_output = _trim_marker_newline(stdout[after_apply : test_fail_m.start()])
        return out

    if test_ok_m is not None:
        out.test_seen = True
        out.test_ok = True
        out.test_exit_code = int(test_ok_m.group(1))
        out.test_output = _trim_marker_newline(stdout[after_apply : test_ok_m.start()])
        bench_start = test_ok_m.end()
        if stdout[bench_start : bench_start + 1] == "\n":
            bench_start += 1
    else:
        bench_start = after_apply

    bench_end = len(stdout)
    if bench_fail_m is not None:
        out.bench_fail_iter = int(bench_fail_m.group(1))
        out.bench_fail_code = int(bench_fail_m.group(2))
        bench_end = min(bench_end, bench_fail_m.start())
    if stage_m is not None and stage_m.start() >= bench_start:
        bench_end = min(bench_end, stage_m.start())
    if not has_markers:
        out.bench_output = stdout
    else:
        out.bench_output = _trim_marker_newline(stdout[bench_start:bench_end])
    return out


def parse_batched_bench_ms(stdout: str, expected_runs: int) -> list[float]:
    """The last valid ``BENCH_MS=`` value of each sentinel-delimited batched iteration."""
    limit = max(0, int(expected_runs))
    if limit == 0:
        return []
    samples: list[float] = []
    processed = 0
    for chunk in stdout.split(BATCH_ITER_SENTINEL):
        if not chunk.strip():
            continue
        if processed >= limit:
            break
        processed += 1
        sample = parse_bench_ms(chunk)
        if sample is not None:
            samples.append(sample)
    return samples


def compute_point_key(
    *,
    image: str,
    seed_files: Mapping[str, str | bytes],
    setup_cmd: Sequence[str] | None = None,
    cpus: int = 1,
    memory_mib: int = 512,
    warmup_recipe_version: str = WARMUP_RECIPE_VERSION,
    cluster_build: str = "unknown",
    workdir: str = "/workspace",
    warm_bench_cmd: Sequence[str] | None = None,
    driver_script: str | bytes | None = None,
) -> str:
    """Return a 16-hex-char SHA-256 content key for caching a golden Point."""
    files = [
        [path, hashlib.sha256(_as_bytes(data)).hexdigest()]
        for path, data in sorted(seed_files.items())
    ]
    driver_bytes = _as_bytes(_ARENA_DRIVER_SCRIPT if driver_script is None else driver_script)
    payload: dict[str, Any] = {
        "image": image,
        "workdir": workdir,
        "seed_files": files,
        "setup_cmd": [str(part) for part in setup_cmd] if setup_cmd else None,
        "cpus": int(cpus),
        "memory_mib": int(memory_mib),
        "warmup_recipe_version": warmup_recipe_version,
        "cluster_build": cluster_build,
        "driver_sha256": hashlib.sha256(driver_bytes).hexdigest(),
        # The Point also freezes the driver's location and the keep-alive process.
        "driver_path": DRIVER_SCRIPT_PATH,
        "golden_argv": [list(GOLDEN_COMMAND), list(GOLDEN_ARGS)],
    }
    if warm_bench_cmd:
        payload["warm_bench_cmd"] = [str(part) for part in warm_bench_cmd]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _tail(text: str, limit: int = TAIL_CHARS) -> str:
    return text if len(text) <= limit else text[-limit:]


def _tail_keeping_checksum(text: str, seen: set[str] | None = None, limit: int = TAIL_CHARS) -> str:
    """The last ``limit`` characters of ``text`` with every ``RESULT_CHECKSUM`` value kept.

    Values cut off by the limit, or reported by an earlier run through ``seen``,
    are put in front, so long output cannot hide a checksum and a later run
    cannot hide an earlier mismatch.
    """
    values = seen if seen is not None else set()
    values.update(RESULT_CHECKSUM_RE.findall(text))
    tail = _tail(text, limit)
    if values.issubset(RESULT_CHECKSUM_RE.findall(tail)):
        return tail
    # Making room for the prefix can cut more values off the tail, so list them all.
    prefix = "".join(f"RESULT_CHECKSUM={value}\n" for value in sorted(values))
    budget = max(0, limit - len(prefix))
    return prefix + (tail[-budget:] if budget else "")


def _slug(text: str, limit: int = 24) -> str:
    return _SLUG.sub("-", text.lower()).strip("-")[:limit].strip("-") or "x"


def _normpath(path: str) -> str:
    """An absolute path normalised; POSIX keeps a leading ``//`` apart, which means nothing here."""
    return "/" + posixpath.normpath(path).lstrip("/")


def _as_bytes(data: str | bytes) -> bytes:
    return data if isinstance(data, bytes) else str(data).encode("utf-8")


def _ref_id(thing: Any) -> str:
    """The id of a machine, point or disk given as the SDK's object or as its id."""
    return thing if isinstance(thing, str) else str(thing.id)


def _is_missing(error: BaseException) -> bool:
    return isinstance(error, virtax.Missing)


def _fork_disk_id(start: Any) -> str | None:
    """The unlabeled boot-disk copy carried by a point-fork start spec, if any."""
    if isinstance(start, virtax.FromPoint) or getattr(start, "point", None) is not None:
        disk = getattr(start, "disk", None)
        if disk is not None:
            return _ref_id(disk)
    return None


def _image_key(image: str) -> str:
    """A label-safe key for an image reference, which itself holds ``/`` and ``:``."""
    return hashlib.sha256(image.encode("utf-8")).hexdigest()[:16]


def _boot_disk_id(point: Any) -> str | None:
    for one in getattr(point, "disks", None) or ():
        if getattr(one, "name", None) == "boot" and getattr(one, "disk", None):
            return _ref_id(one.disk)
    return None


def _point_usable(point: Any) -> bool:
    """Whether forks can start from ``point``: ready, in no doubt, and with its boot disk."""
    return (
        getattr(point, "ready", True) is True
        and getattr(point, "failed", None) is None
        and getattr(point, "doubtful", None) is None
        and (not hasattr(point, "disks") or _boot_disk_id(point) is not None)
    )


class PatchArena:
    """Evaluates candidate patches in isolated microVMs forked from one shared Point.

    Threading: :meth:`run` evaluates candidates on a thread pool. By default the
    one ``client`` is shared: its calls travel over gRPC channels, which are safe
    to use from several threads, and the only unsynchronised step, opening the
    connection and finding the leader, has already happened on the calling
    thread by the time workers start (:meth:`prepare_golden` runs first). When
    ``client_factory`` is given, every worker thread instead gets a client of its
    own, created one at a time under a lock and closed when the run ends.
    """

    def __init__(
        self,
        client: virtax.Client,
        config: ArenaConfig | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        *,
        client_factory: Callable[[], virtax.Client] | None = None,
        defer_teardown: bool | None = None,
    ) -> None:
        self.client = client
        self.config = config if config is not None else ArenaConfig()
        self.on_event = on_event
        self.arena_id = uuid.uuid4().hex[:12]

        workdir = self.config.workdir
        normalised = _normpath(workdir) if workdir.startswith("/") else ""
        if normalised in ("", "/"):
            raise ValueError(f"config.workdir must be an absolute path below /, got {workdir!r}")
        self._workdir = normalised

        self._client_factory = client_factory
        self._owner_thread = threading.get_ident()
        self._thread_clients: dict[int, virtax.Client] = {}
        self._busy_workers: set[int] = set()
        self._clients_closed = False
        self._clients_lock = threading.Lock()

        self._defer_teardown = (
            bool(getattr(self.config, "defer_teardown", True))
            if defer_teardown is None
            else bool(defer_teardown)
        )
        self._defer_active = False
        self._pending_teardowns: list[tuple[str | None, str | None, CandidateResult | None]] = []

        self._state_lock = threading.Lock()
        self._event_lock = threading.Lock()
        self._machines: set[str] = set()
        self._points: set[str] = set()
        self._cached_points: set[str] = set()
        self._golden_id: str | None = None
        self._golden_disk_id: str | None = None
        self._point_id: str | None = None
        self._last_point_cache_hit = False
        self._last_oci_disk_reused = False
        self._bench_semaphore = threading.Semaphore(max(1, int(self.config.bench_slots)))

    # ------------------------------------------------------------------ events

    def _emit(self, event: str, **fields: Any) -> None:
        if self.on_event is None:
            return
        payload: dict[str, Any] = {"event": event, "arena_id": self.arena_id, "ts": time.time(), **fields}
        with self._event_lock:
            try:
                self.on_event(payload)
            except Exception:
                # A faulty listener must never break an evaluation or its cleanup.
                pass

    # ----------------------------------------------------------------- clients

    def _client(self) -> virtax.Client:
        """The client the calling thread should use."""
        if self._client_factory is None:
            return self.client
        ident = threading.get_ident()
        if ident == self._owner_thread:
            return self.client
        with self._clients_lock:
            client = self._thread_clients.get(ident)
            if client is None:
                client = self._client_factory()
                self._thread_clients[ident] = client
            return client

    @staticmethod
    def _close_client(client: virtax.Client) -> None:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    @contextmanager
    def _worker(self) -> Iterator[None]:
        """Marks the calling thread busy, so a run that timed out leaves its client open until it is done."""
        ident = threading.get_ident()
        with self._clients_lock:
            self._busy_workers.add(ident)
        try:
            yield
        finally:
            with self._clients_lock:
                self._busy_workers.discard(ident)
                client = self._thread_clients.pop(ident, None) if self._clients_closed else None
            if client is not None:
                self._close_client(client)

    def _run_worker(self, work: Callable[[int, PatchSpec], Any], index: int, spec: PatchSpec) -> Any:
        with self._worker():
            return work(index, spec)

    def _close_thread_clients(self) -> None:
        with self._clients_lock:
            self._clients_closed = True
            idle = [ident for ident in self._thread_clients if ident not in self._busy_workers]
            clients = [self._thread_clients.pop(ident) for ident in idle]
        for client in clients:
            self._close_client(client)

    # ------------------------------------------------------------------ labels

    def _labels(self, role: str, **extra: str) -> dict[str, str]:
        labels = {
            LABEL_NAMESPACE: self.config.label_namespace,
            LABEL_ID: self.arena_id,
            LABEL_ROLE: role,
        }
        labels.update(extra)
        return labels

    def _name(self, suffix: str) -> str:
        return f"arena-{self.arena_id}-{suffix}"

    # ------------------------------------------------------------ live tracking

    def _track_machine(self, machine_id: str) -> None:
        with self._state_lock:
            self._machines.add(machine_id)

    def _track_point(self, point_id: str) -> None:
        with self._state_lock:
            self._points.add(point_id)

    @property
    def live_machines(self) -> frozenset[str]:
        """Machines this arena made and has not yet removed."""
        with self._state_lock:
            return frozenset(self._machines)

    @property
    def live_points(self) -> frozenset[str]:
        """Points this arena captured and has not yet removed."""
        with self._state_lock:
            return frozenset(self._points)

    # --------------------------------------------------------------- primitives

    def _timeout(self, multiplier: float = 1.0) -> _dt.timedelta:
        return _dt.timedelta(seconds=self.config.exec_timeout_sec * max(1.0, float(multiplier)))

    def _future_timeout_sec(self) -> float:
        cfg = self.config
        runs = max(int(cfg.bench_runs), 1)
        warmups = max(int(cfg.warmup_runs), 0)
        return max(300.0, float(cfg.exec_timeout_sec) * (runs + warmups + 3))

    def _defer_or_destroy(
        self,
        client: virtax.Client,
        machine_id: str | None,
        unhanded_disk_id: str | None,
        result: CandidateResult | None,
    ) -> bool:
        """Queue a fork (and any unhanded disk) for quiet-window teardown, or remove it now."""
        with self._state_lock:
            if self._defer_active:
                if machine_id is not None or unhanded_disk_id is not None:
                    self._pending_teardowns.append((machine_id, unhanded_disk_id, result))
                return True
        if unhanded_disk_id is not None:
            self._remove_disk(client, unhanded_disk_id)
        if machine_id is not None:
            return self._destroy_machine(client, machine_id)
        return True

    def _drain_pending_teardowns(self) -> None:
        """Destroy all deferred forks and unhanded disks in parallel after benchmarking completes."""
        with self._state_lock:
            self._defer_active = False
            pending, self._pending_teardowns = list(self._pending_teardowns), []
        if not pending:
            return
        started = _now_ms()
        self._emit("teardown_deferred_started", count=len(pending))
        failed = 0
        failed_lock = threading.Lock()
        result_lock = threading.Lock()
        per_item_timeout = max(60.0, float(self.config.exec_timeout_sec))

        def teardown_one(entry: tuple[str | None, str | None, CandidateResult | None]) -> None:
            nonlocal failed
            machine_id, disk_id, res = entry
            client = self.client
            if disk_id is not None:
                self._remove_disk(client, disk_id)
            if machine_id is not None and not self._destroy_machine(client, machine_id):
                with failed_lock:
                    failed += 1
                if res is not None:
                    leak = f"machine {machine_id} could not be removed"
                    with result_lock:
                        res.error = f"{res.error}; {leak}" if res.error else leak

        workers = max(1, min(len(pending), 8))
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="arena-teardown")
        timed_out = False
        deadline = time.monotonic() + per_item_timeout
        try:
            futures = [pool.submit(teardown_one, entry) for entry in pending]
            for entry, future in zip(pending, futures):
                try:
                    future.result(timeout=max(0.0, deadline - time.monotonic()))
                except TimeoutError:
                    timed_out = True
                    future.cancel()
                    with failed_lock:
                        failed += 1
                    machine_id, disk_id, res = entry
                    target = machine_id or disk_id or "unknown"
                    self._emit(
                        "cleanup_failed",
                        kind="machine" if machine_id else "disk",
                        id=target,
                        error=f"TimeoutError: deferred teardown exceeded {per_item_timeout:.1f}s",
                    )
                    if res is not None and machine_id is not None:
                        leak = f"machine {machine_id} teardown timed out"
                        with result_lock:
                            res.error = f"{res.error}; {leak}" if res.error else leak
        finally:
            pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
        self._emit("teardown_deferred_finished", count=len(pending), failed=failed, ms=_now_ms() - started)

    def _exec(
        self,
        client: virtax.Client,
        machine_id: str,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_multiplier: float = 1.0,
    ) -> ExecResult:
        """Runs one command inside a machine and gathers what it wrote and how it ended."""
        argv = [str(part) for part in command]
        if not argv:
            raise ValueError("cannot run an empty command")
        kwargs: dict[str, Any] = {
            "cwd": cwd if cwd is not None else self._workdir,
            "timeout": self._timeout(timeout_multiplier),
        }
        if env:
            kwargs["env"] = dict(env)

        out: list[bytes] = []
        err: list[bytes] = []
        code: int | None = None
        signal: str | None = None
        started = _now_ms()
        finished: float | None = None
        with client.inside.exec(machine_id, argv, **kwargs) as cmd:
            cmd.end()
            for event in cmd:
                if isinstance(event, virtax.Output):
                    out.append(event.bytes)
                elif isinstance(event, virtax.Errors):
                    err.append(event.bytes)
                elif isinstance(event, virtax.Exited):
                    code = int(event.code)
                    finished = _now_ms()
                elif isinstance(event, virtax.Signalled):
                    signal = str(event.signal)
                    finished = _now_ms()
        wall_ms = (finished if finished is not None else _now_ms()) - started
        return ExecResult(
            code=code,
            stdout=b"".join(out).decode("utf-8", "replace"),
            stderr=b"".join(err).decode("utf-8", "replace"),
            wall_ms=wall_ms,
            signal=signal,
        )

    def _resolve(self, path: str) -> str:
        """An in-machine path: absolute as given, relative ones below the workdir and never outside it."""
        if not path or path.endswith("/"):
            raise ValueError(f"not a file path: {path!r}")
        if path.startswith("/"):
            return _normpath(path)
        resolved = _normpath(posixpath.join(self._workdir, path))
        if not resolved.startswith(self._workdir + "/"):
            raise ValueError(f"path escapes the workdir: {path!r}")
        return resolved

    def _mkdir(self, client: virtax.Client, machine_id: str, path: str) -> None:
        try:
            client.fs.mkdir(machine_id, path)
        except virtax.Conflict:
            # Something is there already; a write below it fails loudly if it is not a directory.
            pass

    def _write_files(
        self,
        client: virtax.Client,
        machine_id: str,
        files: Mapping[str, str | bytes],
        known_dirs: set[str],
    ) -> int:
        """Writes files into a machine, making each parent directory once. Answers the bytes written."""
        resolved = sorted((self._resolve(path), _as_bytes(data)) for path, data in files.items())
        written = 0
        for path, data in resolved:
            parent = posixpath.dirname(path)
            if parent not in known_dirs:
                self._mkdir(client, machine_id, parent)
                known_dirs.add(parent)
            client.fs.write(machine_id, path, data)
            written += len(data)
        return written

    def _stop_and_remove(self, client: virtax.Client, machine_id: str, phase: str | None) -> None:
        if phase not in _SETTLED_PHASES:
            try:
                client.machine.stop(machine_id, force=True, wait=True)
            except Exception as error:
                if _is_missing(error):
                    return
                # It may have stopped by itself already; the removal below tells.
        try:
            client.machine.remove(machine_id, disks="all")
        except Exception as error:
            if not _is_missing(error):
                raise

    def _destroy_machine(self, client: virtax.Client, machine_id: str, phase: str | None = None) -> bool:
        """Stops and removes a machine with all its disks. Never raises; answers whether it is gone."""
        disks_not_said = getattr(virtax, "DisksNotSaid", None)
        last: BaseException | None = None
        for attempt in range(2):
            try:
                self._stop_and_remove(client, machine_id, phase if attempt == 0 else None)
            except Exception as error:
                if (
                    disks_not_said is not None
                    and isinstance(error, virtax.VirtaxError)
                    and isinstance(getattr(error, "failure", None), disks_not_said)
                ):
                    self._emit(
                        "cleanup_failed",
                        kind="disk",
                        id=machine_id,
                        error=f"{type(error).__name__}: {error}",
                    )
                    return False
                last = error
                continue
            with self._state_lock:
                self._machines.discard(machine_id)
            return True
        self._emit("cleanup_failed", kind="machine", id=machine_id, error=f"{type(last).__name__}: {last}")
        return False

    def _remove_disk(self, client: virtax.Client, disk_id: str) -> bool:
        """Removes a disk. Never raises; answers whether it is gone."""
        try:
            client.disk.remove(disk_id)
        except Exception as error:
            if not _is_missing(error):
                self._emit("cleanup_failed", kind="disk", id=disk_id, error=f"{type(error).__name__}: {error}")
                return False
        return True

    def _remove_fork_disk(self, client: virtax.Client, start: Any) -> None:
        """Removes the unlabeled boot-disk copy created by ``image.point()`` if create failed."""
        disk_id = _fork_disk_id(start)
        if disk_id is None:
            return
        self._remove_disk(client, disk_id)

    def _remove_point(self, client: virtax.Client, point_id: str) -> bool:
        """Removes a point. Never raises; answers whether it is gone."""
        try:
            client.point.remove(point_id)
        except Exception as error:
            if not _is_missing(error):
                self._emit("cleanup_failed", kind="point", id=point_id, error=f"{type(error).__name__}: {error}")
                return False
        with self._state_lock:
            self._points.discard(point_id)
            self._cached_points.discard(point_id)
            if self._point_id == point_id:
                self._point_id = None
        return True

    def _sweep_named(self, client: virtax.Client, name: str) -> bool:
        """Removes machines of this arena left behind by a create that failed after the cluster took it."""
        try:
            found = list(client.machine.list(name=name, labels={LABEL_ID: self.arena_id}))
        except Exception:
            return False
        for machine in found:
            self._destroy_machine(client, _ref_id(machine), getattr(machine, "phase", None))
        return bool(found)

    def _sweep_points(self, client: virtax.Client, golden_id: str) -> None:
        """Removes points of ``golden_id`` left behind if capture failed between CAPTURE and READY."""
        try:
            found = list(client.point.list(labels={LABEL_ID: self.arena_id}))
        except Exception:
            return
        for point in found:
            if getattr(point, "of", None) == golden_id:
                self._remove_point(client, _ref_id(point))

    def _create(self, client: virtax.Client, start: Any, name: str, **kwargs: Any) -> Any:
        """Creates a machine and waits for it; one that fails to arrive is swept away before the failure is raised."""
        try:
            placed = client.machine.create(start, name=name, wait=True, **kwargs)
        except BaseException:
            if not self._sweep_named(client, name):
                self._remove_fork_disk(client, start)
            raise
        if isinstance(placed, (virtax.CalledOff, virtax.Overtaken)):
            machine = getattr(placed, "machine", None)
            machine_id = machine if isinstance(machine, str) else getattr(machine, "id", None)
            if machine_id:
                machine_id = str(machine_id)
                self._track_machine(machine_id)
                self._destroy_machine(client, machine_id, getattr(machine, "phase", None))
            else:
                self._remove_fork_disk(client, start)
            if isinstance(placed, virtax.Overtaken):
                raise ArenaError(f"machine {name} was overtaken before reaching ready state")
            doing = getattr(placed, "doing", None)
            why = getattr(placed, "why", None)
            detail = ", ".join(
                part for part in (f"doing={doing}" if doing else "", str(why) if why else "") if part
            )
            raise ArenaError(f"machine {name} create was called off" + (f": {detail}" if detail else ""))
        machine = getattr(placed, "machine", placed)
        self._track_machine(_ref_id(machine))
        return machine

    # ------------------------------------------------------------------- golden

    def _wait_for_point_pin(
        self,
        client: virtax.Client,
        point_id: str,
        pin_result: Any = None,
        *,
        timeout_sec: float = _PIN_WAIT_TIMEOUT_SEC,
        poll_interval_sec: float = _PIN_POLL_INTERVAL_SEC,
    ) -> bool:
        """Poll ``point.ready()`` until a newly pinned Point is whole on target workers."""
        pinned = getattr(pin_result, "pinned", None)
        if pinned is None or isinstance(pinned, bool):
            return True
        workers = getattr(pinned, "workers", None)
        on = getattr(pinned, "on", None)
        if not isinstance(workers, int) or on is None:
            return True
        if workers <= 0 or len(on) >= workers:
            return True

        started = _now_ms()
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        current = pinned
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._emit(
                    "point_pin_waited",
                    point_id=point_id,
                    ok=False,
                    ms=_now_ms() - started,
                    on=len(getattr(current, "on", ())),
                    workers=getattr(current, "workers", workers),
                    waiting=getattr(current, "waiting", None),
                )
                return False
            time.sleep(min(max(0.001, float(poll_interval_sec)), remaining))
            try:
                ready = client.point.ready(point_id)
            except Exception as error:
                self._emit(
                    "point_pin_waited",
                    point_id=point_id,
                    ok=False,
                    ms=_now_ms() - started,
                    error=f"{type(error).__name__}: {error}",
                )
                return False
            if getattr(ready, "failed", None) is not None:
                self._emit(
                    "point_pin_waited",
                    point_id=point_id,
                    ok=False,
                    ms=_now_ms() - started,
                    error=str(ready.failed),
                )
                return False
            current = getattr(ready, "pinned", None)
            if current is None or isinstance(current, bool):
                ok = True
                break
            cur_workers = getattr(current, "workers", workers)
            cur_on = getattr(current, "on", ())
            if cur_workers <= 0 or len(cur_on) >= cur_workers:
                ok = True
                workers = cur_workers
                break
        self._emit(
            "point_pin_waited",
            point_id=point_id,
            ok=ok,
            ms=_now_ms() - started,
            on=len(getattr(current, "on", ())) if current is not None and not isinstance(current, bool) else workers,
            workers=workers,
            waiting=getattr(current, "waiting", None) if current is not None and not isinstance(current, bool) else None,
        )
        return ok

    @staticmethod
    def _supports_premade_disk(client: virtax.Client) -> bool:
        """True when the installed Virtax SDK accepts a pre-copied ``disk`` in ``FromPoint``/``image.point``."""
        try:
            fp_params = inspect.signature(virtax.FromPoint).parameters
            ip_params = inspect.signature(client.image.point).parameters
        except (TypeError, ValueError, AttributeError):
            return False
        fp_ok = "point" in fp_params and (
            "disk" in fp_params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in fp_params.values())
        )
        ip_ok = "disk" in ip_params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ip_params.values())
        return fp_ok and ip_ok and callable(getattr(getattr(client, "disk", None), "copy", None))

    def _premake_fork_disks(self, client: virtax.Client, point_id: str, count: int) -> list[str]:
        """Pre-copy ``count`` boot disks in parallel from ``point_id`` for faster forks.

        Falls back to ``[]`` when disabled, unsupported by the SDK/client, or if any copy fails
        (cleaning up any partial copies before returning).
        """
        if count <= 0 or not self.config.premake_disks:
            return []
        if not self._supports_premade_disk(client):
            self._emit("premake_disks_skipped", point_id=point_id, reason="sdk_unsupported")
            return []
        try:
            ready = client.point.ready(point_id)
        except Exception as error:
            self._emit("premake_disks_skipped", point_id=point_id, reason=f"{type(error).__name__}: {error}")
            return []
        if getattr(ready, "failed", None) is not None:
            return []
        boot_id = _boot_disk_id(ready)
        if boot_id is None:
            self._emit("premake_disks_skipped", point_id=point_id, reason="no_boot_disk")
            return []
        labels = {
            LABEL_NAMESPACE: self.config.label_namespace,
            LABEL_MANAGED: LABEL_MANAGED_VAL,
            LABEL_ROLE: ROLE_DISK,
        }
        started = _now_ms()
        created: list[str] = []
        created_lock = threading.Lock()
        aborted = False

        def make_one(_index: int) -> str:
            with created_lock:
                if aborted:
                    raise ArenaError("fork disk pre-make aborted")
            copied = self._copy_disk(client, boot_id, labels)
            disk_id = _ref_id(copied)
            failed = getattr(copied, "failed", None)
            if isinstance(failed, str) and failed:
                self._remove_disk(client, disk_id)
                raise ArenaError(f"could not pre-make fork disk from {boot_id}: {failed}")
            remove_now = False
            with created_lock:
                if aborted:
                    remove_now = True
                else:
                    created.append(disk_id)
            if remove_now:
                self._remove_disk(client, disk_id)
                raise ArenaError("fork disk pre-make aborted")
            return disk_id

        workers = max(1, min(int(count), 8))
        per_disk_timeout = max(60.0, float(self.config.exec_timeout_sec))
        deadline = time.monotonic() + per_disk_timeout
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="arena-disk")
        timed_out = False
        futures = []
        try:
            futures = [pool.submit(make_one, index) for index in range(int(count))]
            results = [future.result(timeout=max(0.0, deadline - time.monotonic())) for future in futures]
        except BaseException as error:
            if isinstance(error, TimeoutError):
                timed_out = True
                for future in futures:
                    future.cancel()
            with created_lock:
                aborted = True
                to_remove = list(created)
            for disk_id in to_remove:
                self._remove_disk(client, disk_id)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            self._emit("premake_disks_skipped", point_id=point_id, reason=f"{type(error).__name__}: {error}")
            return []
        finally:
            pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
        self._emit("fork_disks_premaked", point_id=point_id, count=len(results), ms=_now_ms() - started)
        return results

    def _find_cached_point(self, client: virtax.Client, point_key: str) -> str | None:
        """Return a ready cached Point matching ``point_key``, or ``None`` on miss."""
        cfg = self.config
        labels = {
            LABEL_NAMESPACE: cfg.label_namespace,
            LABEL_POINT_KEY: point_key,
            LABEL_ROLE: ROLE_POINT,
        }
        try:
            points = list(client.point.list(labels=labels))
        except Exception as error:
            self._emit("point_cache_lookup_failed", error=f"{type(error).__name__}: {error}")
            return None
        # ready() waits for a capture in progress, so try the finished Points first.
        for point in sorted(points, key=lambda one: not getattr(one, "ready", True)):
            if getattr(point, "failed", None) is not None or getattr(point, "doubtful", None) is not None:
                continue
            point_id = _ref_id(point)
            try:
                ready = client.point.ready(point_id)
            except Exception as error:
                self._emit(
                    "point_cache_lookup_failed",
                    point_id=point_id,
                    error=f"{type(error).__name__}: {error}",
                )
                continue
            if not _point_usable(ready):
                continue
            if cfg.pin_point and not getattr(ready, "pinned", None):
                try:
                    pin_answer = client.point.pin(point_id)
                    self._emit("point_pinned", point_id=point_id)
                    self._wait_for_point_pin(client, point_id, pin_answer)
                except Exception as error:
                    self._emit("point_pin_failed", point_id=point_id, error=f"{type(error).__name__}: {error}")
            return point_id
        return None

    def _oci_start(self, client: virtax.Client) -> tuple[Any, bool]:
        """Return a ``FromOci`` backed by a disposable copy of a pristine base OCI disk."""
        cfg = self.config
        img_key = _image_key(cfg.image)
        labels = {
            LABEL_NAMESPACE: cfg.label_namespace,
            LABEL_ROLE: ROLE_BASE_DISK,
            LABEL_IMAGE: img_key,
        }
        base_disk_id: str | None = None
        says: Any = None
        reused = False
        try:
            disks = list(client.disk.list(labels=labels, unused=True))
        except Exception as error:
            self._emit("disk_lookup_failed", error=f"{type(error).__name__}: {error}")
            disks = []
        for disk in disks:
            usable = (
                getattr(disk, "ready", False) is True
                and getattr(disk, "failed", None) is None
                and getattr(disk, "frozen", False) is not True
                and getattr(disk, "doubtful", None) is None
                and getattr(disk, "lost", None) is None
            )
            if usable:
                base_disk_id = _ref_id(disk)
                says = getattr(disk, "says", None)
                reused = True
                self._emit("oci_disk_reused", disk_id=base_disk_id, image=cfg.image)
                break
        if base_disk_id is None:
            started = _now_ms()
            start = client.image.oci(
                cfg.image,
                name=f"arena-{_slug(cfg.label_namespace)}-{img_key}",
                labels=labels,
            )
            base_disk_id = _ref_id(start.disk)
            says = getattr(start, "says", None)
            self._emit("oci_disk_created", disk_id=base_disk_id, image=cfg.image, ms=_now_ms() - started)

        # Boot the golden machine from a copy so destroying golden never deletes the base disk.
        copy_started = _now_ms()
        copy_labels = {
            LABEL_NAMESPACE: cfg.label_namespace,
            LABEL_MANAGED: LABEL_MANAGED_VAL,
            LABEL_ROLE: ROLE_DISK,
        }
        copied = self._copy_disk(client, base_disk_id, copy_labels)
        copy_id = _ref_id(copied)
        copy_failed = getattr(copied, "failed", None)
        if isinstance(copy_failed, str) and copy_failed:
            self._remove_disk(client, copy_id)
            raise ArenaError(f"could not copy base disk {base_disk_id}: {copy_failed}")
        self._golden_disk_id = copy_id
        self._emit("golden_disk_copied", base_disk_id=base_disk_id, disk_id=copy_id, ms=_now_ms() - copy_started)
        return virtax.FromOci(disk=copy_id, says=says), reused

    @staticmethod
    def _copy_disk(client: virtax.Client, disk_id: str, labels: Mapping[str, str]) -> Any:
        copy = client.disk.copy
        try:
            parameters = inspect.signature(copy).parameters
        except (TypeError, ValueError):
            supports_labels = True
        else:
            supports_labels = "labels" in parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            )
        if supports_labels:
            try:
                return copy(disk_id, wait=True, labels=dict(labels))
            except TypeError:
                pass
        return copy(disk_id, wait=True)

    def _warm_golden(
        self,
        client: virtax.Client,
        golden_id: str,
        warm_bench_cmd: Sequence[str] | None = None,
    ) -> None:
        """Best-effort warm-up so bytecode and interpreter pages are hot in the captured Point."""
        steps: list[tuple[str, Sequence[str]]] = [("compileall", ("python3", "-m", "compileall", "-q", "."))]
        if warm_bench_cmd:
            steps.append(("bench", warm_bench_cmd))
        for step_name, command in steps:
            started = _now_ms()
            ok = False
            try:
                ran = self._exec(client, golden_id, command)
                ok = ran.ok
                ms = ran.wall_ms
            except Exception as error:
                ms = _now_ms() - started
                self._emit(
                    "golden_warmed",
                    machine_id=golden_id,
                    step=step_name,
                    ok=False,
                    ms=ms,
                    error=f"{type(error).__name__}: {error}",
                )
                continue
            self._emit("golden_warmed", machine_id=golden_id, step=step_name, ok=ok, ms=ms)

    def prepare_golden(
        self,
        seed_files: Mapping[str, str | bytes],
        setup_cmd: Sequence[str] | None = None,
        *,
        warm_bench_cmd: Sequence[str] | None = None,
        cluster_build: str | None = None,
    ) -> tuple[str, str, float, float]:
        """Boots the golden machine, seeds it and captures the Point every candidate forks from.

        When ``config.use_point_cache`` is enabled and a matching ready Point exists
        for this image, seed set, setup command, VM shape, warm-up recipe and cluster
        build, the cached Point is returned directly without booting a golden machine.

        Returns ``(golden_machine_id, point_id, golden_boot_ms, point_capture_ms)``.
        ``golden_boot_ms`` is the cold boot alone (machine create until it runs),
        without the time to fetch the image. Unless ``config.keep_golden`` is set
        the golden machine is removed again, so that only the Point remains. If
        anything fails, whatever was made is removed before the error is raised.
        """
        cfg = self.config
        client = self._client()
        self._last_point_cache_hit = False
        self._last_oci_disk_reused = False

        raw_build = cluster_build if cluster_build is not None else self._cluster_build()
        build = str(raw_build).strip() if raw_build is not None else ""
        if not build:
            build = "unknown"
        cache_active = bool(cfg.use_point_cache) and build != "unknown"
        point_key: str | None = None
        if cache_active:
            point_key = compute_point_key(
                image=cfg.image,
                workdir=self._workdir,
                seed_files=seed_files,
                setup_cmd=setup_cmd,
                cpus=cfg.cpus,
                memory_mib=cfg.memory_mib,
                warmup_recipe_version=WARMUP_RECIPE_VERSION,
                cluster_build=build,
                warm_bench_cmd=warm_bench_cmd,
            )
            cached_point_id = self._find_cached_point(client, point_key)
            if cached_point_id is not None:
                with self._state_lock:
                    self._cached_points.add(cached_point_id)
                    self._point_id = cached_point_id
                self._last_point_cache_hit = True
                self._emit("point_cache_hit", point_id=cached_point_id, point_key=point_key)
                return "", cached_point_id, 0.0, 0.0

        golden_id: str | None = None
        point_id: str | None = None
        capture_attempted = False
        try:
            start, reused = self._oci_start(client)
            self._last_oci_disk_reused = reused
            self._emit("golden_booting", image=cfg.image, cpus=cfg.cpus, memory_mib=cfg.memory_mib)
            started = _now_ms()
            machine = self._create(
                client,
                start,
                self._name("golden"),
                cpus=cfg.cpus,
                memory=cfg.memory_mib * virtax.MiB,
                command=list(GOLDEN_COMMAND),
                args=list(GOLDEN_ARGS),
                labels=self._labels(ROLE_GOLDEN),
            )
            golden_boot_ms = _now_ms() - started
            golden_id = _ref_id(machine)
            self._golden_id = golden_id
            self._emit("golden_booted", machine_id=golden_id, ms=golden_boot_ms)

            self._mkdir(client, golden_id, self._workdir)
            written = self._write_files(client, golden_id, seed_files, {self._workdir})
            self._emit("seed_written", machine_id=golden_id, files=len(seed_files), bytes=written)

            driver_parent = posixpath.dirname(DRIVER_SCRIPT_PATH)
            self._mkdir(client, golden_id, driver_parent)
            client.fs.write(golden_id, DRIVER_SCRIPT_PATH, _ARENA_DRIVER_SCRIPT.encode("utf-8"))

            if setup_cmd:
                setup = self._exec(client, golden_id, setup_cmd)
                self._emit("golden_setup_done", machine_id=golden_id, exit_code=setup.code, ms=setup.wall_ms)
                if not setup.ok:
                    detail = _tail(setup.stderr or setup.stdout, 500).strip()
                    raise ArenaError(f"golden setup_cmd {setup.describe()}: {detail}")

            self._warm_golden(client, golden_id, warm_bench_cmd)

            point_labels = self._labels(ROLE_POINT)
            if cache_active and point_key is not None:
                point_labels[LABEL_POINT_KEY] = point_key

            started = _now_ms()
            capture_attempted = True
            point = client.machine.capture(
                golden_id, name=self._name("point"), labels=point_labels, wait=True
            )
            point_capture_ms = _now_ms() - started
            point_id = _ref_id(point)
            self._track_point(point_id)
            if not _point_usable(point):
                reason = getattr(point, "failed", None) or getattr(point, "doubtful", None) or "it has no boot disk"
                raise ArenaError(f"the point could not be kept: {reason}")
            with self._state_lock:
                self._point_id = point_id
                if cache_active:
                    self._cached_points.add(point_id)
            self._emit("point_captured", point_id=point_id, ms=point_capture_ms, point_key=point_key)

            if cfg.pin_point:
                try:
                    pin_answer = client.point.pin(point_id)
                    self._emit("point_pinned", point_id=point_id)
                    self._wait_for_point_pin(client, point_id, pin_answer)
                except Exception as error:
                    # Pinning only makes forks faster; an arena without it is still correct.
                    self._emit("point_pin_failed", point_id=point_id, error=f"{type(error).__name__}: {error}")

            if not cfg.keep_golden:
                if not self._destroy_machine(client, golden_id):
                    raise ArenaError(f"golden machine {golden_id} could not be removed")
                self._golden_id = None
                self._golden_disk_id = None
                self._emit("golden_removed", machine_id=golden_id)
            else:
                self._golden_disk_id = None
            return golden_id, point_id, golden_boot_ms, point_capture_ms
        except BaseException:
            if point_id is not None:
                self._remove_point(client, point_id)
            elif capture_attempted and golden_id is not None:
                self._sweep_points(client, golden_id)
            if golden_id is not None:
                self._destroy_machine(client, golden_id)
                self._golden_id = None
                self._golden_disk_id = None
            elif self._golden_disk_id is not None:
                self._remove_disk(client, self._golden_disk_id)
                self._golden_disk_id = None
            raise

    # --------------------------------------------------------------- candidates

    def _apply_patch(self, client: virtax.Client, machine_id: str, diff: str) -> ExecResult:
        """Applies a unified diff with ``patch -p1``, or with Python where the image has no patch."""
        patch_path = posixpath.join(self._workdir, PATCH_FILE)
        client.fs.write(machine_id, patch_path, _as_bytes(diff))
        try:
            applied: ExecResult | None = self._exec(
                client, machine_id, ["patch", "-p1", "--batch", "-i", PATCH_FILE]
            )
        except virtax.VirtaxError:
            applied = None  # the command could not be started at all
        if applied is not None and applied.code not in (126, 127):
            return applied
        script_path = posixpath.join(self._workdir, APPLY_SCRIPT_FILE)
        client.fs.write(machine_id, script_path, _PY_APPLY_SCRIPT.encode("utf-8"))
        return self._exec(client, machine_id, ["python3", APPLY_SCRIPT_FILE, PATCH_FILE])

    def _apply_and_test_legacy(
        self,
        client: virtax.Client,
        machine_id: str,
        spec: PatchSpec,
        result: CandidateResult,
        fail: Callable[..., None],
    ) -> bool:
        """Apply files/diff/setup and run tests using separate ``inside.exec`` calls."""
        started = _now_ms()
        applied_ok = True
        try:
            if spec.files:
                self._write_files(client, machine_id, spec.files, {self._workdir})
            if spec.patch_diff:
                patched = self._apply_patch(client, machine_id, spec.patch_diff)
                if not patched.ok:
                    fail("apply_failed", f"patch {patched.describe()}", patched)
                    applied_ok = False
            if applied_ok and spec.setup_cmd:
                setup = self._exec(client, machine_id, spec.setup_cmd)
                if not setup.ok:
                    fail("apply_failed", f"setup_cmd {setup.describe()}", setup)
                    applied_ok = False
        except ValueError as error:
            fail("apply_failed", str(error))
            applied_ok = False
        result.apply_ms = _now_ms() - started
        self._emit("candidate_applied", candidate=spec.name, ok=applied_ok, ms=result.apply_ms)
        if not applied_ok:
            return False

        if spec.test_cmd:
            tested = self._exec(client, machine_id, spec.test_cmd)
            result.test_ms = tested.wall_ms
            result.test_exit_code = tested.code
            result.stdout_tail = _tail(tested.stdout)
            result.stderr_tail = _tail(tested.stderr)
            self._emit(
                "candidate_tested", candidate=spec.name, exit_code=tested.code, ok=tested.ok, ms=tested.wall_ms
            )
            if not tested.ok:
                fail("test_failed", f"test_cmd {tested.describe()}", tested)
                return False
        return True

    def _record_batched_samples(
        self,
        spec: PatchSpec,
        stdout: str,
        wall_ms: float,
        warmups: int,
        total: int,
        *,
        prior_stage_ms: float = 0.0,
    ) -> tuple[list[float], float]:
        """Parse batched ``BENCH_MS=`` lines, emit ``bench_sample`` events, and return ``(samples, overhead_ms)``."""
        samples: list[float] = []
        reported = parse_batched_bench_ms(stdout, total)
        if len(reported) == total:
            overhead_ms = max(0.0, wall_ms - prior_stage_ms - sum(reported))
            for index, sample in enumerate(reported):
                is_warmup = index < warmups
                self._emit(
                    "bench_sample",
                    candidate=spec.name,
                    warmup=is_warmup,
                    run=index + 1 if is_warmup else index - warmups + 1,
                    ms=sample,
                    source="BENCH_MS",
                )
                if not is_warmup:
                    samples.append(sample)
        elif reported:
            overhead_ms = 0.0
            if warmups >= 1 and len(reported) <= warmups:
                for index, sample in enumerate(reported):
                    self._emit(
                        "bench_sample",
                        candidate=spec.name,
                        warmup=True,
                        run=index + 1,
                        ms=sample,
                        source="BENCH_MS",
                    )
            else:
                skip = warmups if warmups >= 1 else 0
                for index, sample in enumerate(reported):
                    is_warmup = index < skip
                    self._emit(
                        "bench_sample",
                        candidate=spec.name,
                        warmup=is_warmup,
                        run=index + 1 if is_warmup else index - skip + 1,
                        ms=sample,
                        source="BENCH_MS",
                    )
                    if not is_warmup:
                        samples.append(sample)
        else:
            bench_wall = max(0.0, wall_ms - prior_stage_ms)
            per_run = bench_wall / max(1, total)
            overhead_ms = 0.0
            self._emit(
                "bench_sample",
                candidate=spec.name,
                warmup=False,
                run=1,
                ms=per_run,
                source="wall",
            )
            samples.append(per_run)
        return samples, overhead_ms

    def _run_driver_single_exec(
        self,
        client: virtax.Client,
        machine_id: str,
        spec: PatchSpec,
        result: CandidateResult,
        fail: Callable[..., None],
        *,
        include_bench: bool,
        warmups: int,
        total: int,
    ) -> tuple[bool, list[float] | None]:
        """Run apply, test, and optionally batched bench in one ``inside.exec`` via the baked driver."""
        started = _now_ms()
        patch_file = ""
        try:
            if spec.files:
                self._write_files(client, machine_id, spec.files, {self._workdir})
            if spec.patch_diff:
                patch_path = posixpath.join(self._workdir, PATCH_FILE)
                client.fs.write(machine_id, patch_path, _as_bytes(spec.patch_diff))
                patch_file = PATCH_FILE
        except ValueError as error:
            result.apply_ms = _now_ms() - started
            fail("apply_failed", str(error))
            self._emit("candidate_applied", candidate=spec.name, ok=False, ms=result.apply_ms)
            return False, None
        file_write_ms = _now_ms() - started

        bench_cmd = spec.bench_cmd if include_bench and spec.bench_cmd else None
        bench_total = total if bench_cmd else 0
        has_apply_step = bool(patch_file or spec.setup_cmd)
        multiplier = float(
            max(1, (1 if has_apply_step else 0) + (1 if spec.test_cmd else 0) + bench_total)
        )
        command = build_single_exec_cmd(
            patch_file=patch_file,
            setup_cmd=spec.setup_cmd,
            test_cmd=spec.test_cmd,
            bench_cmd=bench_cmd,
            total_bench_runs=bench_total,
        )
        stage_timeout = max(1, int(math.ceil(float(self.config.exec_timeout_sec))))
        exec_env = {**BENCH_ENV, "ARENA_STAGE_TIMEOUT": str(stage_timeout)}
        ran = self._exec(
            client,
            machine_id,
            command,
            env=exec_env,
            timeout_multiplier=multiplier,
        )
        parsed = parse_driver_output(ran.stdout)
        result.apply_ms = file_write_ms + parsed.stage_apply_ms
        if parsed.test_seen:
            result.test_ms = parsed.stage_test_ms
            result.test_exit_code = parsed.test_exit_code

        # Handle apply failure (explicit marker, or non-ok exit with no markers).
        if parsed.has_markers and not parsed.apply_ok:
            self._emit("candidate_applied", candidate=spec.name, ok=False, ms=result.apply_ms)
            reason = parsed.apply_fail_reason
            if reason.startswith("setup:"):
                fail("apply_failed", f"setup_cmd exited with code {reason.split(':', 1)[1]}")
            else:
                fail("apply_failed", f"patch exited with code {reason}" if reason else f"patch {ran.describe()}")
            result.stdout_tail = _tail(parsed.apply_output)
            result.stderr_tail = _tail(ran.stderr)
            return False, None

        if not parsed.has_markers:
            result.stdout_tail = _tail(ran.stdout)
            result.stderr_tail = _tail(ran.stderr)
            if ran.ok:
                self._emit("candidate_applied", candidate=spec.name, ok=False, ms=result.apply_ms)
                fail("error", f"guest driver exited without markers ({ran.describe()})", ran)
            elif has_apply_step:
                self._emit("candidate_applied", candidate=spec.name, ok=False, ms=result.apply_ms)
                kind = "patch" if patch_file else "setup_cmd"
                fail("apply_failed", f"{kind} {ran.describe()}", ran)
            elif spec.test_cmd:
                result.test_exit_code = ran.code
                self._emit("candidate_applied", candidate=spec.name, ok=True, ms=result.apply_ms)
                self._emit("candidate_tested", candidate=spec.name, exit_code=ran.code, ok=False, ms=ran.wall_ms)
                fail("test_failed", f"test_cmd {ran.describe()}", ran)
            else:
                self._emit("candidate_applied", candidate=spec.name, ok=True, ms=result.apply_ms)
                fail("bench_failed", f"batched bench {ran.describe()}", ran)
            return False, None

        self._emit("candidate_applied", candidate=spec.name, ok=True, ms=result.apply_ms)

        if spec.test_cmd:
            if parsed.test_seen and not parsed.test_ok:
                self._emit(
                    "candidate_tested",
                    candidate=spec.name,
                    exit_code=parsed.test_exit_code,
                    ok=False,
                    ms=parsed.stage_test_ms,
                )
                fail("test_failed", f"test_cmd exited with code {parsed.test_exit_code}")
                result.stdout_tail = _tail(parsed.test_output)
                result.stderr_tail = _tail(ran.stderr)
                return False, None
            if not parsed.test_seen and not ran.ok:
                result.test_exit_code = ran.code
                self._emit("candidate_tested", candidate=spec.name, exit_code=ran.code, ok=False, ms=ran.wall_ms)
                fail("test_failed", f"test_cmd {ran.describe()}", ran)
                result.stdout_tail = _tail(parsed.test_output or ran.stdout)
                result.stderr_tail = _tail(ran.stderr)
                return False, None
            if parsed.test_seen:
                result.test_exit_code = 0
                result.stdout_tail = _tail(parsed.test_output)
                result.stderr_tail = _tail(ran.stderr)
                self._emit(
                    "candidate_tested",
                    candidate=spec.name,
                    exit_code=0,
                    ok=True,
                    ms=parsed.stage_test_ms,
                )
            elif not include_bench or not ran.ok:
                result.test_exit_code = ran.code
                self._emit(
                    "candidate_tested",
                    candidate=spec.name,
                    exit_code=ran.code,
                    ok=ran.ok,
                    ms=parsed.stage_test_ms or ran.wall_ms,
                )
            else:
                result.test_exit_code = 0
                self._emit(
                    "candidate_tested",
                    candidate=spec.name,
                    exit_code=0,
                    ok=True,
                    ms=parsed.stage_test_ms,
                )

        if not include_bench:
            return True, None
        if not spec.bench_cmd:
            fail("bench_failed", "bench_cmd is empty")
            return False, None

        if not ran.ok or parsed.bench_fail_code is not None:
            if parsed.bench_fail_code is not None and parsed.bench_fail_iter is not None:
                detail = f"bench run {parsed.bench_fail_iter} exited with code {parsed.bench_fail_code}"
            else:
                detail = f"batched bench {ran.describe()}"
            fail("bench_failed", detail)
            result.stdout_tail = _tail(parsed.bench_output)
            result.stderr_tail = _tail(ran.stderr)
            return False, None

        samples, overhead_ms = self._record_batched_samples(
            spec,
            parsed.bench_output,
            ran.wall_ms,
            warmups,
            total,
            prior_stage_ms=parsed.stage_apply_ms + parsed.stage_test_ms,
        )
        result.exec_overhead_ms = overhead_ms
        result.stdout_tail = _tail_keeping_checksum(parsed.bench_output)
        result.stderr_tail = _tail(ran.stderr)
        if not samples:
            fail(
                "bench_failed",
                f"incomplete batched bench output: no measured samples after {warmups} warmup run(s)",
            )
            return False, None
        return True, samples

    def _run_unbatched_bench(
        self,
        client: virtax.Client,
        machine_id: str,
        spec: PatchSpec,
        result: CandidateResult,
        fail: Callable[..., None],
        warmups: int,
        total: int,
    ) -> list[float] | None:
        samples: list[float] = []
        overhead = 0.0
        checksums: set[str] = set()
        for index in range(total):
            is_warmup = index < warmups
            ran = self._exec(client, machine_id, spec.bench_cmd, env=BENCH_ENV)
            if not ran.ok:
                kind = "warmup" if is_warmup else "bench"
                number = index + 1 if is_warmup else index - warmups + 1
                fail("bench_failed", f"{kind} run {number} {ran.describe()}", ran)
                return None
            reported = parse_bench_ms(ran.stdout)
            if reported is not None:
                overhead += max(0.0, ran.wall_ms - reported)
            sample = reported if reported is not None else ran.wall_ms
            self._emit(
                "bench_sample",
                candidate=spec.name,
                warmup=is_warmup,
                run=index + 1 if is_warmup else index - warmups + 1,
                ms=sample,
                source="BENCH_MS" if reported is not None else "wall",
            )
            if not is_warmup:
                samples.append(sample)
                result.stdout_tail = _tail_keeping_checksum(ran.stdout, checksums)
                result.stderr_tail = _tail(ran.stderr)
        result.exec_overhead_ms = overhead
        return samples

    def evaluate_candidate(self, point_id: str, spec: PatchSpec) -> CandidateResult:
        """Evaluates one candidate in a fresh microVM forked from ``point_id``.

        Never raises for a failing candidate: what went wrong is reported in the
        result's ``status`` and ``error``. The fork is always stopped and removed.
        """
        return self._evaluate(point_id, spec, _slug(spec.name))

    def _evaluate(
        self,
        point_id: str,
        spec: PatchSpec,
        name_suffix: str,
        *,
        premade_disk: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> CandidateResult:
        cfg = self.config
        result = CandidateResult(
            name=spec.name,
            machine_id="",
            status="error",
            fork_ms=0.0,
            apply_ms=0.0,
            test_ms=0.0,
            test_exit_code=None,
            bench_stats=None,
            verdict="failed",
        )
        client: virtax.Client | None = None
        machine_id: str | None = None
        disk_handed_to_create = False
        self._emit("candidate_started", candidate=spec.name)

        def fail(status: str, message: str, last: ExecResult | None = None) -> None:
            result.status = status
            result.error = message
            if last is not None:
                result.stdout_tail = _tail(last.stdout)
                result.stderr_tail = _tail(last.stderr)

        try:
            if cancel_event is not None and cancel_event.is_set():
                fail("error", "cancelled after evaluation timeout")
                return result
            client = self._client()

            # Fork: a new machine that carries on from the point, with a disk of its own.
            started = _now_ms()
            if cancel_event is not None and cancel_event.is_set():
                fail("error", "cancelled after evaluation timeout")
                return result
            if premade_disk is not None:
                fork_spec: Any = virtax.FromPoint(point=point_id, disk=premade_disk)
            else:
                fork_spec = client.image.point(point_id)
            disk_handed_to_create = True
            machine = self._create(
                client,
                fork_spec,
                self._name(f"c-{name_suffix}"),
                labels=self._labels(ROLE_FORK, **{LABEL_CANDIDATE: _slug(spec.name, 60)}),
            )
            result.fork_ms = _now_ms() - started
            machine_id = _ref_id(machine)
            result.machine_id = machine_id
            self._emit("candidate_forked", candidate=spec.name, machine_id=machine_id, ms=result.fork_ms)

            warmups = max(int(cfg.warmup_runs), 0)
            measured = max(int(cfg.bench_runs), 1)
            total = warmups + measured

            if cfg.single_exec and cfg.batch_bench:
                # Fold apply + test + batched bench into one exec round trip, serialized on bench_slots.
                with self._bench_semaphore:
                    if cancel_event is not None and cancel_event.is_set():
                        fail("error", "cancelled after evaluation timeout")
                        return result
                    ok, samples = self._run_driver_single_exec(
                        client, machine_id, spec, result, fail,
                        include_bench=True, warmups=warmups, total=total,
                    )
                if not ok or samples is None:
                    return result
                result.bench_stats = compute_timing_stats(samples)
                result.status = "pass"
                result.verdict = "pending"
                return result

            if cfg.single_exec:
                ok, _ = self._run_driver_single_exec(
                    client, machine_id, spec, result, fail,
                    include_bench=False, warmups=warmups, total=total,
                )
                if not ok:
                    return result
            else:
                if not self._apply_and_test_legacy(client, machine_id, spec, result, fail):
                    return result

            # Bench: serialize timing measurements on bench_slots while keeping fork/apply/test parallel.
            if not spec.bench_cmd:
                fail("bench_failed", "bench_cmd is empty")
                return result
            with self._bench_semaphore:
                if cancel_event is not None and cancel_event.is_set():
                    fail("error", "cancelled after evaluation timeout")
                    return result
                if cfg.batch_bench:
                    command = build_batched_bench_cmd(spec.bench_cmd, total)
                    ran = self._exec(
                        client,
                        machine_id,
                        command,
                        env=BENCH_ENV,
                        timeout_multiplier=float(total),
                    )
                    if not ran.ok:
                        fail("bench_failed", f"batched bench {ran.describe()}", ran)
                        return result
                    samples, overhead_ms = self._record_batched_samples(spec, ran.stdout, ran.wall_ms, warmups, total)
                    result.exec_overhead_ms = overhead_ms
                    result.stdout_tail = _tail_keeping_checksum(ran.stdout)
                    result.stderr_tail = _tail(ran.stderr)
                    if not samples:
                        fail(
                            "bench_failed",
                            f"incomplete batched bench output: no measured samples after {warmups} warmup run(s)",
                        )
                        return result
                else:
                    maybe_samples = self._run_unbatched_bench(
                        client, machine_id, spec, result, fail, warmups, total
                    )
                    if maybe_samples is None:
                        return result
                    samples = maybe_samples
            result.bench_stats = compute_timing_stats(samples)
            result.status = "pass"
            result.verdict = "pending"
            return result
        except Exception as error:
            fail("error", f"{type(error).__name__}: {error}")
            result.bench_stats = None
            result.verdict = "failed"
            return result
        finally:
            unhanded = premade_disk if premade_disk is not None and not disk_handed_to_create else None
            if not self._defer_or_destroy(client if client is not None else self.client, machine_id, unhanded, result):
                if machine_id is not None:
                    leak = f"machine {machine_id} could not be removed"
                    result.error = f"{result.error}; {leak}" if result.error else leak
            self._emit(
                "candidate_finished",
                candidate=spec.name,
                machine_id=result.machine_id,
                status=result.status,
                median_ms=result.bench_stats.median_ms if result.bench_stats is not None else None,
                exec_overhead_ms=result.exec_overhead_ms,
                error=result.error,
            )

    def _run_interleaved(
        self,
        point_id: str,
        specs: Sequence[PatchSpec],
        claim_disk: Callable[[], str | None],
    ) -> list[CandidateResult]:
        """Fork/apply/test candidates in parallel, then alternate baseline and candidate bench samples."""
        cfg = self.config
        warmups = max(int(cfg.warmup_runs), 0)
        measured = max(int(cfg.bench_runs), 1)
        workers = max(1, min(int(cfg.max_concurrency), len(specs)))

        results: list[CandidateResult] = [
            CandidateResult(
                name=spec.name,
                machine_id="",
                status="error",
                fork_ms=0.0,
                apply_ms=0.0,
                test_ms=0.0,
                test_exit_code=None,
                bench_stats=None,
                verdict="failed",
            )
            for spec in specs
        ]
        alive: dict[int, tuple[PatchSpec, str, virtax.Client]] = {}
        alive_lock = threading.Lock()
        cancelled = threading.Event()

        def prepare_one(index: int, spec: PatchSpec) -> None:
            result = results[index]
            client: virtax.Client | None = None
            machine_id: str | None = None
            premade_disk = claim_disk()
            disk_handed_to_create = False
            self._emit("candidate_started", candidate=spec.name)

            def fail(status: str, message: str, last: ExecResult | None = None) -> None:
                result.status = status
                result.error = message
                if last is not None:
                    result.stdout_tail = _tail(last.stdout)
                    result.stderr_tail = _tail(last.stderr)

            keep_alive = False
            try:
                if cancelled.is_set():
                    fail("error", "cancelled after setup timeout")
                    return
                client = self._client()
                if cancelled.is_set():
                    fail("error", "cancelled after setup timeout")
                    return
                started = _now_ms()
                if premade_disk is not None:
                    fork_spec: Any = virtax.FromPoint(point=point_id, disk=premade_disk)
                else:
                    fork_spec = client.image.point(point_id)
                disk_handed_to_create = True
                machine = self._create(
                    client,
                    fork_spec,
                    self._name(f"c-{index}-{_slug(spec.name)}"),
                    labels=self._labels(ROLE_FORK, **{LABEL_CANDIDATE: _slug(spec.name, 60)}),
                )
                result.fork_ms = _now_ms() - started
                machine_id = _ref_id(machine)
                result.machine_id = machine_id
                self._emit("candidate_forked", candidate=spec.name, machine_id=machine_id, ms=result.fork_ms)
                if cancelled.is_set():
                    fail("error", "cancelled after setup timeout")
                    return

                if cfg.single_exec:
                    ok, _ = self._run_driver_single_exec(
                        client, machine_id, spec, result, fail,
                        include_bench=False, warmups=warmups, total=warmups + measured,
                    )
                else:
                    ok = self._apply_and_test_legacy(client, machine_id, spec, result, fail)
                if not ok:
                    return
                if not spec.bench_cmd:
                    fail("bench_failed", "bench_cmd is empty")
                    return
                with alive_lock:
                    if cancelled.is_set():
                        fail("error", "cancelled after setup timeout")
                        return
                    alive[index] = (spec, machine_id, client)
                    keep_alive = True
            except Exception as error:
                fail("error", f"{type(error).__name__}: {error}")
                result.bench_stats = None
                result.verdict = "failed"
            finally:
                if not keep_alive:
                    unhanded = premade_disk if premade_disk is not None and not disk_handed_to_create else None
                    if not self._defer_or_destroy(
                        client if client is not None else self.client, machine_id, unhanded, result
                    ):
                        if machine_id is not None:
                            leak = f"machine {machine_id} could not be removed"
                            result.error = f"{result.error}; {leak}" if result.error else leak
                    self._emit(
                        "candidate_finished",
                        candidate=spec.name,
                        machine_id=result.machine_id,
                        status=result.status,
                        median_ms=None,
                        exec_overhead_ms=result.exec_overhead_ms,
                        error=result.error,
                    )

        try:
            future_timeout = self._future_timeout_sec()
            deadline = time.monotonic() + future_timeout
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="arena-fork")
            timed_out = False
            futures = []
            try:
                futures = [pool.submit(self._run_worker, prepare_one, index, spec) for index, spec in enumerate(specs)]
                for future in futures:
                    future.result(timeout=max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                timed_out = True
                cancelled.set()
                for future in futures:
                    future.cancel()
                futures_wait(futures, timeout=min(_TIMEOUT_DRAIN_SEC, future_timeout * 0.25))
                raise ArenaError(f"interleaved candidate setup timed out after {future_timeout:.1f}s")
            except BaseException:
                cancelled.set()
                raise
            finally:
                pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

            if alive:
                base_idx = next((i for i, spec in enumerate(specs) if spec.name == "baseline"), 0)
                bench_order = ([base_idx] if base_idx in alive else []) + [
                    i for i in range(len(specs)) if i in alive and i != base_idx
                ]
                samples_by_idx: dict[int, list[float]] = {i: [] for i in bench_order}
                overhead_by_idx: dict[int, float] = {i: 0.0 for i in bench_order}
                checksums_by_idx: dict[int, set[str]] = {i: set() for i in bench_order}

                def drop_alive(idx: int) -> None:
                    if idx in bench_order:
                        bench_order.remove(idx)

                with self._bench_semaphore:
                    for warmup_idx in range(warmups):
                        for idx in list(bench_order):
                            spec, machine_id, client = alive[idx]
                            res = results[idx]
                            try:
                                ran = self._exec(client, machine_id, spec.bench_cmd, env=BENCH_ENV)
                            except Exception as error:
                                res.status = "error"
                                res.error = f"{type(error).__name__}: {error}"
                                drop_alive(idx)
                                continue
                            if not ran.ok:
                                res.status = "bench_failed"
                                res.error = f"warmup run {warmup_idx + 1} {ran.describe()}"
                                res.stdout_tail = _tail(ran.stdout)
                                res.stderr_tail = _tail(ran.stderr)
                                drop_alive(idx)
                                continue
                            reported = parse_bench_ms(ran.stdout)
                            if reported is not None:
                                overhead_by_idx[idx] += max(0.0, ran.wall_ms - reported)
                            sample = reported if reported is not None else ran.wall_ms
                            self._emit(
                                "bench_sample",
                                candidate=spec.name,
                                warmup=True,
                                run=warmup_idx + 1,
                                ms=sample,
                                source="BENCH_MS" if reported is not None else "wall",
                            )

                    for round_idx in range(measured):
                        round_order = (
                            list(bench_order) if round_idx % 2 == 0 else list(reversed(bench_order))
                        )
                        for idx in round_order:
                            if idx not in bench_order:
                                continue
                            spec, machine_id, client = alive[idx]
                            res = results[idx]
                            try:
                                ran = self._exec(client, machine_id, spec.bench_cmd, env=BENCH_ENV)
                            except Exception as error:
                                res.status = "error"
                                res.error = f"{type(error).__name__}: {error}"
                                drop_alive(idx)
                                continue
                            if not ran.ok:
                                res.status = "bench_failed"
                                res.error = f"bench run {round_idx + 1} {ran.describe()}"
                                res.stdout_tail = _tail(ran.stdout)
                                res.stderr_tail = _tail(ran.stderr)
                                drop_alive(idx)
                                continue
                            reported = parse_bench_ms(ran.stdout)
                            if reported is not None:
                                overhead_by_idx[idx] += max(0.0, ran.wall_ms - reported)
                            sample = reported if reported is not None else ran.wall_ms
                            self._emit(
                                "bench_sample",
                                candidate=spec.name,
                                warmup=False,
                                run=round_idx + 1,
                                round=round_idx + 1,
                                ms=sample,
                                source="BENCH_MS" if reported is not None else "wall",
                            )
                            samples_by_idx[idx].append(sample)
                            res.stdout_tail = _tail_keeping_checksum(ran.stdout, checksums_by_idx[idx])
                            res.stderr_tail = _tail(ran.stderr)

                for idx in bench_order:
                    res = results[idx]
                    res.exec_overhead_ms = overhead_by_idx[idx]
                    res.bench_stats = compute_timing_stats(samples_by_idx[idx])
                    res.status = "pass"
                    res.verdict = "pending"
        finally:
            cancelled.set()
            with alive_lock:
                alive_snapshot = sorted(alive.items())
                alive.clear()
            for idx, (spec, machine_id, client) in alive_snapshot:
                res = results[idx]
                if not self._defer_or_destroy(client, machine_id, None, res):
                    leak = f"machine {machine_id} could not be removed"
                    res.error = f"{res.error}; {leak}" if res.error else leak
                self._emit(
                    "candidate_finished",
                    candidate=spec.name,
                    machine_id=res.machine_id,
                    status=res.status,
                    median_ms=res.bench_stats.median_ms if res.bench_stats is not None else None,
                    exec_overhead_ms=res.exec_overhead_ms,
                    error=res.error,
                )
        return results

    # ---------------------------------------------------------------------- run

    @staticmethod
    def _assign_verdicts(
        results: Sequence[CandidateResult],
        noise_floor_pct: float = 1.5,
    ) -> CandidateResult | None:
        """Sets each result's verdict and speedup against the reference; answers the reference."""
        baseline = next((one for one in results if one.name == "baseline"), None)
        if baseline is not None and (baseline.status != "pass" or baseline.bench_stats is None):
            # Without its baseline a run proves nothing; never score against another candidate.
            for one in results:
                one.speedup_vs_baseline = None
                one.verdict = "failed"
                if one is not baseline and not one.error:
                    one.error = "baseline failed"
            return None
        passing = [one for one in results if one.status == "pass" and one.bench_stats is not None]
        reference = next((one for one in passing if one.name == "baseline"), passing[0] if passing else None)
        for one in results:
            if one is reference:
                one.speedup_vs_baseline = 1.0
                one.verdict = "baseline"
            elif reference is not None and one.status == "pass" and one.bench_stats is not None:
                assert reference.bench_stats is not None
                one.speedup_vs_baseline, one.verdict = evaluate_verdict(
                    reference.bench_stats,
                    one.bench_stats,
                    noise_floor_pct=noise_floor_pct,
                )
            else:
                one.speedup_vs_baseline = None
                one.verdict = "failed"
        return reference

    def _cluster_api(self) -> str:
        api = getattr(self.client, "api", None)
        if isinstance(api, str) and api:
            return api
        api = getattr(getattr(self.client, "_wire", None), "api", None)
        if isinstance(api, str) and api:
            return api
        return os.environ.get("VIRTAX_API", "")

    def _cluster_build(self) -> str:
        try:
            raw_build = self.client.cluster.version().build
        except Exception:
            return "unknown"
        if raw_build is None:
            return "unknown"
        build = str(raw_build).strip()
        return build or "unknown"

    def run(
        self,
        seed_files: Mapping[str, str | bytes],
        patches: Sequence[PatchSpec],
        setup_cmd: Sequence[str] | None = None,
    ) -> ArenaReport:
        """Prepares the golden Point, evaluates every patch in its own fork and reports.

        Candidates run with at most ``config.max_concurrency`` forks alive at once
        and are reported in the order given. Speedups and verdicts are measured
        against the candidate named ``"baseline"``; when that one fails, nothing
        is scored. Without a ``"baseline"`` the first passing candidate is the
        reference. A Point that is not cached is removed when the run ends,
        however it ends.
        """
        specs = list(patches)
        if not specs:
            raise ValueError("run() needs at least one patch to evaluate")
        names = [spec.name for spec in specs]
        if len(set(names)) != len(names):
            raise ValueError(f"patch names must be unique, got {names!r}")

        cfg = self.config
        with self._clients_lock:
            self._clients_closed = False
        started = _now_ms()
        created_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self._emit("arena_started", image=cfg.image, candidates=names, max_concurrency=cfg.max_concurrency)
        try:
            build = self._cluster_build()
            warm_bench_cmd = next(
                (spec.bench_cmd for spec in specs if spec.name == "baseline" and spec.bench_cmd),
                next((spec.bench_cmd for spec in specs if spec.bench_cmd), None),
            )
            _golden_id, point_id, golden_boot_ms, point_capture_ms = self.prepare_golden(
                seed_files,
                setup_cmd,
                warm_bench_cmd=warm_bench_cmd,
                cluster_build=build,
            )
            premade_disks = self._premake_fork_disks(self.client, point_id, len(specs))
            premade_lock = threading.Lock()

            def claim_disk() -> str | None:
                with premade_lock:
                    if not premade_disks:
                        return None
                    return premade_disks.pop(0)

            self._defer_active = bool(self._defer_teardown and len(specs) > 1)
            try:
                if cfg.interleave_ab and len(specs) >= 2:
                    results = self._run_interleaved(point_id, specs, claim_disk)
                else:
                    workers = max(1, min(int(cfg.max_concurrency), len(specs)))
                    cancelled = threading.Event()

                    def eval_one(index: int, spec: PatchSpec) -> CandidateResult:
                        if cancelled.is_set():
                            raise ArenaError(f"candidate {spec.name} cancelled after evaluation timeout")
                        disk = claim_disk()
                        if cancelled.is_set():
                            if disk is not None:
                                self._remove_disk(self.client, disk)
                            raise ArenaError(f"candidate {spec.name} cancelled after evaluation timeout")
                        try:
                            return self._evaluate(
                                point_id,
                                spec,
                                f"{index}-{_slug(spec.name)}",
                                premade_disk=disk,
                                cancel_event=cancelled,
                            )
                        except BaseException:
                            if disk is not None:
                                self._remove_disk(self.client, disk)
                            raise

                    future_timeout = self._future_timeout_sec()
                    deadline = time.monotonic() + future_timeout
                    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="arena-fork")
                    timed_out = False
                    futures = []
                    try:
                        futures = [pool.submit(self._run_worker, eval_one, index, spec) for index, spec in enumerate(specs)]
                        results = [future.result(timeout=max(0.0, deadline - time.monotonic())) for future in futures]
                    except TimeoutError:
                        timed_out = True
                        cancelled.set()
                        for future in futures:
                            future.cancel()
                        futures_wait(futures, timeout=min(_TIMEOUT_DRAIN_SEC, future_timeout * 0.25))
                        raise ArenaError(f"candidate evaluation timed out after {future_timeout:.1f}s")
                    except BaseException:
                        cancelled.set()
                        raise
                    finally:
                        pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
            finally:
                self._defer_active = False
                self._drain_pending_teardowns()
                with premade_lock:
                    leftovers, premade_disks = list(premade_disks), []
                for disk_id in leftovers:
                    self._remove_disk(self.client, disk_id)
            reference = self._assign_verdicts(results, noise_floor_pct=cfg.noise_floor_pct)
            self._emit(
                "verdicts_assigned",
                reference=reference.name if reference is not None else None,
                verdicts={one.name: one.verdict for one in results},
            )
        except BaseException as error:
            self._emit("arena_failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self._teardown()

        report = ArenaReport(
            arena_id=self.arena_id,
            created_at=created_at,
            cluster_api=self._cluster_api(),
            cluster_build=build,
            image=cfg.image,
            point_id=point_id,
            golden_boot_ms=golden_boot_ms,
            point_capture_ms=point_capture_ms,
            total_wall_ms=_now_ms() - started,
            config=cfg,
            results=results,
            point_cache_hit=self._last_point_cache_hit,
            oci_disk_reused=self._last_oci_disk_reused,
        )
        self._emit(
            "arena_finished",
            total_wall_ms=report.total_wall_ms,
            passed=sum(1 for one in results if one.status == "pass"),
            failed=sum(1 for one in results if one.status != "pass"),
            point_cache_hit=report.point_cache_hit,
            oci_disk_reused=report.oci_disk_reused,
        )
        return report

    def _teardown(self) -> None:
        """Removes what a run still holds: forks, non-cached Points, and golden unless kept."""
        client = self.client
        keep = self._golden_id if self.config.keep_golden else None
        for machine_id in sorted(self.live_machines):
            if machine_id != keep:
                self._destroy_machine(client, machine_id)
        if keep is None:
            self._golden_id = None
            self._golden_disk_id = None
        for point_id in sorted(self.live_points):
            if self.config.use_point_cache and point_id in self._cached_points:
                continue
            if self._remove_point(client, point_id):
                self._emit("point_removed", point_id=point_id)
        self._close_thread_clients()

    # ------------------------------------------------------------------ cleanup

    def cleanup(self, purge_cache: bool = False) -> dict[str, int]:
        """Removes machines and uncached points labelled with this arena's namespace.

        Cached Points (labelled with ``LABEL_POINT_KEY``) and pristine base disks
        (labelled with ``ROLE_BASE_DISK``) are preserved unless ``purge_cache=True``.
        One item that cannot be removed does not stop the rest.
        """
        client = self.client
        labels = {LABEL_NAMESPACE: self.config.label_namespace}
        machines_removed = 0
        points_removed = 0
        disks_removed = 0
        for machine in list(client.machine.list(labels=labels)):
            if self._destroy_machine(client, _ref_id(machine), getattr(machine, "phase", None)):
                machines_removed += 1
        for point in list(client.point.list(labels=labels)):
            point_labels = getattr(point, "labels", None) or {}
            if (
                not purge_cache
                and LABEL_POINT_KEY in point_labels
                and getattr(point, "failed", None) is None
                and getattr(point, "doubtful", None) is None
            ):
                continue
            if self._remove_point(client, _ref_id(point)):
                points_removed += 1
        for disk in list(client.disk.list(labels=labels)):
            disk_labels = getattr(disk, "labels", None) or {}
            role = disk_labels.get(LABEL_ROLE)
            managed = disk_labels.get(LABEL_MANAGED) == LABEL_MANAGED_VAL
            if (purge_cache and role in (ROLE_BASE_DISK, ROLE_DISK)) or (not purge_cache and managed):
                if self._remove_disk(client, _ref_id(disk)):
                    disks_removed += 1
        if not purge_cache and disks_removed:
            self._emit("managed_disks_removed", disks_removed=disks_removed)
        self._golden_id = None
        self._golden_disk_id = None
        if purge_cache:
            self._emit(
                "cleanup_done",
                machines_removed=machines_removed,
                points_removed=points_removed,
                disks_removed=disks_removed,
            )
            return {
                "machines_removed": machines_removed,
                "points_removed": points_removed,
                "disks_removed": disks_removed,
            }
        self._emit("cleanup_done", machines_removed=machines_removed, points_removed=points_removed)
        return {"machines_removed": machines_removed, "points_removed": points_removed}


# ------------------------------------------------------------------------ demo


def _demo_dir() -> Path:
    override = os.environ.get(DEMO_DIR_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "examples" / "demo_patches"


def _read_texts(base: Path, mapping: Mapping[str, str]) -> dict[str, str]:
    return {target: (base / source).read_text(encoding="utf-8") for target, source in mapping.items()}


def _load_spec(path: Path) -> PatchSpec:
    raw = json.loads(path.read_text(encoding="utf-8"))
    files = dict(raw.get("files", {}))
    files.update(_read_texts(path.parent, raw.get("files_from", {})))
    patch_diff = raw.get("patch_diff", "")
    if raw.get("patch_diff_from"):
        patch_diff = (path.parent / raw["patch_diff_from"]).read_text(encoding="utf-8")
    return PatchSpec(
        name=raw["name"],
        files=files,
        patch_diff=patch_diff,
        setup_cmd=raw.get("setup_cmd"),
        test_cmd=raw.get("test_cmd"),
        bench_cmd=list(raw.get("bench_cmd", [])),
        description=raw.get("description", ""),
    )


def _iter_target_files(target: Path) -> Iterable[Path]:
    for path in sorted(target.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            yield path


def load_demo_suite() -> tuple[dict[str, str], list[PatchSpec]]:
    """The bundled demo: a small text index engine with its tests and benchmark, and three candidates.

    Returns ``(seed_files, patches)``. The candidates are ``baseline``,
    ``fast_index_opt`` (a real speedup with identical results) and
    ``broken_logic_bug`` (fast, but fails the correctness tests). The suite is
    read from ``examples/demo_patches`` of the source tree, or from the directory
    the ``VIRTAX_ARENA_DEMO_DIR`` environment variable names.
    """
    base = _demo_dir()
    manifest_path = base / "suite.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"demo suite not found at {base}; set {DEMO_DIR_ENV} to the examples/demo_patches directory"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = base / manifest["target_dir"]
    seed_files = {
        path.relative_to(target).as_posix(): path.read_text(encoding="utf-8") for path in _iter_target_files(target)
    }
    patches = [_load_spec(base / entry) for entry in manifest["candidates"]]
    return seed_files, patches
