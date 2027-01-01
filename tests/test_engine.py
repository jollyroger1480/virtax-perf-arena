"""Tests for virtax_arena.engine against an in-memory fake of the Virtax client.

No cluster is needed: ``FakeClient`` models machines, points, disks, the guest
file system (with copy-on-write fork semantics) and command execution, and it
records every call so that the tests can verify exactly what was asked of the
cluster and that nothing is left behind.
"""
from __future__ import annotations

import datetime
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Set
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import virtax

import virtax_arena
from virtax_arena import engine
from virtax_arena.engine import (
    APPLY_MARKER_FAIL,
    APPLY_MARKER_OK,
    BENCH_ENV,
    BENCH_MARKER_FAIL,
    DRIVER_SCRIPT_PATH,
    LABEL_CANDIDATE,
    LABEL_ID,
    LABEL_NAMESPACE,
    LABEL_POINT_KEY,
    LABEL_ROLE,
    ROLE_BASE_DISK,
    ROLE_DISK,
    STAGE_MS_MARKER,
    TEST_MARKER_FAIL,
    TEST_MARKER_OK,
    ArenaError,
    PatchArena,
    build_batched_bench_cmd,
    compute_point_key,
    load_demo_suite,
    parse_bench_ms,
)
from virtax_arena.models import ArenaConfig, ArenaReport, PatchSpec

# --------------------------------------------------------------------------- fake


def missing(reason: str = "no such thing") -> virtax.Missing:
    return virtax.Missing(SimpleNamespace(), reason)  # type: ignore[arg-type]


def conflict(reason: str = "already there") -> virtax.Conflict:
    return virtax.Conflict(SimpleNamespace(), reason)  # type: ignore[arg-type]


@dataclass
class FakeMachine:
    id: str
    name: str | None
    labels: dict[str, str]
    phase: str = "running"
    shape: Any = None
    files: dict[str, bytes] = field(default_factory=dict)
    dirs: set[str] = field(default_factory=set)
    from_point: str | None = None
    disk: str | None = None


@dataclass
class FakePoint:
    id: str
    of: str
    name: str | None
    labels: dict[str, str]
    files: dict[str, bytes]
    dirs: set[str]
    shape: Any = None
    failed: str | None = None
    pinned: bool = False


@dataclass
class FakeDisk:
    id: str
    ready: bool = True
    failed: str | None = None
    frozen: bool = False
    labels: dict[str, str] = field(default_factory=dict)
    says: Any = None
    doubtful: str | None = None


@dataclass
class PointStart:
    """Stands in for virtax.FromPoint, as client.image.point answers it."""

    point: str


class FakeCommand:
    def __init__(self, events: list[Any]) -> None:
        self._events = events
        self.ended = False
        self.closed = False

    def __enter__(self) -> "FakeCommand":
        return self

    def __exit__(self, *_: object) -> None:
        self.closed = True

    def end(self) -> None:
        self.ended = True

    def __iter__(self):
        assert self.ended, "cmd.end() must be called before reading the command's output"
        return iter(self._events)


ExecHandler = Callable[[FakeMachine, list[str]], Any]


class FakeClient:
    """A thread-safe in-memory Virtax cluster with the surface the arena uses."""

    def __init__(self, handler: ExecHandler | None = None) -> None:
        self.lock = threading.RLock()
        self.handler: ExecHandler = handler or (lambda machine, argv: 0)
        self.machines: dict[str, FakeMachine] = {}
        self.points: dict[str, FakePoint] = {}
        self.disks: dict[str, FakeDisk] = {}
        self.calls: list[tuple[str, tuple, dict]] = []
        self.fail: dict[str, Any] = {}
        self.removed_machines: list[tuple[str, Any]] = []
        self.removed_points: list[str] = []
        self.removed_disks: list[str] = []
        self.max_live_forks = 0
        self.closed = False
        self._counter = 0
        self._wire = SimpleNamespace(api="fake-cluster")

        self.cluster = SimpleNamespace(version=self._version)
        self.disk = SimpleNamespace(list=self._disk_list, copy=self._disk_copy, remove=self._disk_remove)
        self.image = SimpleNamespace(oci=self._image_oci, point=self._image_point)
        self.machine = SimpleNamespace(
            create=self._create, stop=self._stop, remove=self._remove, capture=self._capture, list=self._machine_list
        )
        self.point = SimpleNamespace(
            pin=self._pin, ready=self._point_ready, remove=self._point_remove, list=self._point_list
        )
        self.fs = SimpleNamespace(mkdir=self._mkdir, write=self._write)
        self.inside = SimpleNamespace(exec=self._exec)

    # -- helpers

    def _next(self, prefix: str) -> str:
        with self.lock:
            self._counter += 1
            return f"{prefix}-{self._counter:04d}"

    def _record(self, name: str, /, *args: Any, **kwargs: Any) -> None:
        with self.lock:
            self.calls.append((name, args, kwargs))
        failure = self.fail.get(name)
        if failure is None:
            return
        if callable(failure) and not isinstance(failure, BaseException):
            failure = failure(*args, **kwargs)
        if isinstance(failure, BaseException):
            raise failure

    def calls_named(self, name: str) -> list[tuple[tuple, dict]]:
        with self.lock:
            return [(args, kwargs) for called, args, kwargs in self.calls if called == name]

    def execs(self, machine_id: str | None = None) -> list[list[str]]:
        return [
            list(args[1]) for args, _ in self.calls_named("inside.exec") if machine_id is None or args[0] == machine_id
        ]

    def close(self) -> None:
        self.closed = True

    # -- cluster / disks / images

    def _version(self) -> Any:
        self._record("cluster.version")
        return SimpleNamespace(build="fake-build-1")

    def _disk_list(self, **kwargs: Any) -> list[FakeDisk]:
        self._record("disk.list", **kwargs)
        wanted = kwargs.get("labels") or {}
        unused_only = kwargs.get("unused") is True
        with self.lock:
            used = {m.disk for m in self.machines.values() if m.disk} if unused_only else set()
            return [
                d
                for d in self.disks.values()
                if d.id not in used and all(d.labels.get(k) == v for k, v in wanted.items())
            ]

    def _disk_copy(self, disk: Any, **kwargs: Any) -> FakeDisk:
        disk_id = disk if isinstance(disk, str) else disk.id
        self._record("disk.copy", disk_id, **kwargs)
        with self.lock:
            src = self.disks.get(disk_id)
            if src is None:
                raise missing(f"no such disk {disk_id}")
            copied = FakeDisk(
                id=self._next("disk"),
                labels=dict(kwargs.get("labels") or {}),
                says=src.says,
                doubtful=src.doubtful,
                failed=self.fail.get("disk_copy_failed"),
            )
            self.disks[copied.id] = copied
            return copied

    def _disk_remove(self, disk: Any) -> str:
        disk_id = disk if isinstance(disk, str) else disk.id
        self._record("disk.remove", disk_id)
        with self.lock:
            if disk_id not in self.disks:
                raise missing(f"no such disk {disk_id}")
            del self.disks[disk_id]
            self.removed_disks.append(disk_id)
        return disk_id

    def _image_oci(self, image: str, **kwargs: Any) -> virtax.FromOci:
        self._record("image.oci", image, **kwargs)
        disk = FakeDisk(id=self._next("disk"), labels=dict(kwargs.get("labels") or {}))
        with self.lock:
            self.disks[disk.id] = disk
        return virtax.FromOci(disk=disk.id)

    def _image_point(self, point: Any) -> PointStart:
        point_id = point if isinstance(point, str) else point.id
        self._record("image.point", point_id)
        with self.lock:
            if point_id not in self.points:
                raise missing(f"no such point {point_id}")
        return PointStart(point=point_id)

    # -- machines

    def _create(self, start: Any, **kwargs: Any) -> Any:
        self._record("machine.create", start, **kwargs)
        assert kwargs.get("wait") is True, "the arena must wait for machines to arrive"
        machine = FakeMachine(
            id=self._next("m"), name=kwargs.get("name"), labels=dict(kwargs.get("labels") or {})
        )
        with self.lock:
            if isinstance(start, PointStart):
                forbidden = {"cpus", "memory", "command", "args", "workdir"} & set(kwargs)
                assert not forbidden, f"a machine from a point takes none of {sorted(forbidden)}"
                point = self.points[start.point]
                machine.files = dict(point.files)
                machine.dirs = set(point.dirs)
                machine.from_point = point.id
                machine.shape = point.shape
            else:
                assert isinstance(start, virtax.FromOci)
                if kwargs.get("command") is not None:
                    assert kwargs.get("args") is not None, "args must be explicit, else the image CMD is appended"
                machine.disk = str(start.disk)
                machine.shape = SimpleNamespace(cpus=kwargs.get("cpus"), memory=kwargs.get("memory"))
            self.machines[machine.id] = machine
            live_forks = sum(1 for one in self.machines.values() if one.from_point is not None)
            self.max_live_forks = max(self.max_live_forks, live_forks)
        after = self.fail.get("after_create")
        if after is not None:
            raise after
        return SimpleNamespace(machine=machine)

    def _stop(self, machine: Any, **kwargs: Any) -> Any:
        machine_id = machine if isinstance(machine, str) else machine.id
        self._record("machine.stop", machine_id, **kwargs)
        with self.lock:
            if machine_id not in self.machines:
                raise missing(f"no such machine {machine_id}")
            self.machines[machine_id].phase = "stopped"
        return SimpleNamespace(machine=self.machines.get(machine_id))

    def _remove(self, machine: Any, **kwargs: Any) -> Any:
        machine_id = machine if isinstance(machine, str) else machine.id
        self._record("machine.remove", machine_id, **kwargs)
        with self.lock:
            found = self.machines.get(machine_id)
            if found is None:
                raise missing(f"no such machine {machine_id}")
            if found.phase not in ("stopped", "hibernated"):
                raise conflict(f"machine {machine_id} is {found.phase}")
            del self.machines[machine_id]
            self.removed_machines.append((machine_id, kwargs.get("disks")))
            if kwargs.get("disks") == "all" and found.disk is not None:
                self.disks.pop(found.disk, None)
        return SimpleNamespace(removed=machine_id)

    def _machine_list(self, **kwargs: Any) -> list[FakeMachine]:
        self._record("machine.list", **kwargs)
        wanted = kwargs.get("labels") or {}
        name = kwargs.get("name")
        with self.lock:
            return [
                one
                for one in self.machines.values()
                if all(one.labels.get(k) == v for k, v in wanted.items()) and (name is None or one.name == name)
            ]

    def _capture(self, machine: Any, **kwargs: Any) -> FakePoint:
        machine_id = machine if isinstance(machine, str) else machine.id
        self._record("machine.capture", machine_id, **kwargs)
        with self.lock:
            source = self.machines[machine_id]
            point = FakePoint(
                id=self._next("pt"),
                of=machine_id,
                name=kwargs.get("name"),
                labels=dict(kwargs.get("labels") or {}),
                files=dict(source.files),
                dirs=set(source.dirs),
                shape=source.shape,
                failed=self.fail.get("point_failed"),
            )
            self.points[point.id] = point
        return point

    # -- points

    def _pin(self, point: Any) -> FakePoint:
        point_id = point if isinstance(point, str) else point.id
        self._record("point.pin", point_id)
        with self.lock:
            self.points[point_id].pinned = True
            return self.points[point_id]

    def _point_ready(self, point: Any) -> FakePoint:
        point_id = point if isinstance(point, str) else point.id
        self._record("point.ready", point_id)
        with self.lock:
            if point_id not in self.points:
                raise missing(f"no such point {point_id}")
            return self.points[point_id]

    def _point_remove(self, point: Any) -> str:
        point_id = point if isinstance(point, str) else point.id
        self._record("point.remove", point_id)
        with self.lock:
            if point_id not in self.points:
                raise missing(f"no such point {point_id}")
            del self.points[point_id]
            self.removed_points.append(point_id)
        return point_id

    def _point_list(self, **kwargs: Any) -> list[FakePoint]:
        self._record("point.list", **kwargs)
        wanted = kwargs.get("labels") or {}
        with self.lock:
            return [p for p in self.points.values() if all(p.labels.get(k) == v for k, v in wanted.items())]

    # -- guest file system and commands

    def _mkdir(self, machine: str, path: str) -> Any:
        self._record("fs.mkdir", machine, path)
        with self.lock:
            dirs = self.machines[machine].dirs
            if path in dirs:
                raise conflict(f"{path} exists")
            dirs.add(path)
        return SimpleNamespace(name=path.encode())

    def _write(self, machine: str, path: str, data: bytes) -> Any:
        self._record("fs.write", machine, path, data)
        assert isinstance(data, bytes), "fs.write takes bytes"
        with self.lock:
            self.machines[machine].files[path] = data
        return SimpleNamespace(name=path.encode())

    def _exec(self, machine: str, command: Any, **kwargs: Any) -> FakeCommand:
        self._record("inside.exec", machine, list(command), **kwargs)
        assert isinstance(kwargs.get("timeout"), datetime.timedelta)
        with self.lock:
            target = self.machines[machine]
        outcome = self.handler(target, list(command))
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, int):
            outcome = (outcome, "", "")
        if isinstance(outcome, list):
            return FakeCommand(outcome)
        code, out, err = outcome
        events: list[Any] = []
        if out:
            # Split the output to prove that chunks are joined back together.
            raw = out.encode()
            half = len(raw) // 2
            events += [virtax.Output(bytes=raw[:half]), virtax.Output(bytes=raw[half:])]
        if err:
            events.append(virtax.Errors(bytes=err.encode()))
        events.append(virtax.Exited(code=code))
        return FakeCommand(events)


_BATCH_LOOP_RE = re.compile(r'while \[ "\$(?:i|_vx_iter)" -lt (\d+) \]')


def unwrap_batched_cmd(argv: list[str]) -> tuple[list[str], int] | None:
    """If ``argv`` is produced by ``build_batched_bench_cmd``, return ``(inner_argv, count)``."""
    if len(argv) >= 5 and argv[0] == "sh" and argv[1] == "-c" and argv[3] == "_":
        match = _BATCH_LOOP_RE.search(argv[2])
        if match:
            return argv[4:], int(match.group(1))
    return None


def bench_out(ms: float) -> tuple[int, str, str]:
    return 0, f"warming\nBENCH_MS={ms}\n", ""


def scripted(times: dict[str, list[float]], failing_tests: Set[str] = frozenset()) -> ExecHandler:
    """A handler that serves test and bench commands from the candidate's label."""
    cursor: dict[str, int] = {}
    lock = threading.Lock()

    def run_single(machine: FakeMachine, argv: list[str]) -> Any:
        candidate = machine.labels.get(LABEL_CANDIDATE, "")
        if argv[0] == "run-tests":
            return (1, "", "AssertionError: wrong answer") if candidate in failing_tests else (0, "OK", "")
        if argv[0] == "run-bench":
            if not candidate:
                return 0
            with lock:
                index = cursor.get(candidate, 0)
                cursor[candidate] = index + 1
            series = times[candidate]
            return bench_out(series[index % len(series)])
        return 0

    def _run_parts(machine: FakeMachine, argv: list[str]) -> tuple[int, str, str]:
        res = run_single(machine, argv)
        if isinstance(res, int):
            return res, "", ""
        return res

    def handler(machine: FakeMachine, argv: list[str]) -> Any:
        if len(argv) == 7 and argv[0] == "sh" and argv[1] == DRIVER_SCRIPT_PATH:
            patch_file, total_str, setup_sh, test_sh, bench_sh = argv[2:]
            out_parts: list[str] = []
            err_parts: list[str] = []
            if patch_file:
                code, out, err = _run_parts(machine, ["patch", "-p1", "--batch", "-i", patch_file])
                if out:
                    out_parts.append(out)
                if err:
                    err_parts.append(err)
                if code != 0:
                    out_parts.append(f"\n{APPLY_MARKER_FAIL} {code}\n{STAGE_MS_MARKER} apply=1 test=0 bench=0\n")
                    return code, "".join(out_parts), "".join(err_parts)
            if setup_sh:
                code, out, err = _run_parts(machine, shlex.split(setup_sh))
                if out:
                    out_parts.append(out)
                if err:
                    err_parts.append(err)
                if code != 0:
                    out_parts.append(f"\n{APPLY_MARKER_FAIL} setup:{code}\n{STAGE_MS_MARKER} apply=1 test=0 bench=0\n")
                    return code, "".join(out_parts), "".join(err_parts)
            out_parts.append(f"\n{APPLY_MARKER_OK}\n")
            if test_sh:
                code, out, err = _run_parts(machine, shlex.split(test_sh))
                if out:
                    out_parts.append(out)
                if err:
                    err_parts.append(err)
                if code != 0:
                    out_parts.append(f"\n{TEST_MARKER_FAIL} {code}\n{STAGE_MS_MARKER} apply=1 test=2 bench=0\n")
                    return code, "".join(out_parts), "".join(err_parts)
                out_parts.append(f"\n{TEST_MARKER_OK} 0\n")
            if bench_sh:
                bench_argv = shlex.split(bench_sh)
                for iteration in range(1, int(total_str) + 1):
                    code, out, err = _run_parts(machine, bench_argv)
                    if out:
                        out_parts.append(out)
                    if err:
                        err_parts.append(err)
                    if code != 0:
                        out_parts.append(
                            f"\n{BENCH_MARKER_FAIL} {iteration} {code}\n{STAGE_MS_MARKER} apply=1 test=2 bench=3\n"
                        )
                        return code, "".join(out_parts), "".join(err_parts)
                    out_parts.append(f"\n{engine.BATCH_ITER_SENTINEL}\n")
            out_parts.append(f"\n{STAGE_MS_MARKER} apply=1 test=2 bench=3\n")
            return 0, "".join(out_parts), "".join(err_parts)
        batched = unwrap_batched_cmd(argv)
        if batched is not None:
            inner, count = batched
            out_parts = []
            err_parts = []
            for _ in range(count):
                code, out, err = _run_parts(machine, inner)
                if out:
                    out_parts.append(out)
                if err:
                    err_parts.append(err)
                if code != 0:
                    return code, "".join(out_parts), "".join(err_parts)
                out_parts.append(f"\n{engine.BATCH_ITER_SENTINEL}\n")
            return 0, "".join(out_parts), "".join(err_parts)
        return run_single(machine, argv)

    return handler


def spec(name: str, **overrides: Any) -> PatchSpec:
    values: dict[str, Any] = {"test_cmd": ["run-tests"], "bench_cmd": ["run-bench"]}
    values.update(overrides)
    return PatchSpec(name=name, **values)


def make_arena(client: FakeClient, events: list[dict] | None = None, **config: Any) -> PatchArena:
    cfg = ArenaConfig(**{"warmup_runs": 1, "bench_runs": 3, **config})
    return PatchArena(client, cfg, on_event=events.append if events is not None else None)  # type: ignore[arg-type]


def golden(client: FakeClient, arena: PatchArena, files: dict[str, Any] | None = None) -> str:
    _, point_id, _, _ = arena.prepare_golden(files if files is not None else {"app.py": "print('hi')\n"})
    return point_id


def assert_no_leaks(client: FakeClient, arena: PatchArena | None = None, *, ignore_base_disks: bool = False) -> None:
    assert client.machines == {}, f"leaked machines: {sorted(client.machines)}"
    assert client.points == {}, f"leaked points: {sorted(client.points)}"
    if ignore_base_disks:
        stray = [d.id for d in client.disks.values() if d.labels.get(LABEL_ROLE) != ROLE_BASE_DISK]
        assert stray == [], f"leaked non-base disks: {sorted(stray)}"
    else:
        assert client.disks == {}, f"leaked disks: {sorted(client.disks)}"
    if arena is not None:
        assert arena.live_machines == frozenset()
        assert arena.live_points == frozenset()


# ------------------------------------------------------------------- parse_bench_ms


class TestParseBenchMs:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("BENCH_MS=12.5\n", 12.5),
            ("noise\nBENCH_MS=7\nmore\n", 7.0),
            ("  BENCH_MS = 3.25  \n", 3.25),
            ("BENCH_MS=1.5e2", 150.0),
            ("BENCH_MS=.5\r\n", 0.5),
            ("BENCH_MS=1\nBENCH_MS=2\n", 2.0),
            ("BENCH_MS=0", 0.0),
        ],
    )
    def test_reads_value(self, text: str, expected: float) -> None:
        assert parse_bench_ms(text) == expected

    @pytest.mark.parametrize(
        "text",
        ["", "no marker here", "BENCH_MS=", "BENCH_MS=fast", "BENCH_MS=-4", "XBENCH_MS=5", "BENCH_MS=5ms", "BENCH_MS=1e999"],
    )
    def test_ignores_unusable_output(self, text: str) -> None:
        assert parse_bench_ms(text) is None


# ------------------------------------------------------------------ construction


class TestConstruction:
    def test_defaults(self) -> None:
        arena = PatchArena(FakeClient())  # type: ignore[arg-type]
        assert arena.config == ArenaConfig()
        assert len(arena.arena_id) == 12

    def test_each_arena_has_its_own_id(self) -> None:
        client = FakeClient()
        assert PatchArena(client).arena_id != PatchArena(client).arena_id  # type: ignore[arg-type]

    @pytest.mark.parametrize("workdir", ["relative/dir", "/", "//", "", "/.."])
    def test_rejects_unsafe_workdir(self, workdir: str) -> None:
        with pytest.raises(ValueError):
            PatchArena(FakeClient(), ArenaConfig(workdir=workdir))  # type: ignore[arg-type]

    def test_package_exports(self) -> None:
        for name in (
            "PatchArena", "load_demo_suite", "compute_timing_stats", "evaluate_verdict", "run_variance_benchmark",
            "format_variance_markdown", "ArenaConfig", "PatchSpec", "ArenaReport", "CandidateResult", "TimingStats",
            "VarianceComparison",
        ):
            assert hasattr(virtax_arena, name), name
            assert name in virtax_arena.__all__


# ------------------------------------------------------------------ prepare_golden


class TestPrepareGolden:
    def test_happy_path(self) -> None:
        client = FakeClient()
        events: list[dict] = []
        arena = make_arena(client, events, cpus=2, memory_mib=256)
        seed: dict[str, str | bytes] = {"app.py": "print('hi')\n", "pkg/data.bin": b"\x00\x01", "pkg/deep/x.txt": "x"}

        golden_id, point_id, boot_ms, capture_ms = arena.prepare_golden(seed, setup_cmd=["pip", "install", "x"])

        (create_args, create_kwargs), = client.calls_named("machine.create")
        assert isinstance(create_args[0], virtax.FromOci)
        assert create_kwargs["command"] == ["sleep"]
        assert create_kwargs["args"] == ["3600"]
        assert create_kwargs["cpus"] == 2
        assert create_kwargs["memory"] == 256 * virtax.MiB
        assert create_kwargs["wait"] is True
        assert create_kwargs["labels"][LABEL_NAMESPACE] == "virtax-perf-arena"
        assert create_kwargs["labels"][LABEL_ROLE] == "golden"
        assert create_kwargs["labels"][LABEL_ID] == arena.arena_id

        (oci_args, oci_kwargs), = client.calls_named("image.oci")
        assert oci_args == ("docker.io/library/python:3.12-alpine",)
        assert oci_kwargs["labels"][LABEL_NAMESPACE] == "virtax-perf-arena"

        mkdirs = [args[1] for args, _ in client.calls_named("fs.mkdir")]
        assert mkdirs[0] == "/workspace"
        assert sorted(mkdirs[1:]) == ["/tmp", "/workspace/pkg", "/workspace/pkg/deep"]
        assert len(mkdirs) == len(set(mkdirs)), "each directory is made once"

        point = client.points[point_id]
        assert point.of == golden_id
        assert point.files == {
            "/workspace/app.py": b"print('hi')\n",
            "/workspace/pkg/data.bin": b"\x00\x01",
            "/workspace/pkg/deep/x.txt": b"x",
            DRIVER_SCRIPT_PATH: engine._ARENA_DRIVER_SCRIPT.encode("utf-8"),
        }
        assert point.pinned is True
        assert point.labels[LABEL_NAMESPACE] == "virtax-perf-arena"
        assert point.labels[LABEL_ROLE] == "point"

        (capture_args, capture_kwargs), = client.calls_named("machine.capture")
        assert capture_args == (golden_id,) and capture_kwargs["wait"] is True

        assert client.execs() == [["pip", "install", "x"], ["python3", "-m", "compileall", "-q", "."]]
        (_, exec_kwargs), = client.calls_named("inside.exec")[:1]
        assert exec_kwargs["cwd"] == "/workspace"
        assert exec_kwargs["timeout"] == datetime.timedelta(seconds=120)

        # The golden machine and its copy disk are gone; the pristine base disk and cached point stay.
        assert client.machines == {}
        assert client.removed_machines == [(golden_id, "all")]
        assert client.calls_named("machine.stop") == [((golden_id,), {"force": True, "wait": True})]
        assert len(client.disks) == 1
        (base_disk,) = client.disks.values()
        assert base_disk.labels[LABEL_ROLE] == ROLE_BASE_DISK
        assert arena.live_points == {point_id}
        assert boot_ms >= 0 and capture_ms >= 0

        names = [event["event"] for event in events]
        assert names == [
            "oci_disk_created", "golden_disk_copied", "golden_booting", "golden_booted", "seed_written",
            "golden_setup_done", "golden_warmed", "point_captured", "point_pinned", "golden_removed",
        ]
        assert all(event["arena_id"] == arena.arena_id and "ts" in event for event in events)

    def test_setup_is_captured_after_it_ran(self) -> None:
        order: list[str] = []
        original = (client := FakeClient()).machine.capture

        def run(machine: FakeMachine, argv: list[str]) -> int:
            order.append(argv[0])
            return 0

        def capture(*args: Any, **kwargs: Any) -> Any:
            order.append("capture")
            return original(*args, **kwargs)

        client.handler = run
        client.machine.capture = capture
        make_arena(client).prepare_golden({"a": "1"}, setup_cmd=["make"])
        assert order == ["make", "python3", "capture"]

    def test_pin_can_be_disabled(self) -> None:
        client = FakeClient()
        golden(client, make_arena(client, pin_point=False))
        assert client.calls_named("point.pin") == []

    def test_keep_golden_leaves_the_machine_running(self) -> None:
        client = FakeClient()
        arena = make_arena(client, keep_golden=True)
        golden_id, point_id, _, _ = arena.prepare_golden({"a": "1"})
        assert list(client.machines) == [golden_id]
        assert client.machines[golden_id].phase == "running"
        assert client.calls_named("machine.stop") == []
        assert arena.live_machines == {golden_id}

    def test_custom_image_workdir_and_namespace(self) -> None:
        client = FakeClient()
        arena = make_arena(client, image="registry.example/app:9", workdir="/srv/work/", label_namespace="team-a")
        point_id = golden(client, arena, {"m.py": "x"})
        assert client.calls_named("image.oci")[0][0] == ("registry.example/app:9",)
        assert client.points[point_id].files == {
            "/srv/work/m.py": b"x",
            DRIVER_SCRIPT_PATH: engine._ARENA_DRIVER_SCRIPT.encode("utf-8"),
        }
        assert client.points[point_id].labels[LABEL_NAMESPACE] == "team-a"

    def test_no_setup_cmd_runs_only_compileall_warmup(self) -> None:
        client = FakeClient()
        golden(client, make_arena(client))
        assert client.execs() == [["python3", "-m", "compileall", "-q", "."]]

    def test_reuses_a_ready_cached_base_disk_on_copy(self) -> None:
        client = FakeClient()
        arena = make_arena(client, use_point_cache=False)
        labels = {LABEL_NAMESPACE: "virtax-perf-arena", LABEL_ROLE: ROLE_BASE_DISK, engine.LABEL_IMAGE: engine._image_key(arena.config.image)}
        client.disks["disk-cached"] = FakeDisk(id="disk-cached", labels=labels)
        events: list[dict] = []
        arena.on_event = events.append

        golden(client, arena)

        assert client.calls_named("image.oci") == []
        assert client.calls_named("disk.copy") == [
            (
                ("disk-cached",),
                {
                    "wait": True,
                    "labels": {
                        LABEL_NAMESPACE: "virtax-perf-arena",
                        engine.LABEL_MANAGED: engine.LABEL_MANAGED_VAL,
                        engine.LABEL_ROLE: engine.ROLE_DISK,
                    },
                },
            )
        ]
        start = client.calls_named("machine.create")[0][0][0]
        assert isinstance(start, virtax.FromOci) and start.disk != "disk-cached"
        (_, list_kwargs), = client.calls_named("disk.list")
        assert list_kwargs["labels"] == labels
        assert list_kwargs["unused"] is True
        # Golden boots from a pristine copy, so no rm -rf step is executed.
        assert client.execs() == [["python3", "-m", "compileall", "-q", "."]]
        assert events[0]["event"] == "oci_disk_reused" and events[0]["disk_id"] == "disk-cached"
        assert events[1]["event"] == "golden_disk_copied" and events[1]["base_disk_id"] == "disk-cached"
        # Destroying golden removed only the copy, leaving the pristine base disk behind.
        assert "disk-cached" in client.disks
        assert list(client.disks) == ["disk-cached"]

    def test_cached_disk_of_another_image_or_namespace_is_not_reused(self) -> None:
        client = FakeClient()
        arena = make_arena(client, use_point_cache=False)
        key = engine._image_key(arena.config.image)
        client.disks["other-image"] = FakeDisk(
            id="other-image",
            labels={LABEL_NAMESPACE: "virtax-perf-arena", LABEL_ROLE: ROLE_BASE_DISK, engine.LABEL_IMAGE: "feedfacefeedface"},
        )
        client.disks["other-ns"] = FakeDisk(
            id="other-ns", labels={LABEL_NAMESPACE: "someone-else", LABEL_ROLE: ROLE_BASE_DISK, engine.LABEL_IMAGE: key}
        )
        golden(client, arena)
        assert len(client.calls_named("image.oci")) == 1
        assert {"other-image", "other-ns"}.issubset(client.disks)
        assert len(client.disks) == 3

    @pytest.mark.parametrize("flaw", [{"ready": False}, {"failed": "pull failed"}, {"frozen": True}, {"doubtful": "overlap"}])
    def test_unusable_cached_disk_is_skipped(self, flaw: dict[str, Any]) -> None:
        client = FakeClient()
        arena = make_arena(client, use_point_cache=False)
        labels = {LABEL_NAMESPACE: "virtax-perf-arena", LABEL_ROLE: ROLE_BASE_DISK, engine.LABEL_IMAGE: engine._image_key(arena.config.image)}
        client.disks["bad"] = FakeDisk(id="bad", labels=labels, **flaw)
        golden(client, arena)
        assert len(client.calls_named("image.oci")) == 1
        assert client.execs() == [["python3", "-m", "compileall", "-q", "."]]

    def test_disk_lookup_failure_falls_back_to_a_new_disk(self) -> None:
        client = FakeClient()
        client.fail["disk.list"] = RuntimeError("list broke")
        events: list[dict] = []
        golden(client, make_arena(client, events, use_point_cache=False))
        assert len(client.calls_named("image.oci")) == 1
        assert events[0]["event"] == "disk_lookup_failed"

    def test_existing_workdir_is_tolerated(self) -> None:
        client = FakeClient()
        client.fail["fs.mkdir"] = lambda machine, path: conflict() if path == "/workspace" else None
        point_id = golden(client, make_arena(client))
        assert "/workspace/app.py" in client.points[point_id].files

    def test_failing_setup_cmd_raises_and_cleans_up(self) -> None:
        client = FakeClient(lambda machine, argv: (3, "", "pip: no network"))
        arena = make_arena(client)
        with pytest.raises(ArenaError, match="exited with code 3.*pip: no network"):
            arena.prepare_golden({"a": "1"}, setup_cmd=["pip", "install", "x"])
        assert client.calls_named("machine.capture") == []
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_image_failure_raises_with_nothing_made(self) -> None:
        client = FakeClient()
        client.fail["image.oci"] = RuntimeError("registry down")
        arena = make_arena(client)
        with pytest.raises(RuntimeError, match="registry down"):
            arena.prepare_golden({"a": "1"})
        assert client.calls_named("machine.create") == []
        assert_no_leaks(client, arena)

    def test_seed_write_failure_cleans_up(self) -> None:
        client = FakeClient()
        client.fail["fs.write"] = RuntimeError("disk full")
        arena = make_arena(client)
        with pytest.raises(RuntimeError, match="disk full"):
            arena.prepare_golden({"a": "1"})
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_seed_path_escaping_workdir_is_refused_and_cleaned_up(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        with pytest.raises(ValueError, match="escapes the workdir"):
            arena.prepare_golden({"../etc/passwd": "x"})
        assert client.calls_named("fs.write") == []
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_capture_failure_cleans_up(self) -> None:
        client = FakeClient()
        client.fail["machine.capture"] = RuntimeError("capture refused")
        arena = make_arena(client)
        with pytest.raises(RuntimeError, match="capture refused"):
            arena.prepare_golden({"a": "1"})
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_capture_failure_after_point_creation_sweeps_leaked_point(self) -> None:
        client = FakeClient()
        arena = make_arena(client)

        def partial_capture(machine_id: str, **kwargs: Any) -> BaseException:
            point = FakePoint(
                id="pt-leaked",
                of=machine_id,
                name=kwargs.get("name"),
                labels=dict(kwargs.get("labels") or {}),
                files={},
                dirs=set(),
            )
            client.points[point.id] = point
            return ConnectionError("ready timed out")

        client.fail["machine.capture"] = partial_capture
        with pytest.raises(ConnectionError, match="ready timed out"):
            arena.prepare_golden({"a": "1"})
        assert client.calls_named("point.list")[-1] == ((), {"labels": {LABEL_ID: arena.arena_id}})
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_create_failure_before_insert_removes_unlabeled_from_point_disk(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        point_id = golden(client, arena)
        client.disks["disk-copy"] = FakeDisk(id="disk-copy", labels={})
        client.fail["machine.create"] = RuntimeError("no capacity")

        with pytest.raises(RuntimeError, match="no capacity"):
            arena._create(client, virtax.FromPoint(point=point_id, disk="disk-copy"), arena._name("c-fail"))  # type: ignore[arg-type]

        assert client.removed_disks == ["disk-copy"]
        assert "disk-copy" not in client.disks
        assert client.machines == {}

    def test_prepare_golden_create_failure_removes_golden_copy_not_base_disk(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        client.fail["machine.create"] = RuntimeError("no capacity")
        with pytest.raises(RuntimeError, match="no capacity"):
            arena.prepare_golden({"a": "1"})
        assert len(client.disks) == 1
        (remaining,) = client.disks.values()
        assert remaining.labels[LABEL_ROLE] == ROLE_BASE_DISK
        assert len(client.removed_disks) == 1
        assert client.machines == {}

    def test_create_failure_ignores_missing_and_reports_other_disk_remove_errors(self) -> None:
        client = FakeClient()
        events: list[dict] = []
        arena = make_arena(client, events)
        point_id = golden(client, arena)
        client.fail["machine.create"] = RuntimeError("rejected")

        # disk.remove returning Missing is silently ignored.
        with pytest.raises(RuntimeError, match="rejected"):
            arena._create(client, virtax.FromPoint(point=point_id, disk="disk-gone"), arena._name("c-gone"))  # type: ignore[arg-type]
        assert not [e for e in events if e["event"] == "cleanup_failed"]

        # Non-Missing disk.remove error emits cleanup_failed(kind="disk") without masking create error.
        client.disks["disk-stuck"] = FakeDisk(id="disk-stuck", labels={})
        client.fail["disk.remove"] = RuntimeError("disk busy")
        with pytest.raises(RuntimeError, match="rejected"):
            arena._create(client, virtax.FromPoint(point=point_id, disk="disk-stuck"), arena._name("c-stuck"))  # type: ignore[arg-type]
        failures = [e for e in events if e["event"] == "cleanup_failed"]
        assert failures and failures[-1]["kind"] == "disk" and failures[-1]["id"] == "disk-stuck"

    def test_create_failure_does_not_remove_oci_boot_disk(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        client.disks["disk-oci"] = FakeDisk(id="disk-oci", labels={})
        client.fail["machine.create"] = RuntimeError("no capacity")

        with pytest.raises(RuntimeError, match="no capacity"):
            arena._create(client, virtax.FromOci(disk="disk-oci"), arena._name("golden"))  # type: ignore[arg-type]

        assert client.removed_disks == []
        assert "disk-oci" in client.disks

    def test_create_called_off_tracks_destroys_and_raises(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        machine = FakeMachine(id="m-called-off", name="arena-co", labels={LABEL_ID: arena.arena_id}, disk="disk-co")
        client.machines[machine.id] = machine
        client.disks["disk-co"] = FakeDisk(id="disk-co")
        client.machine.create = lambda *a, **k: virtax.CalledOff(machine=machine, doing="starting", why="oom")  # type: ignore[arg-type]

        with pytest.raises(ArenaError, match="starting.*oom"):
            arena._create(client, virtax.FromPoint(point="pt-1", disk="disk-co"), "arena-co")  # type: ignore[arg-type]

        assert client.machines == {}
        assert client.disks == {}
        assert arena.live_machines == frozenset()

    def test_create_overtaken_tracks_destroys_and_raises(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        machine = FakeMachine(id="m-overtaken", name="arena-ov", labels={LABEL_ID: arena.arena_id}, disk="disk-ov")
        client.machines[machine.id] = machine
        client.disks["disk-ov"] = FakeDisk(id="disk-ov")
        client.machine.create = lambda *a, **k: virtax.Overtaken(machine=machine)  # type: ignore[arg-type]

        with pytest.raises(ArenaError, match="overtaken"):
            arena._create(client, virtax.FromPoint(point="pt-1", disk="disk-ov"), "arena-ov")  # type: ignore[arg-type]

        assert client.machines == {}
        assert client.disks == {}
        assert arena.live_machines == frozenset()

    def test_disks_not_said_stops_retry_and_emits_disk_cleanup_failed(self) -> None:
        client = FakeClient(scripted({"x": [1.0]}))
        events: list[dict] = []
        arena = make_arena(client, events)
        point_id = golden(client, arena)
        client.fail["machine.remove"] = lambda machine_id, **kw: virtax.VirtaxError(
            virtax.DisksNotSaid(machine_id), "disks not said"
        )

        result = arena.evaluate_candidate(point_id, spec("x"))

        candidate_removes = [args for args, _ in client.calls_named("machine.remove") if args[0] == result.machine_id]
        assert len(candidate_removes) == 1
        assert result.machine_id in arena.live_machines
        failures = [e for e in events if e["event"] == "cleanup_failed"]
        assert len(failures) == 1
        assert failures[0]["kind"] == "disk"
        assert failures[0]["id"] == result.machine_id

    def test_point_that_could_not_be_kept_is_removed(self) -> None:
        client = FakeClient()
        client.fail["point_failed"] = "pool full"
        arena = make_arena(client)
        with pytest.raises(ArenaError, match="pool full"):
            arena.prepare_golden({"a": "1"})
        assert len(client.removed_points) == 1
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_pin_failure_is_not_fatal(self) -> None:
        client = FakeClient()
        client.fail["point.pin"] = RuntimeError("no room to pin")
        events: list[dict] = []
        arena = make_arena(client, events)
        point_id = golden(client, arena)
        assert point_id in client.points
        assert any(event["event"] == "point_pin_failed" for event in events)

    def test_create_failing_after_the_cluster_took_the_machine_is_swept(self) -> None:
        client = FakeClient()
        client.fail["after_create"] = RuntimeError("never arrived")
        arena = make_arena(client)
        with pytest.raises(RuntimeError, match="never arrived"):
            arena.prepare_golden({"a": "1"})
        assert client.machines == {}
        (_, list_kwargs), = client.calls_named("machine.list")
        assert list_kwargs["labels"] == {LABEL_ID: arena.arena_id}
        assert list_kwargs["name"].endswith("-golden")

    def test_golden_that_cannot_be_removed_is_reported(self) -> None:
        client = FakeClient()
        client.fail["machine.remove"] = RuntimeError("remove refused")
        arena = make_arena(client)
        with pytest.raises(ArenaError, match="could not be removed"):
            arena.prepare_golden({"a": "1"})
        assert client.points == {}, "the point is not left behind either"


# -------------------------------------------------------------- evaluate_candidate


class TestEvaluateCandidate:
    def test_passing_candidate(self) -> None:
        client = FakeClient(scripted({"fast": [999.0, 10.0, 12.0, 11.0]}))
        events: list[dict] = []
        arena = make_arena(client, events)
        point_id = golden(client, arena)
        events.clear()

        result = arena.evaluate_candidate(point_id, spec("fast", files={"app.py": "print('fast')\n"}))

        assert result.name == "fast"
        assert result.status == "pass"
        assert result.verdict == "pending"
        assert result.error == ""
        assert result.test_exit_code == 0
        assert result.speedup_vs_baseline is None
        assert result.bench_stats is not None
        # The warmup sample (999) is discarded; BENCH_MS is used, not wall time.
        assert result.bench_stats.samples_ms == [10.0, 12.0, 11.0]
        assert result.bench_stats.median_ms == 11.0
        assert result.fork_ms >= 0 and result.apply_ms >= 0 and result.test_ms >= 0
        assert "BENCH_MS=11.0" in result.stdout_tail

        fork_args, fork_kwargs = client.calls_named("machine.create")[-1]
        assert fork_args == (PointStart(point=point_id),)
        assert set(fork_kwargs) == {"name", "labels", "wait"}
        assert fork_kwargs["labels"][LABEL_ROLE] == "fork"
        assert fork_kwargs["labels"][LABEL_CANDIDATE] == "fast"
        assert fork_kwargs["labels"][LABEL_NAMESPACE] == "virtax-perf-arena"
        assert client.calls_named("image.point") == [((point_id,), {})]

        assert client.execs(result.machine_id) == [
            ["sh", DRIVER_SCRIPT_PATH, "", "4", "", "run-tests", "run-bench"]
        ]
        assert client.removed_machines[-1] == (result.machine_id, "all")
        assert client.machines == {}
        assert arena.live_machines == frozenset()

        names = [event["event"] for event in events]
        assert names[:4] == ["candidate_started", "candidate_forked", "candidate_applied", "candidate_tested"]
        assert names.count("bench_sample") == 4
        assert names[-1] == "candidate_finished"
        samples = [event for event in events if event["event"] == "bench_sample"]
        assert [event["warmup"] for event in samples] == [True, False, False, False]
        assert all(event["source"] == "BENCH_MS" for event in samples)
        assert events[-1]["status"] == "pass" and events[-1]["median_ms"] == 11.0

    def test_fork_sees_the_golden_tree_and_its_own_files_only(self) -> None:
        seen: dict[str, dict[str, bytes]] = {}

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] == "run-tests":
                seen[machine.labels[LABEL_CANDIDATE]] = dict(machine.files)
            return bench_out(5.0)

        client = FakeClient(handler)
        arena = make_arena(client, single_exec=False)
        point_id = golden(client, arena, {"app.py": "original\n", "lib.py": "lib\n"})

        arena.evaluate_candidate(point_id, spec("one", files={"app.py": "patched by one\n", "new/extra.py": "e\n"}))
        arena.evaluate_candidate(point_id, spec("two"))

        def ws(files: dict[str, bytes]) -> dict[str, bytes]:
            return {k: v for k, v in files.items() if k.startswith("/workspace/")}

        assert ws(seen["one"]) == {
            "/workspace/app.py": b"patched by one\n",
            "/workspace/lib.py": b"lib\n",
            "/workspace/new/extra.py": b"e\n",
        }
        # The second fork is untouched by the first, and so is the point.
        assert ws(seen["two"]) == {"/workspace/app.py": b"original\n", "/workspace/lib.py": b"lib\n"}
        assert ws(client.points[point_id].files) == ws(seen["two"])

    def test_wall_time_is_used_when_no_bench_ms_is_printed(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] == "run-bench":
                time.sleep(0.02)
                return (0, "done, no marker\n", "")
            return 0

        client = FakeClient(handler)
        events: list[dict] = []
        arena = make_arena(client, events, warmup_runs=0, bench_runs=2, batch_bench=False, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("walled"))
        assert result.status == "pass"
        assert result.bench_stats is not None and len(result.bench_stats.samples_ms) == 2
        assert all(15.0 <= sample < 2000.0 for sample in result.bench_stats.samples_ms)
        assert {e["source"] for e in events if e["event"] == "bench_sample"} == {"wall"}

    def test_failing_tests_abort_before_any_benchmark(self) -> None:
        client = FakeClient(scripted({"bad": [1.0]}, failing_tests={"bad"}))
        arena = make_arena(client)
        result = arena.evaluate_candidate(golden(client, arena), spec("bad"))

        assert result.status == "test_failed"
        assert result.verdict == "failed"
        assert result.test_exit_code == 1
        assert result.bench_stats is None
        assert result.speedup_vs_baseline is None
        assert "AssertionError: wrong answer" in result.stderr_tail
        assert "exited with code 1" in result.error
        assert len(client.execs(result.machine_id)) == 1, "single exec stopped before benchmark"
        assert client.machines == {}

    def test_tests_killed_by_timeout_count_as_failed(self) -> None:
        client = FakeClient(
            lambda machine, argv: [virtax.Output(bytes=b"partial"), virtax.Signalled(signal="SIGKILL")]
        )
        arena = make_arena(client)
        result = arena.evaluate_candidate(golden(client, arena), spec("hung"))
        assert result.status == "test_failed"
        assert result.test_exit_code is None
        assert "SIGKILL" in result.error
        assert result.stdout_tail == "partial"
        assert client.machines == {}

    def test_command_that_never_reports_an_exit_is_a_failure(self) -> None:
        client = FakeClient(lambda machine, argv: [virtax.Output(bytes=b"...")])
        arena = make_arena(client)
        result = arena.evaluate_candidate(golden(client, arena), spec("cut"))
        assert result.status == "test_failed"
        assert "without an exit code" in result.error

    def test_no_test_cmd_goes_straight_to_the_benchmark(self) -> None:
        client = FakeClient(scripted({"untested": [4.0]}))
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("untested", test_cmd=None))
        assert result.status == "pass"
        assert result.test_exit_code is None and result.test_ms == 0.0
        assert client.execs(result.machine_id) == [build_batched_bench_cmd(["run-bench"], 4)]

    def test_exec_timeout_comes_from_config(self) -> None:
        client = FakeClient(scripted({"t": [1.0]}))
        arena = make_arena(client, exec_timeout_sec=7.5, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("t"))
        cand_execs = [kwargs["timeout"] for args, kwargs in client.calls_named("inside.exec") if args[0] == result.machine_id]
        # test exec uses 1x timeout; batched bench exec scales by warmups + bench_runs (4x).
        assert cand_execs == [datetime.timedelta(seconds=7.5), datetime.timedelta(seconds=30.0)]

    def test_setup_cmd_runs_after_files_and_before_tests(self) -> None:
        client = FakeClient(scripted({"s": [1.0]}))
        arena = make_arena(client, warmup_runs=0, bench_runs=1, single_exec=False)
        result = arena.evaluate_candidate(
            golden(client, arena), spec("s", files={"a.py": "1"}, setup_cmd=["make", "build"])
        )
        assert client.execs(result.machine_id) == [
            ["make", "build"], ["run-tests"], build_batched_bench_cmd(["run-bench"], 1)
        ]
        ordered = [name for name, args, _ in client.calls if args and args[0] == result.machine_id]
        assert ordered.index("fs.write") < ordered.index("inside.exec")

    def test_failing_setup_cmd_is_an_apply_failure(self) -> None:
        client = FakeClient(lambda machine, argv: (2, "", "make: *** error") if argv[0] == "make" else 0)
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("s", setup_cmd=["make"]))
        assert result.status == "apply_failed"
        assert result.verdict == "failed"
        assert "setup_cmd exited with code 2" in result.error
        assert "make: *** error" in result.stderr_tail
        assert client.execs(result.machine_id) == [["make"]]
        assert client.machines == {}

    def test_file_path_escaping_workdir_is_an_apply_failure(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        result = arena.evaluate_candidate(golden(client, arena), spec("evil", files={"../../etc/x": "1"}))
        assert result.status == "apply_failed"
        assert "escapes the workdir" in result.error
        assert client.execs(result.machine_id) == []
        assert client.machines == {}

    def test_absolute_file_paths_are_written_as_given(self) -> None:
        captured: dict[str, bytes] = {}

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            captured.update(machine.files)
            return bench_out(1.0)

        client = FakeClient(handler)
        arena = make_arena(client)
        arena.evaluate_candidate(golden(client, arena), spec("abs", files={"/etc/app.conf": "k=v"}))
        assert captured["/etc/app.conf"] == b"k=v"

    def test_empty_bench_cmd_is_a_bench_failure(self) -> None:
        client = FakeClient()
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("nobench", bench_cmd=[]))
        assert result.status == "bench_failed"
        assert result.test_exit_code == 0
        assert client.machines == {}

    @pytest.mark.parametrize(("failing_run", "label"), [(1, "warmup run 1"), (3, "bench run 2")])
    def test_failing_bench_run(self, failing_run: int, label: str) -> None:
        count = {"n": 0}

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] != "run-bench":
                return 0
            count["n"] += 1
            return (9, "", "Segmentation fault") if count["n"] == failing_run else bench_out(5.0)

        client = FakeClient(handler)
        arena = make_arena(client, batch_bench=False, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("crashy"))
        assert result.status == "bench_failed"
        assert result.verdict == "failed"
        assert result.bench_stats is None
        assert label in result.error and "code 9" in result.error
        assert "Segmentation fault" in result.stderr_tail
        assert count["n"] == failing_run, "no further runs after the failure"
        assert client.machines == {}

    def test_bench_runs_and_warmups_follow_config(self) -> None:
        client = FakeClient(scripted({"c": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}))
        arena = make_arena(client, warmup_runs=2, bench_runs=5)
        result = arena.evaluate_candidate(golden(client, arena), spec("c"))
        assert result.bench_stats is not None
        assert result.bench_stats.samples_ms == [3.0, 4.0, 5.0, 6.0, 7.0]

    def test_output_tails_are_bounded(self) -> None:
        client = FakeClient(lambda machine, argv: (1, "o" * 50_000, "e" * 50_000))
        arena = make_arena(client)
        result = arena.evaluate_candidate(golden(client, arena), spec("loud"))
        assert len(result.stdout_tail) == engine.TAIL_CHARS
        assert len(result.stderr_tail) == engine.TAIL_CHARS

    def test_undecodable_output_does_not_break_evaluation(self) -> None:
        client = FakeClient(
            lambda machine, argv: [virtax.Output(bytes=b"\xff\xfeBENCH_MS=2\n"), virtax.Exited(code=0)]
        )
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("bin", test_cmd=None))
        assert result.status == "pass"

    # -- patch_diff

    DIFF = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-print('hi')\n+print('patched')\n"

    def test_patch_diff_is_applied_with_patch(self) -> None:
        client = FakeClient(scripted({"p": [1.0]}))
        arena = make_arena(client, warmup_runs=0, bench_runs=1, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("p", patch_diff=self.DIFF))
        assert result.status == "pass"
        execs = client.execs(result.machine_id)
        assert execs[0] == ["patch", "-p1", "--batch", "-i", engine.PATCH_FILE]
        assert execs[1:] == [["run-tests"], build_batched_bench_cmd(["run-bench"], 1)]
        written = {args[1]: args[2] for args, _ in client.calls_named("fs.write") if args[0] == result.machine_id}
        assert written == {f"/workspace/{engine.PATCH_FILE}": self.DIFF.encode()}

    def test_files_are_written_before_the_diff_is_applied(self) -> None:
        client = FakeClient(scripted({"p": [1.0]}))
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(
            golden(client, arena), spec("p", files={"other.py": "x"}, patch_diff=self.DIFF)
        )
        mine = [(name, args) for name, args, _ in client.calls if args and args[0] == result.machine_id]
        first_write = next(i for i, (name, args) in enumerate(mine) if name == "fs.write")
        assert mine[first_write][1][1] == "/workspace/other.py"
        patch_exec = next(i for i, (name, args) in enumerate(mine) if name == "inside.exec")
        assert first_write < patch_exec

    @pytest.mark.parametrize("missing_patch", [127, 126, "raises"])
    def test_python_fallback_when_patch_is_unavailable(self, missing_patch: Any) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] == "patch":
                if missing_patch == "raises":
                    return virtax.Invalid(SimpleNamespace(), "nothing to run: patch")  # type: ignore[arg-type]
                return (missing_patch, "", "sh: patch: not found")
            if argv[0] == "run-bench":
                return bench_out(1.0)
            return 0

        client = FakeClient(handler)
        arena = make_arena(client, warmup_runs=0, bench_runs=1, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("p", patch_diff=self.DIFF))
        assert result.status == "pass"
        execs = client.execs(result.machine_id)
        assert execs[1] == ["python3", engine.APPLY_SCRIPT_FILE, engine.PATCH_FILE]
        script = client.calls_named("fs.write")[-1][0]
        assert script[1] == f"/workspace/{engine.APPLY_SCRIPT_FILE}"
        compile(script[2].decode(), "apply.py", "exec")

    def test_patch_that_does_not_apply_is_an_apply_failure(self) -> None:
        client = FakeClient(
            lambda machine, argv: (1, "Hunk #1 FAILED at 1.", "") if argv[0] == "patch" else 0
        )
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("p", patch_diff=self.DIFF))
        assert result.status == "apply_failed"
        assert result.verdict == "failed"
        assert "patch exited with code 1" in result.error
        assert "Hunk #1 FAILED" in result.stdout_tail
        assert client.execs(result.machine_id) == [["patch", "-p1", "--batch", "-i", engine.PATCH_FILE]]
        assert client.machines == {}

    def test_failing_python_fallback_is_an_apply_failure(self) -> None:
        client = FakeClient(
            lambda machine, argv: (127, "", "") if argv[0] == "patch" else (1, "", "hunk #1 does not apply")
        )
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("p", patch_diff=self.DIFF))
        assert result.status == "apply_failed"
        assert "hunk #1 does not apply" in result.stderr_tail

    # -- errors and cleanup

    def test_unknown_point_is_an_error_result_not_an_exception(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        result = arena.evaluate_candidate("pt-missing", spec("x"))
        assert result.status == "error"
        assert result.verdict == "failed"
        assert result.machine_id == ""
        assert "no such point" in result.error
        assert client.calls_named("machine.create") == []
        assert client.calls_named("machine.remove") == []

    def test_fork_create_failure_is_an_error_and_sweeps_strays(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        point_id = golden(client, arena)
        client.fail["after_create"] = RuntimeError("no room on any worker")
        result = arena.evaluate_candidate(point_id, spec("x"))
        assert result.status == "error"
        assert "RuntimeError: no room on any worker" in result.error
        assert client.machines == {}, "the half-made fork was found by name and removed"

    @pytest.mark.parametrize("failing_call", ["fs.write", "inside.exec"])
    def test_exception_mid_evaluation_still_removes_the_fork(self, failing_call: str) -> None:
        client = FakeClient()
        arena = make_arena(client)
        point_id = golden(client, arena)
        client.fail[failing_call] = ConnectionError("connection lost")
        result = arena.evaluate_candidate(point_id, spec("x", files={"a.py": "1"}))
        assert result.status == "error"
        assert "ConnectionError: connection lost" in result.error
        assert result.bench_stats is None
        assert result.machine_id != ""
        assert client.machines == {}
        assert client.removed_machines[-1] == (result.machine_id, "all")

    def test_handler_exception_during_bench_removes_the_fork(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            batched = unwrap_batched_cmd(argv)
            if argv[0] == "run-bench" or (batched is not None and batched[0][0] == "run-bench"):
                raise TimeoutError("exec stream stalled")
            return 0

        client = FakeClient(handler)
        arena = make_arena(client, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("x"))
        assert result.status == "error"
        assert result.test_exit_code == 0
        assert "TimeoutError" in result.error
        assert client.machines == {}

    def test_keyboard_interrupt_propagates_but_the_fork_is_still_removed(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if machine.labels.get(LABEL_ROLE) == "fork":
                raise KeyboardInterrupt
            return 0

        client = FakeClient(handler)
        arena = make_arena(client)
        point_id = golden(client, arena)
        with pytest.raises(KeyboardInterrupt):
            arena.evaluate_candidate(point_id, spec("x"))
        assert client.machines == {}

    def test_stop_failure_does_not_prevent_removal(self) -> None:
        client = FakeClient(scripted({"x": [1.0]}))
        arena = make_arena(client)
        point_id = golden(client, arena)

        def stop_fails(machine_id: str, **kwargs: Any) -> BaseException:
            client.machines[machine_id].phase = "stopped"  # it stopped by itself
            return conflict("wrong phase")

        client.fail["machine.stop"] = stop_fails
        result = arena.evaluate_candidate(point_id, spec("x"))
        assert result.status == "pass" and result.error == ""
        assert client.machines == {}

    def test_removal_is_retried_once(self) -> None:
        client = FakeClient(scripted({"x": [1.0]}))
        arena = make_arena(client)
        point_id = golden(client, arena)
        attempts = {"n": 0}

        def flaky(machine_id: str, **kwargs: Any) -> BaseException | None:
            attempts["n"] += 1
            return RuntimeError("busy") if attempts["n"] == 1 else None

        client.fail["machine.remove"] = flaky
        result = arena.evaluate_candidate(point_id, spec("x"))
        assert attempts["n"] == 2
        assert result.status == "pass" and result.error == ""
        assert client.machines == {}

    def test_machine_already_gone_counts_as_removed(self) -> None:
        client = FakeClient(scripted({"x": [1.0]}))
        arena = make_arena(client)
        point_id = golden(client, arena)
        client.fail["machine.stop"] = lambda machine_id, **kwargs: (client.machines.pop(machine_id), missing())[1]
        result = arena.evaluate_candidate(point_id, spec("x"))
        assert result.status == "pass" and result.error == ""
        assert arena.live_machines == frozenset()

    def test_fork_that_cannot_be_removed_is_reported_not_hidden(self) -> None:
        client = FakeClient(scripted({"x": [1.0]}))
        events: list[dict] = []
        arena = make_arena(client, events)
        point_id = golden(client, arena)
        client.fail["machine.remove"] = RuntimeError("remove refused")
        result = arena.evaluate_candidate(point_id, spec("x"))
        assert result.status == "pass", "the measurement itself is still valid"
        assert f"machine {result.machine_id} could not be removed" in result.error
        assert arena.live_machines == {result.machine_id}
        failures = [event for event in events if event["event"] == "cleanup_failed"]
        assert failures and failures[0]["id"] == result.machine_id and "remove refused" in failures[0]["error"]

    def test_listener_exceptions_never_break_evaluation(self) -> None:
        client = FakeClient(scripted({"x": [1.0]}))

        def listener(event: dict) -> None:
            raise RuntimeError("listener bug")

        arena = PatchArena(client, ArenaConfig(warmup_runs=0, bench_runs=1), on_event=listener)  # type: ignore[arg-type]
        result = arena.evaluate_candidate(golden(client, arena), spec("x"))
        assert result.status == "pass"
        assert client.machines == {}

    def test_machine_names_are_cluster_safe(self) -> None:
        client = FakeClient(scripted({"my-patch-v2-final": [1.0]}))
        arena = make_arena(client)
        arena.evaluate_candidate(golden(client, arena), spec("My Patch_v2 (final)!"))
        _, kwargs = client.calls_named("machine.create")[-1]
        assert kwargs["name"] == f"arena-{arena.arena_id}-c-my-patch-v2-final"
        assert kwargs["labels"][LABEL_CANDIDATE] == "my-patch-v2-final"


# ----------------------------------------------------------------------------- run


THREE = {"baseline": [100.0, 101.0, 99.0, 100.0], "fast": [40.0, 41.0, 39.0, 40.0], "broken": [1.0]}


def run_three(client: FakeClient, **config: Any) -> tuple[PatchArena, ArenaReport, list[dict]]:
    events: list[dict] = []
    config.setdefault("use_point_cache", False)
    arena = make_arena(client, events, **config)
    report = arena.run({"app.py": "x"}, [spec("baseline"), spec("fast"), spec("broken")], setup_cmd=["true"])
    return arena, report, events


class TestRun:
    def test_full_run_ranks_rejects_and_cleans_up(self) -> None:
        client = FakeClient(scripted(THREE, failing_tests={"broken"}))
        arena, report, events = run_three(client)

        assert [one.name for one in report.results] == ["baseline", "fast", "broken"]
        baseline, fast, broken = report.results
        assert (baseline.status, baseline.verdict, baseline.speedup_vs_baseline) == ("pass", "baseline", 1.0)
        assert (fast.status, fast.verdict) == ("pass", "win")
        assert fast.speedup_vs_baseline == pytest.approx(2.5)
        assert (broken.status, broken.verdict, broken.speedup_vs_baseline) == ("test_failed", "failed", None)
        assert broken.bench_stats is None

        assert report.arena_id == arena.arena_id
        assert report.cluster_api == "fake-cluster"
        assert report.cluster_build == "fake-build-1"
        assert report.image == "docker.io/library/python:3.12-alpine"
        assert report.config is arena.config
        assert report.point_id in client.removed_points
        assert report.total_wall_ms > 0
        assert report.golden_boot_ms >= 0 and report.point_capture_ms >= 0
        datetime.datetime.fromisoformat(report.created_at)

        assert_no_leaks(client, arena, ignore_base_disks=True)
        assert len(client.removed_machines) == 4  # golden + three forks
        assert all(disks == "all" for _, disks in client.removed_machines)
        assert len({one.machine_id for one in report.results}) == 3, "every candidate had its own machine"

        names = [event["event"] for event in events]
        assert names[0] == "arena_started" and names[-1] == "arena_finished"
        assert names.index("point_captured") < names.index("candidate_started")
        assert names.index("verdicts_assigned") < names.index("point_removed") < names.index("arena_finished")
        assert names.count("candidate_finished") == 3
        assert events[-1]["passed"] == 2 and events[-1]["failed"] == 1
        verdicts = next(event for event in events if event["event"] == "verdicts_assigned")
        assert verdicts["reference"] == "baseline"
        assert verdicts["verdicts"] == {"baseline": "baseline", "fast": "win", "broken": "failed"}

    def test_report_is_json_serialisable(self) -> None:
        client = FakeClient(scripted(THREE, failing_tests={"broken"}))
        _, report, events = run_three(client)
        decoded = json.loads(json.dumps(report.to_dict()))
        assert decoded["results"][1]["verdict"] == "win"
        assert decoded["config"]["bench_runs"] == 3
        json.dumps(events)

    def test_golden_setup_cmd_is_passed_through(self) -> None:
        client = FakeClient(scripted(THREE))
        run_three(client)
        assert client.execs()[0] == ["true"]

    def test_slower_candidate_is_a_regression_and_equal_is_neutral(self) -> None:
        times = {"baseline": [100.0], "slow": [180.0], "same": [100.4]}
        client = FakeClient(scripted(times))
        report = make_arena(client).run({"a": "1"}, [spec("baseline"), spec("slow"), spec("same")])
        by_name = {one.name: one for one in report.results}
        assert by_name["slow"].verdict == "regression"
        assert by_name["slow"].speedup_vs_baseline == pytest.approx(100 / 180)
        assert by_name["same"].verdict == "neutral"

    def test_baseline_is_found_by_name_wherever_it_is(self) -> None:
        times = {"fast": [50.0], "baseline": [100.0]}
        client = FakeClient(scripted(times))
        report = make_arena(client).run({"a": "1"}, [spec("fast"), spec("baseline")])
        fast, baseline = report.results
        assert baseline.verdict == "baseline"
        assert fast.verdict == "win" and fast.speedup_vs_baseline == pytest.approx(2.0)

    def test_first_passing_candidate_is_the_reference_without_a_baseline(self) -> None:
        times = {"alpha": [100.0], "beta": [50.0], "gamma": [1.0]}
        client = FakeClient(scripted(times, failing_tests={"alpha"}))
        report = make_arena(client).run({"a": "1"}, [spec("alpha"), spec("beta"), spec("gamma")])
        alpha, beta, gamma = report.results
        assert alpha.verdict == "failed"
        assert (beta.verdict, beta.speedup_vs_baseline) == ("baseline", 1.0)
        assert gamma.verdict == "win" and gamma.speedup_vs_baseline == pytest.approx(50.0)

    def test_failing_baseline_leaves_nothing_scored(self) -> None:
        times = {"baseline": [100.0], "other": [80.0], "third": [160.0]}
        client = FakeClient(scripted(times, failing_tests={"baseline"}))
        report = make_arena(client).run({"a": "1"}, [spec("baseline"), spec("other"), spec("third")])
        baseline, other, third = report.results
        assert (baseline.status, baseline.verdict, baseline.speedup_vs_baseline) == ("test_failed", "failed", None)
        for one in (other, third):
            assert (one.status, one.verdict, one.speedup_vs_baseline) == ("pass", "failed", None)
            assert one.error == "baseline failed"

    def test_all_candidates_failing_still_reports_and_cleans_up(self) -> None:
        client = FakeClient(scripted(THREE, failing_tests={"baseline", "fast", "broken"}))
        arena, report, events = run_three(client)
        assert [one.verdict for one in report.results] == ["failed"] * 3
        assert all(one.speedup_vs_baseline is None for one in report.results)
        assert next(e for e in events if e["event"] == "verdicts_assigned")["reference"] is None
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_one_crashing_candidate_does_not_disturb_the_others(self) -> None:
        inner = scripted(THREE)

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if machine.labels.get(LABEL_CANDIDATE) == "broken":
                raise ConnectionError("worker died")
            return inner(machine, argv)

        client = FakeClient(handler)
        arena, report, _ = run_three(client)
        baseline, fast, broken = report.results
        assert broken.status == "error" and "worker died" in broken.error and broken.verdict == "failed"
        assert baseline.verdict == "baseline" and fast.verdict == "win"
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_single_candidate(self) -> None:
        client = FakeClient(scripted({"only": [5.0]}))
        arena = make_arena(client, use_point_cache=False)
        report = arena.run({"a": "1"}, [spec("only")])
        assert report.results[0].verdict == "baseline"
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_rejects_empty_and_duplicate_patches_before_touching_the_cluster(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        with pytest.raises(ValueError, match="at least one"):
            arena.run({"a": "1"}, [])
        with pytest.raises(ValueError, match="unique"):
            arena.run({"a": "1"}, [spec("dup"), spec("dup")])
        assert client.calls == []

    def test_golden_failure_raises_and_leaves_nothing(self) -> None:
        client = FakeClient(lambda machine, argv: 1)
        events: list[dict] = []
        arena = make_arena(client, events)
        with pytest.raises(ArenaError):
            arena.run({"a": "1"}, [spec("baseline")], setup_cmd=["false"])
        assert_no_leaks(client, arena, ignore_base_disks=True)
        assert events[-1]["event"] == "arena_failed"

    def test_point_is_removed_even_when_evaluation_blows_up(self) -> None:
        client = FakeClient(scripted(THREE))
        arena = make_arena(client, use_point_cache=False)
        boom = RuntimeError("internal bug")

        def explode(*args: Any, **kwargs: Any) -> Any:
            raise boom

        arena._assign_verdicts = explode  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="internal bug"):
            arena.run({"a": "1"}, [spec("baseline"), spec("fast")])
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_keep_golden_survives_the_run_but_the_point_does_not(self) -> None:
        client = FakeClient(scripted(THREE))
        arena, report, _ = run_three(client, keep_golden=True)
        assert client.points == {}
        (survivor,) = client.machines.values()
        assert survivor.labels[LABEL_ROLE] == "golden" and survivor.phase == "running"
        assert arena.cleanup() == {"machines_removed": 1, "points_removed": 0}
        assert client.machines == {}

    def test_version_failure_does_not_stop_the_run(self) -> None:
        client = FakeClient(scripted(THREE))
        client.fail["cluster.version"] = RuntimeError("no leader")
        _, report, _ = run_three(client)
        assert report.cluster_build == "unknown"
        assert report.results[1].verdict == "win"

    def test_cluster_api_prefers_public_api_attribute(self) -> None:
        client = FakeClient(scripted(THREE))
        client.api = "public-api"  # type: ignore[attr-defined]
        _, report, _ = run_three(client)
        assert report.cluster_api == "public-api"

    def test_cluster_api_falls_back_to_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = FakeClient(scripted(THREE))
        del client._wire
        monkeypatch.setenv("VIRTAX_API", "10.1.2.3")
        _, report, _ = run_three(client)
        assert report.cluster_api == "10.1.2.3"

    def test_arena_can_run_twice(self) -> None:
        client = FakeClient(scripted(THREE))
        arena = make_arena(client, use_point_cache=False)
        first = arena.run({"a": "1"}, [spec("baseline"), spec("fast")])
        second = arena.run({"a": "1"}, [spec("baseline"), spec("fast")])
        assert first.point_id != second.point_id
        assert first.oci_disk_reused is False
        assert second.oci_disk_reused is True
        assert second.results[1].verdict == "win"
        assert_no_leaks(client, arena, ignore_base_disks=True)


class TestConcurrency:
    @staticmethod
    def slow_handler(times: dict[str, list[float]], delay: float = 0.03) -> ExecHandler:
        inner = scripted(times)

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] == "run-tests" or (
                len(argv) == 7 and argv[0] == "sh" and argv[1] == DRIVER_SCRIPT_PATH and argv[5]
            ):
                time.sleep(delay)
            return inner(machine, argv)

        return handler

    @pytest.mark.parametrize("limit", [1, 2, 4])
    def test_live_forks_never_exceed_max_concurrency(self, limit: int) -> None:
        names = [f"c{index}" for index in range(8)]
        client = FakeClient(self.slow_handler({name: [10.0] for name in names}))
        arena = PatchArena(
            client,  # type: ignore[arg-type]
            ArenaConfig(max_concurrency=limit, warmup_runs=0, bench_runs=1, use_point_cache=False),
            defer_teardown=False,
        )
        report = arena.run({"a": "1"}, [spec(name) for name in names])
        assert client.max_live_forks <= limit
        if limit > 1:
            assert client.max_live_forks > 1, "candidates really did run side by side"
        assert [one.name for one in report.results] == names, "results keep the order given"
        assert all(one.status == "pass" for one in report.results)
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_non_positive_concurrency_is_treated_as_one(self) -> None:
        client = FakeClient(self.slow_handler({"a": [1.0], "b": [1.0]}))
        arena = PatchArena(client, ArenaConfig(max_concurrency=0), defer_teardown=False)  # type: ignore[arg-type]
        report = arena.run({"a": "1"}, [spec("a"), spec("b")])
        assert client.max_live_forks == 1
        assert len(report.results) == 2

    def test_many_candidates_in_parallel_leak_nothing_and_mix_nothing_up(self) -> None:
        names = [f"cand-{index}" for index in range(24)]
        times = {name: [float(10 + index)] for index, name in enumerate(names)}
        times["cand-7"] = [1.0]
        client = FakeClient(scripted(times, failing_tests={"cand-3", "cand-11"}))
        events: list[dict] = []
        arena = make_arena(client, events, max_concurrency=8, warmup_runs=1, bench_runs=4, use_point_cache=False)
        patches = [spec(name, files={"who.txt": name}) for name in names]

        report = arena.run({"a": "1"}, patches)

        for index, one in enumerate(report.results):
            assert one.name == names[index]
            if one.name in ("cand-3", "cand-11"):
                assert one.status == "test_failed"
                continue
            assert one.bench_stats is not None
            assert one.bench_stats.samples_ms == [times[one.name][0]] * 4, "samples belong to their own candidate"
        assert len({one.machine_id for one in report.results}) == 24
        assert_no_leaks(client, arena, ignore_base_disks=True)
        assert len(client.removed_machines) == 25
        # Every fork got exactly its own file.
        for (machine_id, path, data), _ in client.calls_named("fs.write"):
            if path == "/workspace/who.txt":
                owner = next(one for one in report.results if one.machine_id == machine_id)
                assert data.decode() == owner.name
        assert sum(1 for event in events if event["event"] == "candidate_finished") == 24

    def test_events_are_delivered_one_at_a_time(self) -> None:
        names = [f"c{index}" for index in range(6)]
        client = FakeClient(scripted({name: [1.0] for name in names}))
        active = {"now": 0, "max": 0}
        guard = threading.Lock()

        def listener(event: dict) -> None:
            with guard:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            time.sleep(0.001)
            with guard:
                active["now"] -= 1

        arena = PatchArena(client, ArenaConfig(max_concurrency=6, warmup_runs=0, bench_runs=2), on_event=listener)  # type: ignore[arg-type]
        arena.run({"a": "1"}, [spec(name) for name in names])
        assert active["max"] == 1

    def test_shared_client_is_used_by_default(self) -> None:
        client = FakeClient(scripted(THREE))
        arena, report, _ = run_three(client, max_concurrency=3)
        assert all(one.status == "pass" for one in report.results)
        assert client.closed is False, "a client the caller owns is never closed"

    def test_client_factory_gives_each_worker_thread_its_own_client(self) -> None:
        handler = self.slow_handler({name: [10.0] for name in ("a", "b", "c", "d")})
        main = FakeClient(handler)
        made: list[FakeClient] = []
        creating = {"now": 0, "max": 0}
        guard = threading.Lock()

        def factory() -> FakeClient:
            with guard:
                creating["now"] += 1
                creating["max"] = max(creating["max"], creating["now"])
            time.sleep(0.01)
            # Per-thread clients are separate connections to the same cluster.
            twin = FakeClient(handler)
            twin.lock = main.lock
            twin.machines, twin.points, twin.disks = main.machines, main.points, main.disks
            twin.removed_machines = main.removed_machines
            twin._next = main._next  # type: ignore[method-assign]
            with guard:
                creating["now"] -= 1
                made.append(twin)
            return twin

        arena = PatchArena(
            main, ArenaConfig(max_concurrency=2, warmup_runs=0, bench_runs=1, use_point_cache=False), client_factory=factory  # type: ignore[arg-type]
        )
        report = arena.run({"a": "1"}, [spec(name) for name in ("a", "b", "c", "d")])

        assert all(one.status == "pass" for one in report.results)
        assert 1 <= len(made) <= 2, "one client per worker thread, reused across candidates"
        assert creating["max"] == 1, "clients are created one at a time"
        assert all(twin.closed for twin in made), "clients the arena made are closed when the run ends"
        assert main.closed is False
        # Forks were driven only through the workers' clients, the golden only through the caller's.
        assert [args[0] for args, _ in main.calls_named("image.point")] == []
        assert sum(len(twin.calls_named("image.point")) for twin in made) == 4
        assert len(main.calls_named("machine.capture")) == 1
        assert main.machines == {} and main.points == {}


# ------------------------------------------------------------------------- cleanup


class TestCleanup:
    def test_removes_only_what_carries_the_namespace_label(self) -> None:
        client = FakeClient()
        ns = {LABEL_NAMESPACE: "virtax-perf-arena"}
        client.machines["m-run"] = FakeMachine("m-run", "a", dict(ns), phase="running")
        client.machines["m-stop"] = FakeMachine("m-stop", "b", dict(ns), phase="stopped")
        client.machines["m-hib"] = FakeMachine("m-hib", "c", dict(ns), phase="hibernated")
        client.machines["m-other"] = FakeMachine("m-other", "d", {LABEL_NAMESPACE: "someone-else"})
        client.machines["m-plain"] = FakeMachine("m-plain", "e", {})
        client.points["pt-1"] = FakePoint("pt-1", "m-run", "p", dict(ns), {}, set())
        client.points["pt-2"] = FakePoint("pt-2", "m-run", "p", dict(ns), {}, set())
        client.points["pt-other"] = FakePoint("pt-other", "x", "p", {LABEL_NAMESPACE: "someone-else"}, {}, set())
        events: list[dict] = []

        result = make_arena(client, events).cleanup()

        assert result == {"machines_removed": 3, "points_removed": 2}
        assert set(client.machines) == {"m-other", "m-plain"}
        assert set(client.points) == {"pt-other"}
        # Only the running machine needed stopping.
        assert client.calls_named("machine.stop") == [(("m-run",), {"force": True, "wait": True})]
        assert sorted(client.removed_machines) == [("m-hib", "all"), ("m-run", "all"), ("m-stop", "all")]
        assert client.calls_named("machine.list") == [((), {"labels": ns})]
        assert client.calls_named("point.list") == [((), {"labels": ns})]
        assert events[-1] == {**events[-1], "event": "cleanup_done", "machines_removed": 3, "points_removed": 2}

    def test_machines_go_before_points(self) -> None:
        client = FakeClient()
        ns = {LABEL_NAMESPACE: "virtax-perf-arena"}
        client.machines["m-1"] = FakeMachine("m-1", "a", dict(ns))
        client.points["pt-1"] = FakePoint("pt-1", "m-1", "p", dict(ns), {}, set())
        make_arena(client).cleanup()
        order = [name for name, _, _ in client.calls if name in ("machine.remove", "point.remove")]
        assert order == ["machine.remove", "point.remove"]

    def test_nothing_to_clean(self) -> None:
        assert make_arena(FakeClient()).cleanup() == {"machines_removed": 0, "points_removed": 0}

    def test_uses_the_configured_namespace(self) -> None:
        client = FakeClient()
        client.machines["m-1"] = FakeMachine("m-1", "a", {LABEL_NAMESPACE: "team-a"})
        client.machines["m-2"] = FakeMachine("m-2", "b", {LABEL_NAMESPACE: "virtax-perf-arena"})
        assert make_arena(client, label_namespace="team-a").cleanup()["machines_removed"] == 1
        assert set(client.machines) == {"m-2"}

    def test_one_stuck_item_does_not_stop_the_rest(self) -> None:
        client = FakeClient()
        ns = {LABEL_NAMESPACE: "virtax-perf-arena"}
        for index in range(3):
            client.machines[f"m-{index}"] = FakeMachine(f"m-{index}", None, dict(ns))
            client.points[f"pt-{index}"] = FakePoint(f"pt-{index}", "m", None, dict(ns), {}, set())
        client.fail["machine.remove"] = lambda machine_id, **kw: RuntimeError("stuck") if machine_id == "m-1" else None
        client.fail["point.remove"] = lambda point_id: RuntimeError("held") if point_id == "pt-0" else None
        events: list[dict] = []

        result = make_arena(client, events).cleanup()

        assert result == {"machines_removed": 2, "points_removed": 2}
        assert set(client.machines) == {"m-1"}
        assert set(client.points) == {"pt-0"}
        stuck = {(event["kind"], event["id"]) for event in events if event["event"] == "cleanup_failed"}
        assert stuck == {("machine", "m-1"), ("point", "pt-0")}

    def test_things_removed_by_someone_else_meanwhile_count_as_removed(self) -> None:
        client = FakeClient()
        ns = {LABEL_NAMESPACE: "virtax-perf-arena"}
        client.machines["m-1"] = FakeMachine("m-1", None, dict(ns), phase="stopped")
        client.points["pt-1"] = FakePoint("pt-1", "m", None, dict(ns), {}, set())
        client.fail["machine.remove"] = missing()
        client.fail["point.remove"] = missing()
        assert make_arena(client).cleanup() == {"machines_removed": 1, "points_removed": 1}

    def test_cleans_up_after_a_crashed_run_of_another_arena(self) -> None:
        client = FakeClient()
        crashed = make_arena(client, keep_golden=True, use_point_cache=False)
        point_id = golden(client, crashed)
        client.machine.create(client.image.point(point_id), name="stray", labels=crashed._labels("fork"), wait=True)
        assert len(client.machines) == 2 and len(client.points) == 1

        assert make_arena(client).cleanup() == {"machines_removed": 2, "points_removed": 1}
        assert client.machines == {} and client.points == {}


# ---------------------------------------------------------- patch applier fallback


def unified(old: str | None, new: str | None, path: str) -> str:
    return "".join(
        difflib.unified_diff(
            [] if old is None else old.splitlines(keepends=True),
            [] if new is None else new.splitlines(keepends=True),
            "/dev/null" if old is None else f"a/{path}",
            "/dev/null" if new is None else f"b/{path}",
        )
    )


def apply_script(folder: Path, diff: str) -> subprocess.CompletedProcess[str]:
    (folder / "apply.py").write_text(engine._PY_APPLY_SCRIPT, encoding="utf-8")
    (folder / "change.diff").write_text(diff, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "apply.py", "change.diff"], cwd=folder, capture_output=True, text=True, check=False
    )


class TestPythonPatchApplier:
    OLD = "".join(f"line {index}\n" for index in range(1, 41))

    def test_modifies_in_several_hunks(self, tmp_path: Path) -> None:
        new = self.OLD.replace("line 3\n", "line three\n").replace("line 30\n", "line 30\nadded\n")
        new = new.replace("line 20\n", "")
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "mod.txt").write_text(self.OLD)
        done = apply_script(tmp_path, unified(self.OLD, new, "pkg/mod.txt"))
        assert done.returncode == 0, done.stderr
        assert (tmp_path / "pkg" / "mod.txt").read_text() == new

    def test_creates_and_deletes_files(self, tmp_path: Path) -> None:
        (tmp_path / "gone.txt").write_text("bye\nnow\n")
        diff = unified(None, "fresh\nfile\n", "new/dir/made.txt") + unified("bye\nnow\n", None, "gone.txt")
        done = apply_script(tmp_path, diff)
        assert done.returncode == 0, done.stderr
        assert (tmp_path / "new" / "dir" / "made.txt").read_text() == "fresh\nfile\n"
        assert not (tmp_path / "gone.txt").exists()

    def test_handles_missing_newline_at_end_of_file(self, tmp_path: Path) -> None:
        old, new = "a\nb\nc", "a\nB\nc\nd"
        (tmp_path / "f.txt").write_text(old)
        diff = (
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,4 @@\n a\n-b\n-c\n\\ No newline at end of file\n"
            "+B\n+c\n+d\n\\ No newline at end of file\n"
        )
        done = apply_script(tmp_path, diff)
        assert done.returncode == 0, done.stderr
        assert (tmp_path / "f.txt").read_text() == new

    def test_applies_at_an_offset_when_lines_moved(self, tmp_path: Path) -> None:
        new = self.OLD.replace("line 25\n", "line twenty-five\n")
        diff = unified(self.OLD, new, "f.txt")
        shifted = "preamble\n" * 5 + self.OLD
        (tmp_path / "f.txt").write_text(shifted)
        done = apply_script(tmp_path, diff)
        assert done.returncode == 0, done.stderr
        assert (tmp_path / "f.txt").read_text() == "preamble\n" * 5 + new

    def test_agrees_with_system_patch(self, tmp_path: Path) -> None:
        if shutil.which("patch") is None:
            pytest.skip("no patch binary on this host")
        new = self.OLD.replace("line 7\n", "LINE 7\nextra\n").replace("line 33\n", "")
        diff = unified(self.OLD, new, "f.txt")
        ours, theirs = tmp_path / "ours", tmp_path / "theirs"
        for folder in (ours, theirs):
            folder.mkdir()
            (folder / "f.txt").write_text(self.OLD)
        assert apply_script(ours, diff).returncode == 0
        (theirs / "change.diff").write_text(diff)
        subprocess.run(["patch", "-p1", "--batch", "-i", "change.diff"], cwd=theirs, check=True, capture_output=True)
        assert (ours / "f.txt").read_text() == (theirs / "f.txt").read_text() == new

    def test_mismatch_fails_and_writes_nothing(self, tmp_path: Path) -> None:
        other = "something\nelse\nentirely\n"
        (tmp_path / "ok.txt").write_text(self.OLD)
        (tmp_path / "bad.txt").write_text(other)
        good = unified(self.OLD, self.OLD.replace("line 5\n", "five\n"), "ok.txt")
        bad = unified(self.OLD, self.OLD.replace("line 9\n", "nine\n"), "bad.txt")
        done = apply_script(tmp_path, good + bad)
        assert done.returncode != 0
        assert "does not apply" in done.stderr
        assert (tmp_path / "ok.txt").read_text() == self.OLD, "all or nothing"
        assert (tmp_path / "bad.txt").read_text() == other

    def test_refuses_paths_outside_the_working_directory(self, tmp_path: Path) -> None:
        work = tmp_path / "work"
        work.mkdir()
        diff = "--- /dev/null\n+++ b/../../escape.txt\n@@ -0,0 +1 @@\n+pwned\n"
        done = apply_script(work, diff)
        assert done.returncode != 0
        assert not (tmp_path / "escape.txt").exists()
        assert not (tmp_path.parent / "escape.txt").exists()

    def test_applies_hunk_containing_triple_dash_and_plus_lines(self, tmp_path: Path) -> None:
        (tmp_path / "query.sql").write_text("-- old comment\nSELECT 1;\n")
        diff = "--- a/query.sql\n+++ b/query.sql\n@@ -1,2 +1,2 @@\n--- old comment\n+++ new comment\n SELECT 1;\n"
        done = apply_script(tmp_path, diff)
        assert done.returncode == 0, done.stderr
        assert (tmp_path / "query.sql").read_text() == "++ new comment\nSELECT 1;\n"

    def test_empty_patch_is_an_error(self, tmp_path: Path) -> None:
        assert apply_script(tmp_path, "not a diff\n").returncode != 0


# ---------------------------------------------------------------------- demo suite


DEMO_NAMES = ["baseline", "fast_index_opt", "broken_logic_bug"]


def materialise(folder: Path, seed: dict[str, str], patch: PatchSpec) -> None:
    for name, content in {**seed, **patch.files}.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def host_cmd(command: list[str]) -> list[str]:
    return [sys.executable if part == "python3" else part for part in command]


class TestDemoSuite:
    def test_loads_three_candidates(self) -> None:
        seed, patches = load_demo_suite()
        assert set(seed) == {"textindex.py", "test_textindex.py", "bench_textindex.py"}
        assert all(isinstance(content, str) and content for content in seed.values())
        assert [patch.name for patch in patches] == DEMO_NAMES
        for patch in patches:
            assert isinstance(patch, PatchSpec)
            assert patch.test_cmd and patch.bench_cmd and patch.description
            assert patch.patch_diff == "" and patch.setup_cmd is None
        baseline, fast, broken = patches
        assert baseline.files == {}
        assert set(fast.files) == set(broken.files) == {"textindex.py"}
        assert fast.files["textindex.py"] != broken.files["textindex.py"] != seed["textindex.py"]

    def test_demo_dir_can_be_overridden(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "target" / "sub").mkdir(parents=True)
        (tmp_path / "target" / "main.py").write_text("print(1)\n")
        (tmp_path / "target" / "sub" / "util.py").write_text("X = 1\n")
        (tmp_path / "target" / "sub" / "__pycache__").mkdir()
        (tmp_path / "target" / "sub" / "__pycache__" / "util.cpython-312.pyc").write_bytes(b"\x00")
        (tmp_path / "fix.py").write_text("print(2)\n")
        (tmp_path / "fix.diff").write_text("--- a/main.py\n+++ b/main.py\n")
        (tmp_path / "one.json").write_text(
            json.dumps(
                {
                    "name": "one",
                    "files": {"inline.txt": "hello"},
                    "files_from": {"main.py": "fix.py"},
                    "patch_diff_from": "fix.diff",
                    "setup_cmd": ["true"],
                    "bench_cmd": ["python3", "main.py"],
                }
            )
        )
        (tmp_path / "suite.json").write_text(json.dumps({"target_dir": "target", "candidates": ["one.json"]}))
        monkeypatch.setenv(engine.DEMO_DIR_ENV, str(tmp_path))

        seed, (one,) = load_demo_suite()

        assert seed == {"main.py": "print(1)\n", "sub/util.py": "X = 1\n"}
        assert one.files == {"inline.txt": "hello", "main.py": "print(2)\n"}
        assert one.patch_diff.startswith("--- a/main.py")
        assert one.setup_cmd == ["true"] and one.test_cmd is None and one.bench_cmd == ["python3", "main.py"]

    def test_missing_demo_dir_is_a_clear_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(engine.DEMO_DIR_ENV, str(tmp_path / "nowhere"))
        with pytest.raises(FileNotFoundError, match="VIRTAX_ARENA_DEMO_DIR"):
            load_demo_suite()

    def test_demo_candidates_behave_as_advertised_for_real(self, tmp_path: Path) -> None:
        """Runs the real demo tests and benchmark on this host for each candidate."""
        seed, patches = load_demo_suite()
        outcomes: dict[str, tuple[int, str | None, float | None]] = {}
        for patch in patches:
            folder = tmp_path / patch.name
            folder.mkdir()
            materialise(folder, seed, patch)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            tests = subprocess.run(host_cmd(patch.test_cmd or []), cwd=folder, capture_output=True, text=True, env=env)
            checksum, best = None, None
            for _ in range(3):
                bench = subprocess.run(
                    host_cmd(patch.bench_cmd), cwd=folder, capture_output=True, text=True, env=env, check=True
                )
                sample = parse_bench_ms(bench.stdout)
                assert sample is not None, "the demo benchmark reports BENCH_MS"
                best = sample if best is None else min(best, sample)
                checksum = next(line for line in bench.stdout.splitlines() if line.startswith("RESULT_CHECKSUM="))
            outcomes[patch.name] = (tests.returncode, checksum, best)

        base_rc, base_sum, base_ms = outcomes["baseline"]
        fast_rc, fast_sum, fast_ms = outcomes["fast_index_opt"]
        broken_rc, broken_sum, _ = outcomes["broken_logic_bug"]
        assert base_rc == 0 and fast_rc == 0
        assert fast_sum == base_sum, "the optimisation returns exactly the baseline's results"
        assert base_ms is not None and fast_ms is not None
        assert base_ms / fast_ms > 1.5, f"expected a clear speedup, got {base_ms / fast_ms:.2f}x"
        assert broken_rc != 0, "the broken candidate fails its correctness tests"
        assert broken_sum != base_sum

    def test_demo_suite_end_to_end_through_the_arena(self, tmp_path: Path) -> None:
        """The whole arena over the real demo, with guest commands run on this host in per-machine folders."""

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            folder = tmp_path / machine.id
            folder.mkdir(exist_ok=True)
            bin_dir = tmp_path / "_host_bin"
            bin_dir.mkdir(exist_ok=True)
            py_shim = bin_dir / "python3"
            if not py_shim.exists():
                py_shim.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
                py_shim.chmod(0o755)
            local_driver = folder / "_arena_driver.sh"
            for path, data in machine.files.items():
                if path == DRIVER_SCRIPT_PATH:
                    local_driver.write_bytes(data)
                    continue
                target = folder / Path(path).relative_to("/workspace")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            run_argv = [
                str(local_driver) if part == DRIVER_SCRIPT_PATH else part
                for part in host_cmd(argv)
            ]
            done = subprocess.run(
                run_argv,
                cwd=folder,
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                },
            )
            return done.returncode, done.stdout, done.stderr

        client = FakeClient(handler)
        events: list[dict] = []
        arena = make_arena(client, events, max_concurrency=1, warmup_runs=1, bench_runs=3, use_point_cache=False)
        seed, patches = load_demo_suite()

        report = arena.run(seed, patches)

        baseline, fast, broken = report.results
        assert (baseline.status, baseline.verdict) == ("pass", "baseline")
        assert (fast.status, fast.verdict) == ("pass", "win"), fast.error
        assert fast.speedup_vs_baseline is not None and fast.speedup_vs_baseline > 1.5
        assert (broken.status, broken.verdict) == ("test_failed", "failed")
        assert broken.test_exit_code not in (0, None)
        assert broken.bench_stats is None and broken.speedup_vs_baseline is None
        assert "FAILED" in broken.stderr_tail
        assert {e["source"] for e in events if e["event"] == "bench_sample"} == {"BENCH_MS"}
        assert_no_leaks(client, arena, ignore_base_disks=True)


# ------------------------------------------------------- v0.2 caching / batching


class TestPointCacheAndBaseDisk:
    def test_point_cache_hit_skips_golden_boot_and_preserves_point(self) -> None:
        client = FakeClient(scripted(THREE))
        events_one: list[dict] = []
        arena_one = make_arena(client, events_one, use_point_cache=True)
        first = arena_one.run({"app.py": "v1"}, [spec("baseline"), spec("fast")])

        assert first.point_cache_hit is False
        assert first.oci_disk_reused is False
        assert first.point_id in client.points
        assert LABEL_POINT_KEY in client.points[first.point_id].labels
        assert len(client.disks) == 1
        (base_disk,) = client.disks.values()
        assert base_disk.labels[LABEL_ROLE] == ROLE_BASE_DISK
        assert "point_removed" not in [e["event"] for e in events_one]

        creates_before = len(client.calls_named("image.oci"))
        captures_before = len(client.calls_named("machine.capture"))
        events_two: list[dict] = []
        arena_two = make_arena(client, events_two, use_point_cache=True)
        second = arena_two.run({"app.py": "v1"}, [spec("baseline"), spec("fast")])

        assert second.point_cache_hit is True
        assert second.point_id == first.point_id
        assert second.golden_boot_ms == 0.0
        assert second.point_capture_ms == 0.0
        assert len(client.calls_named("image.oci")) == creates_before
        assert len(client.calls_named("machine.capture")) == captures_before
        assert any(e["event"] == "point_cache_hit" and e["point_id"] == first.point_id for e in events_two)
        assert first.point_id in client.points
        assert second.results[1].verdict == "win"

    def test_point_cache_pins_unpinned_hit(self) -> None:
        client = FakeClient(scripted({"only": [5.0]}))
        arena_one = make_arena(client, use_point_cache=True, pin_point=False)
        first = arena_one.run({"app.py": "v1"}, [spec("only")])
        assert client.points[first.point_id].pinned is False

        arena_two = make_arena(client, use_point_cache=True, pin_point=True)
        second = arena_two.run({"app.py": "v1"}, [spec("only")])
        assert second.point_cache_hit is True
        assert client.points[first.point_id].pinned is True

    def test_point_cache_invalidates_on_seed_and_cluster_build_change(self) -> None:
        client = FakeClient(scripted(THREE))
        arena = make_arena(client, use_point_cache=True)
        first = arena.run({"app.py": "v1"}, [spec("baseline")])

        # Changing seed content misses the Point cache, but reuses the base disk.
        second = make_arena(client, use_point_cache=True).run({"app.py": "v2"}, [spec("baseline")])
        assert second.point_cache_hit is False
        assert second.oci_disk_reused is True
        assert second.point_id != first.point_id

        # Changing cluster build invalidates the key.
        orig_version = client.cluster.version
        client.cluster.version = lambda: SimpleNamespace(build="fake-build-2")
        try:
            third = make_arena(client, use_point_cache=True).run({"app.py": "v1"}, [spec("baseline")])
        finally:
            client.cluster.version = orig_version
        assert third.point_cache_hit is False
        assert third.oci_disk_reused is True
        assert third.point_id not in (first.point_id, second.point_id)

    def test_point_key_depends_on_all_inputs(self) -> None:
        base = compute_point_key(
            image="py:3.12",
            seed_files={"a.py": "1", "b.py": "2"},
            setup_cmd=["pip", "install", "x"],
            cpus=1,
            memory_mib=512,
            warmup_recipe_version="v1",
            cluster_build="b1",
        )
        assert len(base) == 16
        assert base == compute_point_key(
            image="py:3.12",
            seed_files={"b.py": "2", "a.py": "1"},
            setup_cmd=["pip", "install", "x"],
            cpus=1,
            memory_mib=512,
            warmup_recipe_version="v1",
            cluster_build="b1",
        )
        for overrides in (
            {"image": "py:3.13"},
            {"seed_files": {"a.py": "1", "b.py": "3"}},
            {"setup_cmd": ["pip", "install", "y"]},
            {"cpus": 2},
            {"memory_mib": 256},
            {"warmup_recipe_version": "v2"},
            {"cluster_build": "b2"},
            {"driver_script": "#!/bin/sh\necho v2\n"},
        ):
            kwargs: dict[str, Any] = {
                "image": "py:3.12",
                "seed_files": {"a.py": "1", "b.py": "2"},
                "setup_cmd": ["pip", "install", "x"],
                "cpus": 1,
                "memory_mib": 512,
                "warmup_recipe_version": "v1",
                "cluster_build": "b1",
            }
            kwargs.update(overrides)
            assert compute_point_key(**kwargs) != base

    def test_failed_cached_point_is_skipped(self) -> None:
        client = FakeClient(scripted({"only": [5.0]}))
        key = compute_point_key(
            image=ArenaConfig().image,
            seed_files={"a.py": "1"},
            setup_cmd=None,
            cpus=1,
            memory_mib=512,
            warmup_recipe_version=engine.WARMUP_RECIPE_VERSION,
            cluster_build="fake-build-1",
        )
        client.points["pt-bad"] = FakePoint(
            "pt-bad", "m0", "bad",
            {LABEL_NAMESPACE: "virtax-perf-arena", LABEL_POINT_KEY: key},
            {}, set(), failed="disk vanished",
        )
        arena = make_arena(client, use_point_cache=True)
        report = arena.run({"a.py": "1"}, [spec("only")])
        assert report.point_cache_hit is False
        assert report.point_id != "pt-bad"

    def test_cleanup_preserves_cache_until_purge_cache(self) -> None:
        client = FakeClient()
        ns = {LABEL_NAMESPACE: "virtax-perf-arena"}
        client.points["pt-cached"] = FakePoint("pt-cached", "m0", "cached", {**ns, LABEL_POINT_KEY: "abcd"}, {}, set())
        client.points["pt-temp"] = FakePoint("pt-temp", "m0", "temp", dict(ns), {}, set())
        client.disks["d-base"] = FakeDisk("d-base", labels={**ns, LABEL_ROLE: ROLE_BASE_DISK})
        client.disks["d-legacy"] = FakeDisk("d-legacy", labels={**ns, LABEL_ROLE: ROLE_DISK})
        client.disks["d-other"] = FakeDisk("d-other", labels={**ns, LABEL_ROLE: "scratch"})

        arena = make_arena(client)
        kept = arena.cleanup()
        assert kept == {"machines_removed": 0, "points_removed": 1}
        assert set(client.points) == {"pt-cached"}
        assert set(client.disks) == {"d-base", "d-legacy", "d-other"}

        purged = arena.cleanup(purge_cache=True)
        assert purged == {"machines_removed": 0, "points_removed": 1, "disks_removed": 2}
        assert client.points == {}
        assert set(client.disks) == {"d-other"}


class TestBatchedBenchWarmupAndSlots:
    def test_batched_bench_records_exec_overhead_and_drops_warmups(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if unwrap_batched_cmd(argv) is not None:
                time.sleep(0.06)
                sep = f"\n{engine.BATCH_ITER_SENTINEL}\n"
                return 0, sep.join(["BENCH_MS=50.0", "BENCH_MS=10.0", "BENCH_MS=12.0", "BENCH_MS=11.0"]) + sep, ""
            return 0

        client = FakeClient(handler)
        arena = make_arena(client, warmup_runs=1, bench_runs=3, batch_bench=True, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("batched"))
        assert result.status == "pass"
        assert result.bench_stats is not None
        assert result.bench_stats.samples_ms == [10.0, 12.0, 11.0]
        assert result.exec_overhead_ms >= 0.0
        # Only one bench exec call occurred on the candidate machine.
        assert len(client.execs(result.machine_id)) == 2  # test + 1 batched bench

    def test_batched_bench_failure_and_wall_fallback(self) -> None:
        def failing(machine: FakeMachine, argv: list[str]) -> Any:
            if unwrap_batched_cmd(argv) is not None:
                return 7, "BENCH_MS=1.0\n", "boom"
            return 0

        client = FakeClient(failing)
        arena = make_arena(client, warmup_runs=1, bench_runs=2, batch_bench=True, single_exec=False)
        failed = arena.evaluate_candidate(golden(client, arena), spec("bad"))
        assert failed.status == "bench_failed"
        assert "batched bench exited with code 7" in failed.error
        assert "boom" in failed.stderr_tail

        def no_marker(machine: FakeMachine, argv: list[str]) -> Any:
            if unwrap_batched_cmd(argv) is not None:
                time.sleep(0.04)
                return 0, "done\n", ""
            return 0

        client2 = FakeClient(no_marker)
        events: list[dict] = []
        arena2 = make_arena(client2, events, warmup_runs=1, bench_runs=2, batch_bench=True, single_exec=False)
        walled = arena2.evaluate_candidate(golden(client2, arena2), spec("walled"))
        assert walled.status == "pass"
        assert walled.bench_stats is not None and len(walled.bench_stats.samples_ms) == 1
        assert {e["source"] for e in events if e["event"] == "bench_sample"} == {"wall"}

    def test_unbatched_bench_also_records_exec_overhead(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] == "run-bench":
                time.sleep(0.015)
                return bench_out(5.0)
            return 0

        client = FakeClient(handler)
        arena = make_arena(client, warmup_runs=1, bench_runs=2, batch_bench=False, single_exec=False)
        result = arena.evaluate_candidate(golden(client, arena), spec("seq"))
        assert result.status == "pass"
        assert result.exec_overhead_ms > 0.0
        assert len(client.execs(result.machine_id)) == 4

    def test_golden_warmup_runs_compileall_and_bench_non_fatally(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[:3] == ["python3", "-m", "compileall"]:
                return (127, "", "python3: not found")
            if argv[0] == "warm-bench":
                return (1, "", "non-fatal")
            return 0

        client = FakeClient(handler)
        events: list[dict] = []
        arena = make_arena(client, events, use_point_cache=False)
        arena.prepare_golden({"app.py": "x=1\n"}, warm_bench_cmd=["warm-bench"])
        warm_events = [e for e in events if e["event"] == "golden_warmed"]
        assert [(e["step"], e["ok"]) for e in warm_events] == [("compileall", False), ("bench", False)]

    def test_bench_slots_serializes_bench_while_forks_stay_parallel(self) -> None:
        guard = threading.Lock()
        active_bench = 0
        max_active_bench = 0
        tests_started = 0
        both_testing = threading.Event()

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            nonlocal active_bench, max_active_bench, tests_started
            if argv[0] == "run-tests":
                with guard:
                    tests_started += 1
                    if tests_started >= 2:
                        both_testing.set()
                both_testing.wait(timeout=1.0)
                return 0
            if unwrap_batched_cmd(argv) is not None:
                with guard:
                    active_bench += 1
                    max_active_bench = max(max_active_bench, active_bench)
                time.sleep(0.03)
                with guard:
                    active_bench -= 1
                return 0, "BENCH_MS=10.0\n", ""
            return 0

        client = FakeClient(handler)
        arena = make_arena(
            client,
            max_concurrency=3,
            bench_slots=1,
            warmup_runs=0,
            bench_runs=1,
            use_point_cache=False,
            single_exec=False,
        )
        report = arena.run({"app.py": "x"}, [spec("a"), spec("b"), spec("c")])
        assert all(r.status == "pass" for r in report.results)
        assert client.max_live_forks >= 2
        assert max_active_bench == 1

    def test_noise_floor_pct_controls_verdict(self) -> None:
        client = FakeClient(scripted({"baseline": [100.0], "slightly-faster": [97.0]}))
        strict = make_arena(client, noise_floor_pct=1.5, use_point_cache=False).run(
            {"a.py": "1"}, [spec("baseline"), spec("slightly-faster")]
        )
        wider = make_arena(client, noise_floor_pct=5.0, use_point_cache=False).run(
            {"a.py": "1"}, [spec("baseline"), spec("slightly-faster")]
        )
        assert strict.results[1].verdict == "win"
        assert wider.results[1].verdict == "neutral"


# ------------------------------------------------------- v0.3 speedups


class TestSingleExecDriver:
    @staticmethod
    def _run_real_driver(tmp_path: Path, cmd: list[str], *, path_override: str | None = None) -> subprocess.CompletedProcess[str]:
        driver = tmp_path / "_arena_driver.sh"
        driver.write_text(engine._ARENA_DRIVER_SCRIPT, encoding="utf-8")
        run_cmd = ["/bin/sh" if i == 0 and part == "sh" else (str(driver) if part == DRIVER_SCRIPT_PATH else part) for i, part in enumerate(cmd)]
        env = dict(os.environ)
        env.pop("PYTHONHASHSEED", None)
        env.pop("MALLOC_ARENA_MAX", None)
        if path_override is not None:
            env["PATH"] = path_override
        return subprocess.run(run_cmd, cwd=tmp_path, capture_output=True, text=True, env=env, check=False)

    def test_real_driver_applies_tests_benches_and_exports_env(self, tmp_path: Path) -> None:
        (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
        (tmp_path / engine.PATCH_FILE).write_text(diff, encoding="utf-8")
        bench_py = (
            "import os, app; assert app.VALUE == 2; "
            "print('ENV=' + os.environ['PYTHONHASHSEED'] + ':' + os.environ['MALLOC_ARENA_MAX']); "
            "print('RESULT_CHECKSUM=abc123'); print('BENCH_MS=11.5')"
        )
        test_py = "import app; assert app.VALUE == 2; print('BENCH_MS=999.0')"
        cmd = engine.build_single_exec_cmd(
            patch_file=engine.PATCH_FILE,
            setup_cmd=["true"],
            test_cmd=[sys.executable, "-c", test_py],
            bench_cmd=[sys.executable, "-c", bench_py],
            total_bench_runs=2,
        )
        done = self._run_real_driver(tmp_path, cmd)
        assert done.returncode == 0, done.stderr
        parsed = engine.parse_driver_output(done.stdout)
        assert parsed.apply_ok is True
        assert parsed.test_seen is True and parsed.test_ok is True and parsed.test_exit_code == 0
        assert parsed.has_stage_ms is True
        assert "ENV=0:1" in parsed.bench_output
        assert "RESULT_CHECKSUM=abc123" in parsed.bench_output
        assert engine.parse_batched_bench_ms(parsed.bench_output, 2) == [11.5, 11.5]

    def test_real_driver_falls_back_to_embedded_python_without_patch_binary(self, tmp_path: Path) -> None:
        (tmp_path / "app.py").write_text("X = 10\n", encoding="utf-8")
        (tmp_path / engine.PATCH_FILE).write_text(
            "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-X = 10\n+X = 20\n",
            encoding="utf-8",
        )
        bin_dir = tmp_path / "minimal_bin"
        bin_dir.mkdir()
        (bin_dir / "python3").symlink_to(sys.executable)
        cmd = engine.build_single_exec_cmd(
            patch_file=engine.PATCH_FILE,
            test_cmd=["python3", "-c", "import app; assert app.X == 20"],
        )
        done = self._run_real_driver(tmp_path, cmd, path_override=str(bin_dir))
        assert done.returncode == 0, done.stderr
        assert (tmp_path / "app.py").read_text() == "X = 20\n"
        parsed = engine.parse_driver_output(done.stdout)
        assert parsed.apply_ok is True and parsed.test_ok is True

    def test_real_driver_stops_on_apply_setup_test_and_bench_failures(self, tmp_path: Path) -> None:
        (tmp_path / "app.py").write_text("A = 1\n", encoding="utf-8")
        (tmp_path / engine.PATCH_FILE).write_text(
            "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-WRONG\n+RIGHT\n",
            encoding="utf-8",
        )
        bad_patch = self._run_real_driver(
            tmp_path,
            engine.build_single_exec_cmd(
                patch_file=engine.PATCH_FILE,
                test_cmd=["python3", "-c", "print('SHOULD_NOT_RUN')"],
            ),
        )
        assert bad_patch.returncode != 0
        assert "SHOULD_NOT_RUN" not in bad_patch.stdout
        assert engine.parse_driver_output(bad_patch.stdout).apply_ok is False

        bad_setup = self._run_real_driver(
            tmp_path,
            engine.build_single_exec_cmd(
                setup_cmd=[sys.executable, "-c", "import sys; sys.exit(4)"],
                test_cmd=["echo", "NEVER"],
            ),
        )
        assert bad_setup.returncode == 4
        assert "NEVER" not in bad_setup.stdout
        assert engine.parse_driver_output(bad_setup.stdout).apply_fail_reason == "setup:4"

        bad_test = self._run_real_driver(
            tmp_path,
            engine.build_single_exec_cmd(
                test_cmd=[sys.executable, "-c", "import sys; print('fail-detail'); sys.exit(3)"],
                bench_cmd=["echo", "BENCH_MS=1.0"],
                total_bench_runs=2,
            ),
        )
        assert bad_test.returncode == 3
        assert "BENCH_MS=1.0" not in bad_test.stdout
        parsed_test = engine.parse_driver_output(bad_test.stdout)
        assert parsed_test.test_seen is True and parsed_test.test_ok is False and parsed_test.test_exit_code == 3

        bad_bench = self._run_real_driver(
            tmp_path,
            engine.build_single_exec_cmd(
                bench_cmd=[
                    sys.executable,
                    "-c",
                    "import pathlib, sys; p = pathlib.Path('cnt'); n = int(p.read_text()) if p.exists() else 0; "
                    "p.write_text(str(n+1)); print('BENCH_MS=5.0') if n == 0 else sys.exit(7)",
                ],
                total_bench_runs=2,
            ),
        )
        assert bad_bench.returncode == 7
        parsed_bench = engine.parse_driver_output(bad_bench.stdout)
        assert parsed_bench.bench_fail_iter == 2 and parsed_bench.bench_fail_code == 7

    def test_single_exec_passes_env_and_preserves_patch_and_bench_failures(self) -> None:
        client = FakeClient(scripted({"ok": [50.0, 10.0, 12.0]}))
        arena = make_arena(client, warmup_runs=1, bench_runs=2, single_exec=True)
        res = arena.evaluate_candidate(
            golden(client, arena),
            spec("ok", patch_diff="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b\n"),
        )
        assert res.status == "pass"
        assert res.bench_stats is not None and res.bench_stats.samples_ms == [10.0, 12.0]
        exec_calls = [(a, k) for a, k in client.calls_named("inside.exec") if a[0] == res.machine_id]
        assert len(exec_calls) == 1
        assert BENCH_ENV.items() <= exec_calls[0][1]["env"].items()
        assert exec_calls[0][1]["env"]["ARENA_STAGE_TIMEOUT"] == "120"
        assert res.apply_ms >= 1.0 and res.test_ms == 2.0

        def failing_patch(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[0] == "sh" and argv[1] == DRIVER_SCRIPT_PATH:
                return 1, f"Hunk #1 FAILED\n{APPLY_MARKER_FAIL} 1\n{STAGE_MS_MARKER} apply=5 test=0 bench=0\n", ""
            return 0

        client2 = FakeClient(failing_patch)
        arena2 = make_arena(client2, single_exec=True)
        res2 = arena2.evaluate_candidate(golden(client2, arena2), spec("bad", patch_diff="diff"))
        assert res2.status == "apply_failed"
        assert res2.error == "patch exited with code 1"
        assert res2.stdout_tail == "Hunk #1 FAILED"


class PremakeFakeClient(FakeClient):
    """FakeClient matching Virtax 0.1.21 ``image.point(..., disk=...)`` and ``point.ready().disks``."""

    def __init__(self, handler: ExecHandler | None = None) -> None:
        super().__init__(handler)
        self.image = SimpleNamespace(oci=self._image_oci, point=self._image_point_with_disk)

    def _capture(self, machine: Any, **kwargs: Any) -> Any:
        pt = super()._capture(machine, **kwargs)
        boot_disk_id = self._next("boot")
        self.disks[boot_disk_id] = FakeDisk(id=boot_disk_id, frozen=True)
        pt.disks = (SimpleNamespace(name="boot", disk=boot_disk_id),)  # type: ignore[attr-defined]
        return pt

    def _point_remove(self, point: Any) -> str:
        point_id = point if isinstance(point, str) else point.id
        with self.lock:
            pt = self.points.get(point_id)
            frozen_disks = [d.disk for d in getattr(pt, "disks", ())] if pt is not None else []
        removed = super()._point_remove(point)
        with self.lock:
            for disk_id in frozen_disks:
                self.disks.pop(disk_id, None)
        return removed

    def _image_point_with_disk(self, point: Any, *, disk: Any = None) -> virtax.FromPoint:
        point_id = point if isinstance(point, str) else point.id
        self._record("image.point", point_id, disk=disk)
        disk_id = disk if disk is not None else self._next("disk")
        return virtax.FromPoint(point=point_id, disk=str(disk_id))

    def _create(self, start: Any, **kwargs: Any) -> Any:
        if isinstance(start, virtax.FromPoint):
            self._record("machine.create", start, **kwargs)
            machine = FakeMachine(
                id=self._next("m"),
                name=kwargs.get("name"),
                labels=dict(kwargs.get("labels") or {}),
                disk=str(start.disk),
            )
            with self.lock:
                point = self.points[str(start.point)]
                machine.files = dict(point.files)
                machine.dirs = set(point.dirs)
                machine.from_point = point.id
                machine.shape = point.shape
                self.machines[machine.id] = machine
                live_forks = sum(1 for one in self.machines.values() if one.from_point is not None)
                self.max_live_forks = max(self.max_live_forks, live_forks)
            return SimpleNamespace(machine=machine)
        return super()._create(start, **kwargs)


class TestPremakeForkDisks:
    def test_premade_disks_bypass_image_point_and_leave_no_leaks(self) -> None:
        client = PremakeFakeClient(scripted({"baseline": [100.0], "fast": [50.0]}))
        events: list[dict] = []
        arena = make_arena(client, events, premake_disks=True, use_point_cache=False, warmup_runs=0, bench_runs=1)
        report = arena.run({"app.py": "x"}, [spec("baseline"), spec("fast")])
        assert [r.verdict for r in report.results] == ["baseline", "win"]
        assert client.calls_named("image.point") == []
        assert any(e["event"] == "fork_disks_premaked" and e["count"] == 2 for e in events)
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_premake_disabled_uses_image_point(self) -> None:
        client = PremakeFakeClient(scripted({"baseline": [100.0]}))
        arena = make_arena(client, premake_disks=False, use_point_cache=False, warmup_runs=0, bench_runs=1)
        report = arena.run({"app.py": "x"}, [spec("baseline")])
        assert report.results[0].status == "pass"
        assert len(client.calls_named("image.point")) == 1
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_premake_cleans_up_unused_disks_on_exception(self) -> None:
        client = PremakeFakeClient(scripted({"a": [10.0], "b": [10.0]}))
        arena = make_arena(client, premake_disks=True, use_point_cache=False)

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("interrupted mid-run")

        arena._evaluate = boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="interrupted mid-run"):
            arena.run({"app.py": "x"}, [spec("a"), spec("b")])
        non_base = [
            d.id for d in client.disks.values()
            if d.labels.get(LABEL_ROLE) != ROLE_BASE_DISK and not d.frozen
        ]
        assert non_base == []

    def test_premake_failure_cleans_partial_copies_and_falls_back(self) -> None:
        client = PremakeFakeClient(scripted({"a": [10.0], "b": [10.0]}))
        real_copy = client.disk.copy
        count = {"n": 0}

        def flaky_copy(disk_id: Any, **kwargs: Any) -> Any:
            count["n"] += 1
            # Copy #1 is the golden copy; copy #2 succeeds; copy #3 fails.
            if count["n"] == 3:
                raise RuntimeError("pool busy")
            return real_copy(disk_id, **kwargs)

        client.disk.copy = flaky_copy
        events: list[dict] = []
        arena = make_arena(client, events, premake_disks=True, use_point_cache=False, warmup_runs=0, bench_runs=1)
        report = arena.run({"app.py": "x"}, [spec("a"), spec("b")])
        assert all(r.status == "pass" for r in report.results)
        assert any(e["event"] == "premake_disks_skipped" for e in events)
        assert len(client.calls_named("image.point")) == 2
        non_base = [
            d.id for d in client.disks.values()
            if d.labels.get(LABEL_ROLE) != ROLE_BASE_DISK and not d.frozen
        ]
        assert non_base == []


class TestPinWait:
    def test_polls_until_pin_is_whole(self) -> None:
        client = FakeClient()
        ready_calls = {"n": 0}
        real_pin = client.point.pin
        real_ready = client.point.ready

        def slow_pin(point_id: Any) -> Any:
            pt = real_pin(point_id)
            pt.pinned = SimpleNamespace(on=(), workers=2, waiting="fetching")
            return pt

        def polling_ready(point_id: Any) -> Any:
            ready_calls["n"] += 1
            pt = real_ready(point_id)
            if ready_calls["n"] >= 2:
                pt.pinned = SimpleNamespace(on=("w1", "w2"), workers=2, waiting=None)
            return pt

        client.point.pin = slow_pin
        client.point.ready = polling_ready
        events: list[dict] = []
        arena = make_arena(client, events, use_point_cache=False)
        arena.prepare_golden({"app.py": "x"})
        waited = [e for e in events if e["event"] == "point_pin_waited"]
        assert len(waited) == 1 and waited[0]["ok"] is True and waited[0]["on"] == 2

    def test_pin_wait_timeout_is_non_fatal(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        pt = SimpleNamespace(pinned=SimpleNamespace(on=(), workers=2, waiting="slow disk"))
        client.points["pt-1"] = FakePoint("pt-1", "m0", "p", {}, {}, set())
        client.points["pt-1"].pinned = pt.pinned
        ok = arena._wait_for_point_pin(
            client,  # type: ignore[arg-type]
            "pt-1",
            pt,
            timeout_sec=0.01,
            poll_interval_sec=0.002,
        )
        assert ok is False


class TestInterleavedAB:
    def test_alternates_baseline_and_candidate_samples_inside_bench_slot(self) -> None:
        order: list[str] = []
        guard = threading.Lock()
        active_bench = 0
        max_active_bench = 0

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            nonlocal active_bench, max_active_bench
            cand = machine.labels.get(LABEL_CANDIDATE, "")
            if argv[0] == "sh" and argv[1] == DRIVER_SCRIPT_PATH:
                if cand == "broken":
                    return 1, f"\n{APPLY_MARKER_OK}\nfail\n{TEST_MARKER_FAIL} 1\n{STAGE_MS_MARKER} apply=1 test=1 bench=0\n", ""
                return 0, f"\n{APPLY_MARKER_OK}\n\n{TEST_MARKER_OK} 0\n{STAGE_MS_MARKER} apply=1 test=1 bench=0\n", ""
            if argv[0] == "run-bench":
                if not cand:
                    return 0, "BENCH_MS=100.0\n", ""
                with guard:
                    active_bench += 1
                    max_active_bench = max(max_active_bench, active_bench)
                    order.append(cand)
                time.sleep(0.005)
                with guard:
                    active_bench -= 1
                ms = 100.0 if cand == "baseline" else 50.0
                return 0, f"BENCH_MS={ms}\n", ""
            return 0

        client = FakeClient(handler)
        arena = make_arena(
            client,
            interleave_ab=True,
            max_concurrency=3,
            bench_slots=1,
            warmup_runs=1,
            bench_runs=3,
            use_point_cache=False,
        )
        report = arena.run({"app.py": "x"}, [spec("fast"), spec("broken"), spec("baseline")])
        by_name = {r.name: r for r in report.results}
        assert [r.name for r in report.results] == ["fast", "broken", "baseline"]
        assert by_name["baseline"].verdict == "baseline"
        assert by_name["fast"].verdict == "win"
        assert by_name["broken"].status == "test_failed"
        assert order == ["baseline", "fast", "baseline", "fast", "fast", "baseline", "baseline", "fast"]
        assert max_active_bench == 1
        assert_no_leaks(client, arena, ignore_base_disks=True)


class TestDeferredTeardownAndTimeouts:
    def test_deferred_teardown_waits_until_all_benches_finish_then_destroys_in_parallel(self) -> None:
        timeline: list[tuple[str, str]] = []
        guard = threading.Lock()
        active_removes = 0
        max_active_removes = 0

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            cand = machine.labels.get(LABEL_CANDIDATE, "")
            if cand and argv[0] == "sh" and argv[1] == DRIVER_SCRIPT_PATH:
                with guard:
                    timeline.append(("bench", cand))
                return 0, f"\n{APPLY_MARKER_OK}\n\n{TEST_MARKER_OK} 0\nBENCH_MS=10.0\n{engine.BATCH_ITER_SENTINEL}\n{STAGE_MS_MARKER} apply=1 test=1 bench=10\n", ""
            return 0, "BENCH_MS=10.0\n", ""

        client = FakeClient(handler)
        orig_remove = client.machine.remove

        def tracked_remove(machine_id: str, **kwargs: Any) -> Any:
            nonlocal active_removes, max_active_removes
            machine = client.machines.get(machine_id)
            cand = machine.labels.get(LABEL_CANDIDATE, "") if machine is not None else ""
            if cand:
                with guard:
                    timeline.append(("remove", cand))
                    active_removes += 1
                    max_active_removes = max(max_active_removes, active_removes)
                time.sleep(0.03)
                with guard:
                    active_removes -= 1
            return orig_remove(machine_id, **kwargs)

        client.machine.remove = tracked_remove
        events: list[dict] = []
        arena = PatchArena(
            client,  # type: ignore[arg-type]
            ArenaConfig(max_concurrency=1, warmup_runs=0, bench_runs=1, use_point_cache=False),
            on_event=events.append,
            defer_teardown=True,
        )
        report = arena.run({"app.py": "x"}, [spec("baseline"), spec("c1"), spec("c2")])
        assert all(r.status == "pass" for r in report.results)
        last_bench = max(i for i, (kind, _) in enumerate(timeline) if kind == "bench")
        first_remove = min(i for i, (kind, _) in enumerate(timeline) if kind == "remove")
        assert first_remove > last_bench
        assert max_active_removes >= 2
        assert any(e["event"] == "teardown_deferred_started" and e["count"] == 3 for e in events)
        assert any(e["event"] == "teardown_deferred_finished" and e["failed"] == 0 for e in events)
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_deferred_teardown_cleans_up_on_exception_and_early_interleaved_failure(self) -> None:
        client = FakeClient(scripted({"baseline": [10.0], "bad": [10.0], "good": [5.0]}, failing_tests={"bad"}))
        timeline: list[tuple[str, str]] = []
        orig_remove = client.machine.remove

        def tracked_remove(machine_id: str, **kwargs: Any) -> Any:
            machine = client.machines.get(machine_id)
            cand = machine.labels.get(LABEL_CANDIDATE, "") if machine is not None else ""
            if cand:
                timeline.append(("remove", cand))
            return orig_remove(machine_id, **kwargs)

        orig_exec = client.inside.exec

        def tracked_exec(machine_id: str, cmd: Any, **kwargs: Any) -> Any:
            machine = client.machines.get(machine_id)
            cand = machine.labels.get(LABEL_CANDIDATE, "") if machine is not None else ""
            if cand and list(cmd)[0] == "run-bench":
                timeline.append(("bench", cand))
            return orig_exec(machine_id, cmd, **kwargs)

        client.machine.remove = tracked_remove
        client.inside.exec = tracked_exec
        arena = PatchArena(
            client,  # type: ignore[arg-type]
            ArenaConfig(interleave_ab=True, max_concurrency=3, warmup_runs=0, bench_runs=2, use_point_cache=False),
            defer_teardown=True,
        )
        report = arena.run({"app.py": "x"}, [spec("baseline"), spec("bad"), spec("good")])
        assert {r.name: r.status for r in report.results}["bad"] == "test_failed"
        last_bench = max(i for i, (kind, _) in enumerate(timeline) if kind == "bench")
        first_remove = min(i for i, (kind, _) in enumerate(timeline) if kind == "remove")
        assert first_remove > last_bench
        assert_no_leaks(client, arena, ignore_base_disks=True)

        # Exception during candidate phase still destroys deferred forks.
        client2 = FakeClient(scripted({"a": [10.0], "b": [10.0]}))
        arena2 = PatchArena(
            client2,  # type: ignore[arg-type]
            ArenaConfig(max_concurrency=1, warmup_runs=0, bench_runs=1, use_point_cache=False),
            defer_teardown=True,
        )
        orig_eval = arena2._evaluate
        calls = {"n": 0}

        def failing_second(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt("stop")
            return orig_eval(*args, **kwargs)

        arena2._evaluate = failing_second  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            arena2.run({"app.py": "x"}, [spec("a"), spec("b")])
        assert_no_leaks(client2, arena2, ignore_base_disks=True)

    def test_parallel_and_interleaved_future_timeout_raise_without_hanging(self, monkeypatch: pytest.MonkeyPatch) -> None:
        release = threading.Event()
        client = FakeClient(scripted({"a": [10.0], "b": [10.0]}))
        arena = PatchArena(
            client,  # type: ignore[arg-type]
            ArenaConfig(max_concurrency=2, warmup_runs=0, bench_runs=1, use_point_cache=False),
        )
        monkeypatch.setattr(arena, "_future_timeout_sec", lambda: 0.05)

        def stall(*args: Any, **kwargs: Any) -> Any:
            release.wait(2.0)
            return spec("a")

        arena._evaluate = stall  # type: ignore[method-assign]
        started = time.monotonic()
        with pytest.raises(ArenaError, match="timed out"):
            arena.run({"app.py": "x"}, [spec("a"), spec("b")])
        assert time.monotonic() - started < 1.0
        release.set()
        assert_no_leaks(client, arena, ignore_base_disks=True)

        # Interleaved setup timeout.
        release2 = threading.Event()
        client2 = FakeClient(scripted({"a": [10.0], "b": [10.0]}))
        arena2 = PatchArena(
            client2,  # type: ignore[arg-type]
            ArenaConfig(interleave_ab=True, max_concurrency=2, warmup_runs=0, bench_runs=1, use_point_cache=False),
        )
        monkeypatch.setattr(arena2, "_future_timeout_sec", lambda: 0.05)

        def stall_driver(*args: Any, **kwargs: Any) -> Any:
            release2.wait(2.0)
            return False, None

        arena2._run_driver_single_exec = stall_driver  # type: ignore[method-assign]
        started2 = time.monotonic()
        with pytest.raises(ArenaError, match="timed out"):
            arena2.run({"app.py": "x"}, [spec("a"), spec("b")])
        assert time.monotonic() - started2 < 1.0
        release2.set()
        assert_no_leaks(client2, arena2, ignore_base_disks=True)

    def test_real_driver_enforces_stage_timeout(self, tmp_path: Path) -> None:
        if shutil.which("timeout") is None:
            pytest.skip("timeout binary not available")
        driver = tmp_path / "_arena_driver.sh"
        driver.write_text(engine._ARENA_DRIVER_SCRIPT, encoding="utf-8")
        env = {**os.environ, **BENCH_ENV, "ARENA_STAGE_TIMEOUT": "1"}
        cmd = engine.build_single_exec_cmd(
            test_cmd=[sys.executable, "-c", "import time; time.sleep(5)"],
            bench_cmd=["echo", "BENCH_MS=1.0"],
            total_bench_runs=1,
        )
        run_cmd = ["/bin/sh", str(driver), *cmd[2:]]
        started = time.monotonic()
        done = subprocess.run(run_cmd, cwd=tmp_path, capture_output=True, text=True, env=env, check=False)
        elapsed = time.monotonic() - started
        assert done.returncode == 124
        assert elapsed < 3.5
        parsed = engine.parse_driver_output(done.stdout)
        assert parsed.test_seen is True and parsed.test_ok is False and parsed.test_exit_code == 124
        assert "BENCH_MS=1.0" not in done.stdout

    def test_driver_script_runs_setup_through_run_stage(self) -> None:
        assert 'if [ -n "$_vx_setup_sh" ]; then\n    _vx_run_stage "$_vx_setup_sh"' in engine._ARENA_DRIVER_SCRIPT

    def test_single_exec_exit_zero_without_markers_fails_loudly(self) -> None:
        def no_marker_handler(machine: FakeMachine, argv: list[str]) -> Any:
            if any("_arena_driver.sh" in str(a) for a in argv):
                return 0, "hello without markers\n", ""
            return 0, "", ""

        client = FakeClient(no_marker_handler)
        arena = PatchArena(
            client,  # type: ignore[arg-type]
            ArenaConfig(single_exec=True, batch_bench=True, warmup_runs=0, bench_runs=1, use_point_cache=False),
        )
        report = arena.run({"app.py": "x = 1\n"}, [spec("baseline")])
        res = report.results[0]
        assert res.status == "error"
        assert res.verdict == "failed"
        assert res.error is not None and "without markers" in res.error
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_partial_batched_samples_strip_warmups_and_fail_if_incomplete(self) -> None:
        client = FakeClient(scripted({"baseline": [10.0]}))
        arena = PatchArena(client, ArenaConfig(warmup_runs=2, bench_runs=3, use_point_cache=False))  # type: ignore[arg-type]
        events: list[dict[str, Any]] = []
        arena.on_event = events.append
        cand = spec("baseline")

        # 3 reported with 2 warmups -> drop first 2 warmups, keep only measured [12.0].
        sep = f"\n{engine.BATCH_ITER_SENTINEL}\n"
        samples, overhead = arena._record_batched_samples(
            cand, sep.join(["BENCH_MS=99.0", "BENCH_MS=88.0", "BENCH_MS=12.0"]) + sep, 150.0, warmups=2, total=5
        )
        assert samples == [12.0]
        assert overhead == 0.0
        bench_events = [e for e in events if e["event"] == "bench_sample"]
        assert [e["warmup"] for e in bench_events] == [True, True, False]

        # 2 reported with 2 warmups -> incomplete, returns empty samples.
        events.clear()
        samples_inc, _ = arena._record_batched_samples(
            cand, sep.join(["BENCH_MS=99.0", "BENCH_MS=88.0"]) + sep, 150.0, warmups=2, total=5
        )
        assert samples_inc == []
        assert all(e["warmup"] is True for e in events if e["event"] == "bench_sample")

    def test_premake_fork_disks_removes_late_copy_after_abort(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = PremakeFakeClient(scripted({"a": [10.0]}))
        arena = PatchArena(client, ArenaConfig(exec_timeout_sec=1.0, use_point_cache=False))  # type: ignore[arg-type]
        _gid, point_id, _boot_ms, _cap_ms = arena.prepare_golden({"app.py": "x = 1\n"})
        late_started = threading.Event()
        release_late = threading.Event()
        late_disk_id = "late-disk-99"
        removed: list[str] = []
        real_remove = arena._remove_disk

        def spy_remove(c: Any, did: str) -> bool:
            removed.append(did)
            return real_remove(c, did)

        monkeypatch.setattr(arena, "_remove_disk", spy_remove)

        def flaky_copy(c: Any, boot_id: str, labels: Any) -> Any:
            if not late_started.is_set():
                late_started.set()
                release_late.wait(2.0)
                return SimpleNamespace(id=late_disk_id, failed=None)
            raise RuntimeError("copy boom")

        monkeypatch.setattr(arena, "_copy_disk", flaky_copy)
        # Ensure first worker enters wait before second fails and aborts.
        disks = arena._premake_fork_disks(client, point_id, 2)  # type: ignore[arg-type]
        assert disks == []
        release_late.set()
        deadline = time.monotonic() + 2.0
        while late_disk_id not in removed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert late_disk_id in removed
        arena._teardown()
        assert_no_leaks(client, arena, ignore_base_disks=True)

    def test_interleaved_timeout_destroys_late_worker_without_mutating_alive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = FakeClient(scripted({"a": [10.0], "b": [10.0]}))
        arena = PatchArena(
            client,  # type: ignore[arg-type]
            ArenaConfig(interleave_ab=True, max_concurrency=2, warmup_runs=0, bench_runs=1, use_point_cache=False),
        )
        monkeypatch.setattr(arena, "_future_timeout_sec", lambda: 0.05)
        release = threading.Event()
        late_done = threading.Event()

        def slow_driver(*args: Any, **kwargs: Any) -> Any:
            release.wait(2.0)
            late_done.set()
            return True, None

        arena._run_driver_single_exec = slow_driver  # type: ignore[method-assign]
        with pytest.raises(ArenaError, match="timed out"):
            arena.run({"app.py": "x"}, [spec("a"), spec("b")])
        release.set()
        assert late_done.wait(2.0)
        deadline = time.monotonic() + 2.0
        while client.machines and time.monotonic() < deadline:
            time.sleep(0.01)
        assert_no_leaks(client, arena, ignore_base_disks=True)


# ------------------------------------------------------------------- result checksums


class TestChecksumSurvivesTruncation:
    def test_short_output_is_unchanged(self) -> None:
        assert engine._tail_keeping_checksum("RESULT_CHECKSUM=aa\nok\n") == "RESULT_CHECKSUM=aa\nok\n"

    def test_checksum_before_long_output_is_kept_within_the_limit(self) -> None:
        kept = engine._tail_keeping_checksum("RESULT_CHECKSUM=aa\n" + "x" * 500, limit=100)
        assert kept.startswith("RESULT_CHECKSUM=aa\n") and len(kept) == 100

    def test_checksum_at_the_cut_is_kept(self) -> None:
        text = "RESULT_CHECKSUM=aa\n" + "x" * 50 + "\nRESULT_CHECKSUM=bb\n"
        text += "y" * (100 - len("RESULT_CHECKSUM=bb\n"))
        kept = engine._tail_keeping_checksum(text, limit=100)
        assert "RESULT_CHECKSUM=aa" in kept and "RESULT_CHECKSUM=bb" in kept

    def test_earlier_runs_stay_visible(self) -> None:
        seen: set[str] = set()
        engine._tail_keeping_checksum("RESULT_CHECKSUM=aa\n", seen)
        kept = engine._tail_keeping_checksum("RESULT_CHECKSUM=bb\n", seen)
        assert "RESULT_CHECKSUM=aa" in kept and "RESULT_CHECKSUM=bb" in kept

    @pytest.mark.parametrize(
        "config",
        [{}, {"single_exec": False}, {"single_exec": False, "batch_bench": False}, {"interleave_ab": True}],
        ids=["single-exec", "batched", "unbatched", "interleaved"],
    )
    def test_every_bench_path_keeps_it(self, config: dict[str, Any]) -> None:
        inner = scripted({"baseline": [10.0]})
        noisy = "RESULT_CHECKSUM=aa\n" + "x" * (2 * engine.TAIL_CHARS) + "\nBENCH_MS=10.0\n"

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            outcome = inner(machine, argv)
            if isinstance(outcome, tuple):
                return outcome[0], outcome[1].replace("BENCH_MS=10.0\n", noisy), outcome[2]
            return outcome

        report = make_arena(FakeClient(handler), **config).run({"a": "1"}, [spec("baseline")])
        assert report.results[0].status == "pass"
        assert "RESULT_CHECKSUM=aa" in report.results[0].stdout_tail


# ------------------------------------------------------------------- points and timeouts


class TestPointChecks:
    def test_cached_point_in_doubt_is_not_reused(self) -> None:
        client = FakeClient()
        first = golden(client, make_arena(client))
        assert golden(client, make_arena(client)) == first
        client.points[first].doubtful = "worker lost"  # type: ignore[attr-defined]
        assert golden(client, make_arena(client)) != first

    def test_cached_point_without_boot_disk_is_not_reused(self) -> None:
        client = FakeClient()
        first = golden(client, make_arena(client))
        client.points[first].disks = []  # type: ignore[attr-defined]
        assert golden(client, make_arena(client)) != first

    def test_finished_points_are_tried_before_one_still_being_captured(self) -> None:
        client = FakeClient()
        arena = make_arena(client)
        first = golden(client, arena)
        ready = client.points.pop(first)
        pending = FakePoint("pt-pending", ready.of, None, dict(ready.labels), {}, set())
        pending.ready = False  # type: ignore[attr-defined]
        client.points = {pending.id: pending, first: ready}
        client.calls.clear()
        assert golden(client, make_arena(client)) == first
        assert pending.id not in [args[0] for args, _ in client.calls_named("point.ready")]

    def test_failed_capture_sweeps_only_its_own_point(self) -> None:
        client = FakeClient()
        arena = make_arena(client, use_point_cache=False)
        mine = {LABEL_ID: arena.arena_id}
        client.points["pt-own"] = FakePoint("pt-own", "golden-1", None, mine, {}, set())
        client.points["pt-other"] = FakePoint("pt-other", "golden-2", None, mine, {}, set())
        arena._sweep_points(client, "golden-1")  # type: ignore[arg-type]
        assert client.removed_points == ["pt-own"]

    def test_key_covers_the_keep_alive_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def key() -> str:
            return compute_point_key(image="img", seed_files={"a": b"1"}, setup_cmd=None, workdir="/w", cpus=1, memory_mib=512)

        before = key()
        monkeypatch.setattr(engine, "GOLDEN_ARGS", ("7200",))
        assert key() != before


class TestSlowWorkers:
    def test_busy_worker_keeps_its_client_until_it_is_done(self) -> None:
        made: list[FakeClient] = []

        def factory() -> FakeClient:
            made.append(FakeClient())
            return made[-1]

        arena = PatchArena(FakeClient(), ArenaConfig(), client_factory=factory)  # type: ignore[arg-type]
        opened, release = threading.Event(), threading.Event()

        def work() -> None:
            with arena._worker():
                arena._client()
                opened.set()
                release.wait(5.0)

        thread = threading.Thread(target=work)
        thread.start()
        assert opened.wait(5.0)
        arena._close_thread_clients()
        still_open = not made[0].closed
        release.set()
        thread.join(5.0)
        assert still_open and made[0].closed

    @pytest.mark.parametrize("single_exec", [True, False])
    def test_queued_benchmark_does_not_start_after_timeout(self, single_exec: bool) -> None:
        serve = scripted({"a": [5.0]})
        benched: list[list[str]] = []

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if machine.labels.get(LABEL_CANDIDATE) and "run-bench" in " ".join(argv):
                benched.append(argv)
            return serve(machine, argv)

        client = FakeClient(handler)
        events: list[dict] = []
        arena = make_arena(client, events, single_exec=single_exec)
        point_id = golden(client, arena)
        cancel = threading.Event()
        results: list[Any] = []
        arena._bench_semaphore.acquire()
        worker = threading.Thread(
            target=lambda: results.append(arena._evaluate(point_id, spec("a"), "0-a", cancel_event=cancel))
        )
        worker.start()
        deadline = time.monotonic() + 10.0
        while not any(one["event"] == "candidate_forked" for one in events) and time.monotonic() < deadline:
            time.sleep(0.005)
        cancel.set()
        arena._bench_semaphore.release()
        worker.join(timeout=10.0)
        assert results[0].error == "cancelled after evaluation timeout"
        assert benched == []

    def test_timeout_waits_briefly_for_workers_to_clean_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = FakeClient(scripted({"a": [10.0]}))
        arena = make_arena(client, use_point_cache=False)
        monkeypatch.setattr(arena, "_future_timeout_sec", lambda: 2.0)
        finished = threading.Event()

        def slow(*args: Any, **kwargs: Any) -> None:
            time.sleep(2.2)
            finished.set()

        arena._evaluate = slow  # type: ignore[assignment, method-assign]
        with pytest.raises(ArenaError, match="timed out"):
            arena.run({"app.py": "x"}, [spec("a")])
        assert finished.is_set()
