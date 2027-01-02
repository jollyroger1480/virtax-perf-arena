"""FastAPI dashboard server: JSON endpoints, demo trigger and an SSE stream."""
from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import ipaddress
import json
import logging
import os
import threading
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from virtax_arena import __version__
from virtax_arena.models import ArenaConfig, PatchSpec
from virtax_arena.telemetry import ARENA_RESULT_FILE, ClusterTelemetry, to_jsonable, write_json

log = logging.getLogger(__name__)

INDEX_HTML = Path(__file__).parent / "static" / "index.html"
CANARY_RESULT_FILE = "latest_canary.json"
GATE_RESULT_FILE = "latest_gate.json"
VIRTAX_BENCH_RESULT_FILE = "latest_virtax_bench.json"
KEEPALIVE_SEC = 15.0
STREAM_QUEUE_SIZE = 512
STREAM_BACKLOG_EVENTS = 100
MAX_REQUEST_BODY_BYTES = 1024 * 1024


BROWSE_MAX_ENTRIES = 250


def _detect_project_profile(directory: Path) -> dict[str, Any] | None:
    """Detect common repo/project tooling in `directory` to suggest gate commands."""
    try:
        names = {entry.name for entry in os.scandir(directory)}
    except OSError:
        return None

    patch_dir = str(directory / "patches") if "patches" in names and (directory / "patches").is_dir() else None
    spec_file = str(directory / "arena.toml") if "arena.toml" in names and (directory / "arena.toml").is_file() else None

    profile: dict[str, Any] | None = None
    if "Cargo.toml" in names:
        profile = {
            "label": "Rust (Cargo)",
            "bench_cmd": "cargo bench",
            "test_cmd": "cargo test --quiet",
            "setup_cmd": "cargo fetch",
            "image": "rust:1.83-slim",
        }
    elif "pyproject.toml" in names or "requirements.txt" in names or "bench.py" in names:
        bench_cmd = "python3 bench.py" if "bench.py" in names else "pytest --benchmark-only"
        test_cmd = "pytest -q" if ("tests" in names or "pyproject.toml" in names) else ""
        setup_cmd = "pip install -e ." if "pyproject.toml" in names else (
            "pip install -r requirements.txt" if "requirements.txt" in names else ""
        )
        profile = {
            "label": "Python",
            "bench_cmd": bench_cmd,
            "test_cmd": test_cmd,
            "setup_cmd": setup_cmd,
            "image": "python:3.12-slim",
        }
    elif "package.json" in names:
        profile = {
            "label": "Node.js",
            "bench_cmd": "npm run bench",
            "test_cmd": "npm test",
            "setup_cmd": "npm ci",
            "image": "node:22-slim",
        }
    elif "go.mod" in names:
        profile = {
            "label": "Go",
            "bench_cmd": "go test -bench=. -benchmem ./...",
            "test_cmd": "go test ./...",
            "setup_cmd": "go mod download",
            "image": "golang:1.23",
        }
    elif "Makefile" in names or "CMakeLists.txt" in names:
        profile = {
            "label": "C/C++ (Make)",
            "bench_cmd": "./bench",
            "test_cmd": "make test",
            "setup_cmd": "make -j$(nproc)",
            "image": "gcc:14",
        }
    elif spec_file or patch_dir:
        profile = {"label": "Arena Workspace"}

    if profile is not None:
        if patch_dir:
            profile["patch_dir"] = patch_dir
        if spec_file:
            profile["spec"] = spec_file
    return profile


def _inspect_subdir_hints(path: Path) -> tuple[bool, int, bool]:
    """Return (is_git, patch_count, has_toml) for a directory without deep recursion."""
    is_git = False
    patch_count = 0
    has_toml = False
    try:
        with os.scandir(path) as it:
            for idx, entry in enumerate(it):
                if idx >= 120:
                    break
                name = entry.name
                if name == ".git":
                    is_git = True
                elif name.endswith((".patch", ".diff")):
                    patch_count += 1
                elif name.endswith(".toml"):
                    has_toml = True
    except OSError:
        pass
    return is_git, patch_count, has_toml


def _browse_directory(raw_path: str | None, mode: str, show_hidden: bool) -> dict[str, Any]:
    """List directories (and optionally matching files) for the New Run browser modal."""
    home = Path.home().resolve()
    target = home if not raw_path or not raw_path.strip() else Path(raw_path.strip()).expanduser()
    try:
        resolved = target.resolve()
    except OSError as exc:
        raise FileNotFoundError(f"Cannot resolve path: {exc}") from exc

    if not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved}")
    if resolved.is_file():
        resolved = resolved.parent
    if not resolved.is_dir():
        raise FileNotFoundError(f"Not a directory: {resolved}")

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    truncated = False

    try:
        with os.scandir(resolved) as it:
            for entry in it:
                name = entry.name
                if not show_hidden and name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir(follow_symlinks=True)
                except OSError:
                    continue
                entry_path = str(resolved / name)
                if is_dir:
                    is_git, patch_count, has_toml = _inspect_subdir_hints(resolved / name)
                    dirs.append({
                        "name": name,
                        "path": entry_path,
                        "is_dir": True,
                        "is_git": is_git,
                        "patch_count": patch_count,
                        "has_toml": has_toml,
                    })
                else:
                    if mode == "toml" and not name.lower().endswith(".toml"):
                        continue
                    try:
                        size = entry.stat(follow_symlinks=True).st_size
                    except OSError:
                        size = 0
                    files.append({
                        "name": name,
                        "path": entry_path,
                        "is_dir": False,
                        "size": size,
                    })
    except PermissionError as exc:
        raise PermissionError(f"Permission denied reading {resolved}") from exc

    dirs.sort(key=lambda d: (not d["is_git"], d["name"].lower()))
    files.sort(key=lambda f: f["name"].lower())
    entries = dirs + files
    if len(entries) > BROWSE_MAX_ENTRIES:
        entries = entries[:BROWSE_MAX_ENTRIES]
        truncated = True

    roots: list[dict[str, str]] = []
    seen_roots: set[str] = set()
    cwd = Path.cwd().resolve()
    candidates = [
        ("Home", home),
        ("Arena", cwd),
        ("Data", Path("/data")),
        ("Tmp", Path("/tmp")),
    ]
    for label, candidate in candidates:
        try:
            r = candidate.resolve()
        except OSError:
            continue
        r_str = str(r)
        if r.is_dir() and r_str not in seen_roots:
            seen_roots.add(r_str)
            roots.append({"label": label, "path": r_str})

    parent = str(resolved.parent) if resolved.parent != resolved else None
    return {
        "path": str(resolved),
        "parent": parent,
        "mode": mode,
        "truncated": truncated,
        "roots": roots,
        "detected": _detect_project_profile(resolved),
        "entries": entries,
    }


def _sse(kind: str, payload: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse({"error": code, "detail": detail}, status_code=status)


def _read_canary(results_dir: Path) -> dict[str, Any] | None:
    """Read the latest canary payload from disk, skipping missing or corrupt files."""
    path = Path(results_dir) / CANARY_RESULT_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable canary file %s: %s", path, exc)
        return None
    if isinstance(payload, dict):
        return payload
    log.warning("ignoring %s: expected a JSON object", path)
    return None


def _get_canary(hub: ClusterTelemetry, results_dir: Path) -> dict[str, Any] | None:
    """Prefer a canary cached on the hub, then fall back to results/latest_canary.json."""
    getter = getattr(hub, "get_last_canary", None)
    if callable(getter):
        try:
            cached = getter()
        except Exception:
            log.debug("reading cached canary from hub failed", exc_info=True)
        else:
            if cached is not None:
                return to_jsonable(cached)
    return _read_canary(results_dir)


def _read_gate(results_dir: Path) -> dict[str, Any] | None:
    """Read the latest gate payload from disk, skipping missing or corrupt files."""
    path = Path(results_dir) / GATE_RESULT_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable gate file %s: %s", path, exc)
        return None
    if isinstance(payload, dict):
        return payload
    log.warning("ignoring %s: expected a JSON object", path)
    return None


def _get_gate(hub: ClusterTelemetry, results_dir: Path) -> dict[str, Any] | None:
    """Prefer a gate cached on the hub, then fall back to results/latest_gate.json."""
    getter = getattr(hub, "get_last_gate", None)
    if callable(getter):
        try:
            cached = getter()
        except Exception:
            log.debug("reading cached gate from hub failed", exc_info=True)
        else:
            if cached is not None:
                return to_jsonable(cached)
    return _read_gate(results_dir)


def _read_bench(results_dir: Path) -> dict[str, Any] | None:
    """Read the latest Virtax virtualization benchmark payload from disk, skipping missing or corrupt files."""
    path = Path(results_dir) / VIRTAX_BENCH_RESULT_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable bench file %s: %s", path, exc)
        return None
    if isinstance(payload, dict):
        return payload
    log.warning("ignoring %s: expected a JSON object", path)
    return None


def _get_bench(hub: ClusterTelemetry, results_dir: Path) -> dict[str, Any] | None:
    """Prefer a virtualization benchmark cached on the hub, then fall back to results/latest_virtax_bench.json."""
    getter = getattr(hub, "get_last_bench", None)
    if callable(getter):
        try:
            cached = getter()
        except Exception:
            log.debug("reading cached bench from hub failed", exc_info=True)
        else:
            if cached is not None:
                return to_jsonable(cached)
    return _read_bench(results_dir)


def _parse_runs(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("runs must be a positive integer")
    if isinstance(value, int):
        runs = value
    elif isinstance(value, str) and (stripped := value.strip()) and stripped.isascii() and stripped.isdigit():
        runs = int(stripped)
    else:
        raise ValueError("runs must be a positive integer")
    if runs < 1 or runs > 10_000:
        raise ValueError("runs must be between 1 and 10000")
    return runs


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{name} must be a boolean")


def _parse_int(value: Any, name: str, min_val: int, max_val: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and (stripped := value.strip()) and stripped.isascii() and stripped.isdigit():
        parsed = int(stripped)
    else:
        raise ValueError(f"{name} must be an integer")
    if parsed < min_val or parsed > max_val:
        raise ValueError(f"{name} must be between {min_val} and {max_val}")
    return parsed


def _parse_float(value: Any, name: str, min_val: float, max_val: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not (min_val <= parsed <= max_val):
        raise ValueError(f"{name} must be between {min_val} and {max_val}")
    return parsed


def _parse_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    return stripped or None


def _check_same_origin(request: Request) -> JSONResponse | None:
    """Reject cross-origin POSTs so other sites cannot trigger microVM runs."""
    origin = request.headers.get("origin")
    if not origin:
        return None
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return _error(400, "malformed_origin", "The Origin header is not a valid URL")
    if parsed.scheme != request.url.scheme or parsed.netloc != request.headers.get("host"):
        return _error(403, "cross_origin", "Cross-origin requests may not start a run")
    return None


async def _read_json_body(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Stream a bounded JSON object body, returning (body_or_none, error_response)."""
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_REQUEST_BODY_BYTES:
            return None, _error(
                413, "payload_too_large", f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes"
            )
    if not raw.strip():
        return None, None
    try:
        body = json.loads(raw)
    except ValueError as exc:
        return None, _error(400, "invalid_json", f"Request body is not valid JSON: {exc}")
    if not isinstance(body, dict):
        return None, _error(400, "invalid_body", "Request body must be a JSON object")
    return body, None


def _prepare_gate_run(
    body: dict[str, Any],
) -> tuple[ArenaConfig, Mapping[str, str | bytes], list[PatchSpec], list[str] | None, int, bool, str]:
    """Validate and resolve a POST /api/gate JSON payload into runnable arena inputs."""
    from virtax_arena.cli import _collect_repo_files, _load_gate_inputs, _parse_cmd

    demo = _parse_bool(body["demo"], "demo") if body.get("demo") is not None else False
    spec = _parse_optional_str(body.get("spec"), "spec")
    patch_dir = _parse_optional_str(body.get("patch_dir"), "patch_dir")
    repo = _parse_optional_str(body.get("repo"), "repo")
    setup_cmd_raw = body.get("setup_cmd")
    test_cmd_raw = body.get("test_cmd")
    bench_cmd_raw = body.get("bench_cmd")
    image = _parse_optional_str(body.get("image"), "image")

    runs = _parse_runs(body["runs"]) if body.get("runs") is not None else None
    warmups = _parse_int(body["warmups"], "warmups", 0, 1000) if body.get("warmups") is not None else None
    cpus = _parse_int(body["cpus"], "cpus", 1, 64) if body.get("cpus") is not None else None
    raw_mem = body.get("memory_mib") if body.get("memory_mib") is not None else body.get("memory")
    memory = _parse_int(raw_mem, "memory_mib", 128, 65536) if raw_mem is not None else None
    concurrency = (
        _parse_int(body["concurrency"], "concurrency", 1, 64)
        if body.get("concurrency") is not None
        else None
    )
    bench_slots = (
        _parse_int(body["bench_slots"], "bench_slots", 1, 64)
        if body.get("bench_slots") is not None
        else None
    )
    noise_floor_pct = (
        _parse_float(body["noise_floor_pct"], "noise_floor_pct", 0.0, 100.0)
        if body.get("noise_floor_pct") is not None
        else None
    )
    canary_samples = (
        _parse_int(body["canary_samples"], "canary_samples", 0, 500)
        if body.get("canary_samples") is not None
        else 0
    )
    interleave = _parse_bool(body["interleave"], "interleave") if body.get("interleave") is not None else False
    no_point_cache = (
        _parse_bool(body["no_point_cache"], "no_point_cache")
        if body.get("no_point_cache") is not None
        else False
    )
    no_defer_teardown = (
        _parse_bool(body["no_defer_teardown"], "no_defer_teardown")
        if body.get("no_defer_teardown") is not None
        else False
    )

    inline_patches = body.get("patches")
    has_inline = inline_patches is not None and inline_patches != []
    if has_inline:
        if demo or spec or patch_dir:
            raise ValueError("inline patches cannot be combined with demo, spec, or patch_dir")
        if not isinstance(inline_patches, list):
            raise ValueError("patches must be a list of {name, patch_diff} objects")
        if not repo:
            raise ValueError("inline patches require a repo directory path")
        setup_cmd = _parse_cmd(setup_cmd_raw, "setup_cmd")
        test_cmd = _parse_cmd(test_cmd_raw, "test_cmd")
        bench_cmd = _parse_cmd(bench_cmd_raw, "bench_cmd")
        if not bench_cmd:
            raise ValueError("inline patches require bench_cmd")

        defaults = ArenaConfig()
        config = ArenaConfig(
            image=image or defaults.image,
            cpus=cpus if cpus is not None else defaults.cpus,
            memory_mib=memory if memory is not None else defaults.memory_mib,
            max_concurrency=concurrency if concurrency is not None else defaults.max_concurrency,
            warmup_runs=warmups if warmups is not None else defaults.warmup_runs,
            bench_runs=runs if runs is not None else defaults.bench_runs,
            bench_slots=bench_slots if bench_slots is not None else defaults.bench_slots,
            use_point_cache=not no_point_cache,
            interleave_ab=interleave,
            noise_floor_pct=noise_floor_pct if noise_floor_pct is not None else defaults.noise_floor_pct,
        )
        seed_files = _collect_repo_files(Path(repo).expanduser())
        if not seed_files:
            raise ValueError(f"no seed files found in repo: {repo}")

        patches: list[PatchSpec] = [
            PatchSpec(
                name="baseline",
                test_cmd=list(test_cmd) if test_cmd else None,
                bench_cmd=list(bench_cmd),
                description="Unpatched baseline repository.",
            )
        ]
        seen_names = {"baseline"}
        for idx, item in enumerate(inline_patches):
            if not isinstance(item, dict):
                raise ValueError(f"patches[{idx}] must be an object with name and patch_diff")
            name = _parse_optional_str(item.get("name"), f"patches[{idx}].name")
            if not name:
                raise ValueError(f"patches[{idx}].name must be a non-empty string")
            if name in seen_names:
                raise ValueError(f"duplicate candidate name: {name}")
            diff_text = item.get("patch_diff")
            if not isinstance(diff_text, str) or not diff_text.strip():
                raise ValueError(f"patches[{idx}].patch_diff must be a non-empty unified diff")
            desc = _parse_optional_str(item.get("description"), f"patches[{idx}].description") or "Inline patch"
            seen_names.add(name)
            patches.append(
                PatchSpec(
                    name=name,
                    patch_diff=diff_text,
                    test_cmd=list(test_cmd) if test_cmd else None,
                    bench_cmd=list(bench_cmd),
                    description=desc,
                )
            )
        return config, seed_files, patches, setup_cmd, canary_samples, no_defer_teardown, "inline"

    args = argparse.Namespace(
        demo=demo,
        spec=spec,
        patch_dir=patch_dir,
        repo=repo,
        setup_cmd=setup_cmd_raw,
        test_cmd=test_cmd_raw,
        bench_cmd=bench_cmd_raw,
        image=image,
        cpus=cpus,
        memory=memory,
        runs=runs,
        warmups=warmups,
        concurrency=concurrency,
        bench_slots=bench_slots,
        noise_floor_pct=noise_floor_pct,
        interleave=interleave,
        no_point_cache=no_point_cache,
        no_defer_teardown=no_defer_teardown,
    )
    config, loaded_seed_files, patches, setup_cmd = _load_gate_inputs(args)
    mode = "demo" if demo else ("spec" if spec else "patch_dir")
    return config, loaded_seed_files, patches, setup_cmd, canary_samples, no_defer_teardown, mode


def _run_gate(
    telemetry: ClusterTelemetry,
    results_dir: Path,
    *,
    config: ArenaConfig,
    seed_files: Mapping[str, str | bytes],
    patches: list[PatchSpec],
    setup_cmd: list[str] | None = None,
    canary_samples: int = 0,
    no_defer_teardown: bool = False,
) -> None:
    """Run a gate evaluation in the background, publishing progress. Never raises."""
    client = None
    try:
        from virtax_arena.cli import _canary_check_from_result
        from virtax_arena.engine import PatchArena
        from virtax_arena.gate import decision_to_dict, evaluate_gate_decision

        client = telemetry.client_factory()
        canary_result = None
        canary_check = None
        if canary_samples > 0:
            from virtax_arena.variance import run_aa_canary

            telemetry.record_arena_event(
                {"type": "canary_started", "message": f"Running A/A canary ({canary_samples} pairs)"}
            )
            canary_result = run_aa_canary(
                client,
                config=config,
                iterations=canary_samples,
                noise_floor_pct=config.noise_floor_pct,
            )
            canary_check = _canary_check_from_result(canary_result)
            write_json(results_dir / CANARY_RESULT_FILE, canary_result)

        arena = PatchArena(
            client,
            config=config,
            on_event=telemetry.record_arena_event,
            client_factory=telemetry.client_factory,
            defer_teardown=not no_defer_teardown,
        )
        report = arena.run(seed_files, patches, setup_cmd=setup_cmd)
        telemetry.set_last_report(report)
        write_json(results_dir / ARENA_RESULT_FILE, report)

        if not report.results:
            decisions = []
            baseline_name = ""
        else:
            named_baseline = next((r for r in report.results if r.name == "baseline"), None)
            if named_baseline is not None and (named_baseline.status != "pass" or named_baseline.bench_stats is None):
                detail = f": {named_baseline.error}" if named_baseline.error else ""
                raise RuntimeError(f"baseline candidate failed ({named_baseline.status}){detail}")
            passing = [r for r in report.results if r.status == "pass" and r.bench_stats is not None]
            baseline = next(
                (r for r in passing if r.name == "baseline"),
                passing[0] if passing else None,
            )
            if baseline is None:
                raise RuntimeError("no passing candidate with benchmark stats to use as baseline")
            baseline_name = baseline.name
            targets = [r for r in report.results if r is not baseline] or [baseline]
            decisions = [
                evaluate_gate_decision(
                    cand,
                    baseline,
                    canary=canary_check,
                    noise_floor_pct=config.noise_floor_pct,
                )
                for cand in targets
            ]

        payload = {
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "arena_id": report.arena_id,
            "baseline_name": baseline_name,
            "noise_floor_pct": config.noise_floor_pct,
            "canary": to_jsonable(canary_result) if canary_result is not None else None,
            "decisions": [decision_to_dict(d) for d in decisions],
            "report": to_jsonable(report),
        }
        write_json(results_dir / GATE_RESULT_FILE, payload)
    except Exception as exc:
        log.exception("gate arena run failed")
        telemetry.record_arena_event(
            {"type": "gate_failed", "message": f"{type(exc).__name__}: {exc}"}
        )
    else:
        telemetry.record_arena_event(
            {
                "type": "gate_finished",
                "message": f"Gate finished ({len(decisions)} decision{'s' if len(decisions) != 1 else ''})",
                "arena_id": report.arena_id,
            }
        )
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                log.debug("closing the gate arena client failed", exc_info=True)


def _run_demo(
    telemetry: ClusterTelemetry,
    results_dir: Path,
    runs: int = 5,
    no_point_cache: bool = False,
) -> None:
    """Run the demo suite, publishing progress. Never raises."""
    client = None
    try:
        from virtax_arena.engine import PatchArena, load_demo_suite

        client = telemetry.client_factory()
        seed_files, patches = load_demo_suite()
        config = ArenaConfig(bench_runs=runs, use_point_cache=not no_point_cache)
        arena = PatchArena(
            client,
            config=config,
            on_event=telemetry.record_arena_event,
            client_factory=telemetry.client_factory,
        )
        report = arena.run(seed_files, patches)
        telemetry.set_last_report(report)
        write_json(results_dir / ARENA_RESULT_FILE, report)
    except Exception as exc:
        log.exception("demo arena run failed")
        telemetry.record_arena_event(
            {"type": "demo_failed", "message": f"{type(exc).__name__}: {exc}"}
        )
    else:
        telemetry.record_arena_event({"type": "demo_finished", "message": "Demo arena finished"})
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                log.debug("closing the arena client failed", exc_info=True)


async def _poll_forever(telemetry: ClusterTelemetry, interval: float) -> None:
    """Poll until cancelled, reporting only changes in reachability as events."""
    reachable: bool | None = None
    while True:
        try:
            await asyncio.to_thread(telemetry.poll_once)
        except Exception as exc:
            if reachable is not False:
                log.warning("cluster poll failed: %s", exc)
                telemetry.record_arena_event(
                    {"type": "cluster_unreachable", "message": f"{type(exc).__name__}: {exc}"}
                )
            reachable = False
        else:
            if reachable is False:
                telemetry.record_arena_event(
                    {"type": "cluster_reachable", "message": "Cluster is reachable again"}
                )
            reachable = True
        await asyncio.sleep(interval)


def _is_own_host(header: str, own_name: str) -> bool:
    try:
        name = urlsplit(f"//{header}").hostname or ""
    except ValueError:
        return False
    if name in ("localhost", own_name.lower()):
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def create_app(
    telemetry: ClusterTelemetry | None = None,
    results_dir: Path | None = None,
    poll_interval_sec: float = 2.0,
    host: str = "localhost",
) -> FastAPI:
    """Build the dashboard app. A `poll_interval_sec` of 0 disables background polling.

    Requests must name an IP address, ``localhost`` or ``host``. Another site can point
    its own host name at this machine to get around the browser's same-origin rule.
    """
    hub = telemetry if telemetry is not None else ClusterTelemetry()
    results = Path(results_dir) if results_dir is not None else Path("results")
    hub.load_saved_results(results)
    demo_running = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        poller = None
        if poll_interval_sec > 0:
            poller = asyncio.create_task(_poll_forever(hub, poll_interval_sec))
        try:
            yield
        finally:
            if poller is not None:
                poller.cancel()
                await asyncio.gather(poller, return_exceptions=True)
            await asyncio.to_thread(hub.close)

    def check_host(request: Request) -> None:
        if not _is_own_host(request.headers.get("host", ""), host):
            raise HTTPException(400, "Unknown host name; use an IP address, localhost or the --host name")

    app = FastAPI(title="virtax-perf-arena", lifespan=lifespan, dependencies=[Depends(check_host)])
    app.state.telemetry = hub

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(INDEX_HTML, media_type="text/html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        snapshot = hub.latest()
        return {
            "status": "ok",
            "has_snapshot": snapshot is not None,
            "demo_running": demo_running.locked(),
            "version": __version__,
            "cluster_host": snapshot.api if snapshot is not None else os.environ.get("VIRTAX_API", ""),
            "cluster_build": snapshot.build if snapshot is not None else "",
            "results_loaded": {
                "arena": hub.get_last_report() is not None,
                "variance": hub.get_last_variance() is not None,
                "canary": _get_canary(hub, results) is not None,
                "gate": _get_gate(hub, results) is not None,
                "bench": _get_bench(hub, results) is not None,
            },
        }

    @app.get("/api/cluster")
    def cluster() -> Any:
        snapshot = hub.latest()
        if snapshot is None:
            try:
                snapshot = hub.poll_once()
            except Exception as exc:
                return _error(503, "cluster_unreachable", f"{type(exc).__name__}: {exc}")
        return JSONResponse(to_jsonable(snapshot))

    @app.get("/api/history")
    def history() -> JSONResponse:
        return JSONResponse(hub.history())

    @app.get("/api/events")
    def events(limit: int = Query(100, ge=1, le=500)) -> JSONResponse:
        return JSONResponse(hub.recent_events(limit))

    @app.get("/api/arena/latest")
    def arena_latest() -> JSONResponse:
        report = hub.get_last_report()
        if report is None:
            return _error(404, "no_report", "No arena run has been recorded yet")
        return JSONResponse(report)

    @app.get("/api/variance/latest")
    def variance_latest() -> JSONResponse:
        comparison = hub.get_last_variance()
        if comparison is None:
            return _error(404, "no_variance", "No variance benchmark has been recorded yet")
        return JSONResponse(comparison)

    @app.get("/api/canary/latest")
    def canary_latest() -> JSONResponse:
        payload = _get_canary(hub, results)
        if payload is None:
            return _error(404, "no_canary", "No canary run has been recorded yet")
        return JSONResponse(to_jsonable(payload))

    @app.get("/api/gate/latest")
    def gate_latest() -> JSONResponse:
        payload = _get_gate(hub, results)
        if payload is None:
            return _error(404, "no_gate", "No gate run has been recorded yet")
        return JSONResponse(to_jsonable(payload))

    @app.get("/api/bench/latest")
    def bench_latest() -> JSONResponse:
        payload = _get_bench(hub, results)
        if payload is None:
            return _error(404, "no_bench", "No Virtax virtualization benchmark has been recorded yet")
        return JSONResponse(to_jsonable(payload))

    @app.get("/api/fs/browse")
    def fs_browse(
        path: str | None = Query(None, description="Directory path to list (defaults to home directory)"),
        mode: str = Query("dir", description="Filter mode: dir, toml, or file"),
        show_hidden: bool = Query(False, description="Include dotfiles and hidden directories"),
    ) -> JSONResponse:
        if mode not in ("dir", "toml", "file"):
            return _error(422, "invalid_params", "mode must be one of: dir, toml, file")
        try:
            listing = _browse_directory(path, mode, show_hidden)
        except FileNotFoundError as exc:
            return _error(404, "path_not_found", str(exc))
        except PermissionError as exc:
            return _error(403, "permission_denied", str(exc))
        return JSONResponse(listing)

    @app.post("/api/demo")
    @app.post("/api/arena/demo")
    async def start_demo(
        request: Request,
        runs: int | None = Query(None, ge=1, le=10_000, description="Timed runs per candidate"),
        no_point_cache: bool | None = Query(None, description="Disable the persistent Point cache"),
    ) -> JSONResponse:
        # Browsers attach Origin to cross-site POSTs; other pages must not start VMs.
        origin_err = _check_same_origin(request)
        if origin_err is not None:
            return origin_err

        run_count = runs if runs is not None else 5
        skip_point_cache = no_point_cache if no_point_cache is not None else False
        body, body_err = await _read_json_body(request)
        if body_err is not None:
            return body_err
        if body is not None:
            try:
                if "runs" in body and body["runs"] is not None:
                    run_count = _parse_runs(body["runs"])
                if "no_point_cache" in body and body["no_point_cache"] is not None:
                    skip_point_cache = _parse_bool(body["no_point_cache"], "no_point_cache")
            except ValueError as exc:
                return _error(422, "invalid_params", str(exc))

        if not demo_running.acquire(blocking=False):
            return _error(409, "already_running", "An arena run is already active")

        def work() -> None:
            try:
                _run_demo(hub, results, runs=run_count, no_point_cache=skip_point_cache)
            finally:
                demo_running.release()

        try:
            hub.record_arena_event(
                {
                    "type": "demo_started",
                    "message": "Demo arena started",
                    "runs": run_count,
                    "no_point_cache": skip_point_cache,
                }
            )
            threading.Thread(target=work, name="arena-demo", daemon=True).start()
        except BaseException:
            demo_running.release()
            raise
        return JSONResponse({"started": True}, status_code=202)

    @app.post("/api/gate")
    async def start_gate(request: Request) -> JSONResponse:
        origin_err = _check_same_origin(request)
        if origin_err is not None:
            return origin_err

        body, body_err = await _read_json_body(request)
        if body_err is not None:
            return body_err

        try:
            (
                config,
                seed_files,
                patches,
                setup_cmd,
                canary_samples,
                no_defer_teardown,
                mode,
            ) = _prepare_gate_run(body or {})
        except (ValueError, FileNotFoundError, PermissionError, OSError) as exc:
            return _error(422, "invalid_params", str(exc))

        if not demo_running.acquire(blocking=False):
            return _error(409, "already_running", "An arena run is already active")

        def work() -> None:
            try:
                _run_gate(
                    hub,
                    results,
                    config=config,
                    seed_files=seed_files,
                    patches=patches,
                    setup_cmd=setup_cmd,
                    canary_samples=canary_samples,
                    no_defer_teardown=no_defer_teardown,
                )
            finally:
                demo_running.release()

        try:
            hub.record_arena_event(
                {
                    "type": "gate_started",
                    "message": f"Gate run started ({mode}, {len(patches)} candidate{'s' if len(patches) != 1 else ''})",
                    "mode": mode,
                    "candidates": len(patches),
                    "runs": config.bench_runs,
                    "canary_samples": canary_samples,
                    "no_point_cache": not config.use_point_cache,
                }
            )
            threading.Thread(target=work, name="arena-gate", daemon=True).start()
        except BaseException:
            demo_running.release()
            raise
        return JSONResponse(
            {"started": True, "mode": mode, "candidates": len(patches)},
            status_code=202,
        )

    @app.get("/api/stream")
    async def stream(
        request: Request,
        limit: int | None = Query(None, ge=1, description="Close after this many messages"),
        timeout: float | None = Query(None, gt=0, description="Close after this many seconds"),
    ) -> StreamingResponse:
        return StreamingResponse(
            _stream(hub, request, limit, timeout),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


async def _stream(
    hub: ClusterTelemetry, request: Request, limit: int | None, timeout: float | None
) -> AsyncIterator[str]:
    """Send current state, then live updates, until a bound or a disconnect."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=STREAM_QUEUE_SIZE)

    def enqueue(item: tuple[str, Any]) -> None:
        if queue.full():  # a slow reader loses the oldest updates, not the newest
            queue.get_nowait()
        queue.put_nowait(item)

    # Subscribing before reading the backlog means an update can arrive twice,
    # but never be missed; events carry `seq` so readers can drop repeats.
    def on_update(kind: str, payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(enqueue, (kind, payload))

    unsubscribe = hub.subscribe(on_update)
    try:
        backlog: list[tuple[str, Any]] = []
        snapshot = hub.latest()
        for kind, payload in (
            ("snapshot", to_jsonable(snapshot)),
            ("report", hub.get_last_report()),
            ("variance", hub.get_last_variance()),
        ):
            if payload is not None:
                backlog.append((kind, payload))
        backlog += [("event", e) for e in hub.recent_events(STREAM_BACKLOG_EVENTS)]

        yield ": connected\n\n"
        sent = 0
        for kind, payload in backlog:
            yield _sse(kind, payload)
            sent += 1
            if limit is not None and sent >= limit:
                return

        deadline = None if timeout is None else loop.time() + timeout
        while not await request.is_disconnected():
            wait = KEEPALIVE_SEC
            if deadline is not None:
                wait = min(wait, deadline - loop.time())
                if wait <= 0:
                    return
            try:
                kind, payload = await asyncio.wait_for(queue.get(), wait)
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            yield _sse(kind, payload)
            sent += 1
            if limit is not None and sent >= limit:
                return
    finally:
        unsubscribe()
