"""FastAPI dashboard server: JSON endpoints, demo trigger and an SSE stream."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from virtax_arena import __version__
from virtax_arena.models import ArenaConfig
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

    @app.post("/api/demo")
    @app.post("/api/arena/demo")
    async def start_demo(
        request: Request,
        runs: int | None = Query(None, ge=1, le=10_000, description="Timed runs per candidate"),
        no_point_cache: bool | None = Query(None, description="Disable the persistent Point cache"),
    ) -> JSONResponse:
        # Browsers attach Origin to cross-site POSTs; other pages must not start VMs.
        origin = request.headers.get("origin")
        try:
            origin_host = urlsplit(origin).netloc if origin else None
        except ValueError:
            return _error(400, "malformed_origin", "The Origin header is not a valid URL")
        if origin and origin_host != request.headers.get("host"):
            return _error(403, "cross_origin", "Cross-origin requests may not start a run")

        run_count = runs if runs is not None else 5
        skip_point_cache = no_point_cache if no_point_cache is not None else False
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_REQUEST_BODY_BYTES:
                return _error(413, "payload_too_large", f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes")
        if raw.strip():
            try:
                body = json.loads(raw)
            except ValueError as exc:
                return _error(400, "invalid_json", f"Request body is not valid JSON: {exc}")
            if not isinstance(body, dict):
                return _error(400, "invalid_body", "Request body must be a JSON object")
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
