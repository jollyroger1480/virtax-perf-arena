"""Live cluster telemetry: snapshot polling, event ring buffer and result cache.

Everything here is thread-safe. The dashboard server polls from a worker thread,
arena runs publish events from another, and HTTP handlers read concurrently.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from virtax_arena.models import ArenaReport, ClusterSnapshot, VarianceComparison

if TYPE_CHECKING:
    import virtax

log = logging.getLogger(__name__)

ARENA_RESULT_FILE = "latest_arena.json"
VARIANCE_RESULT_FILE = "latest_variance.json"
EVENT_BUFFER_SIZE = 500

Listener = Callable[[str, dict[str, Any]], None]


def _default_client() -> virtax.Client:
    import virtax

    return virtax.Client()


def to_jsonable(value: Any) -> Any:
    """Reduce a value to strict JSON types.

    Non-finite floats become None (NaN is not valid JSON) and unknown objects
    become their string form.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [to_jsonable(v) for v in value]
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically, so a reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(to_jsonable(payload), fh, indent=2)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _text(obj: Any, name: str) -> str:
    value = getattr(obj, name, None)
    return "" if value is None else str(value)


def _number(obj: Any, name: str) -> int:
    value = getattr(obj, name, None)
    return int(value) if isinstance(value, (int, float)) else 0


def _optional_number(obj: Any, name: str) -> int | None:
    """Like `_number`, but keeps "the node has not said" distinct from zero."""
    value = getattr(obj, name, None)
    return int(value) if isinstance(value, (int, float)) else None


def _labels(obj: Any) -> dict[str, str]:
    labels = getattr(obj, "labels", None)
    return {str(k): str(v) for k, v in labels.items()} if isinstance(labels, Mapping) else {}


def _control_dict(node: Any, leader: str) -> dict[str, Any]:
    name = _text(node, "name")
    return {
        "role": "control",
        "name": name,
        "at": _text(node, "at"),
        "leader": bool(leader) and name == leader,
        "build": _text(node, "build"),
        "cpus": _optional_number(node, "cpus"),
        "memory_total": _optional_number(node, "memory_total"),
        "architecture": _text(node, "architecture"),
    }


def _member_dict(node: Any) -> dict[str, Any]:
    kind = getattr(node, "kind", None)
    if kind not in ("worker", "ingress"):
        kind = "worker" if hasattr(node, "placement") else "ingress"
    out: dict[str, Any] = {
        "role": kind,
        "name": _text(node, "name"),
        "at": _text(node, "at"),
        "leader": False,
        "membership": _text(node, "membership"),
        "health": _text(node, "health"),
        "cpus": _optional_number(node, "cpus"),
        "memory_total": _optional_number(node, "memory_total"),
    }
    if kind == "worker":
        out["placement"] = _text(node, "placement")
        for field in ("memory_in_use", "memory_reclaimable", "pool", "pool_free"):
            out[field] = _optional_number(node, field)
    return out


def _machine_dict(machine: Any) -> dict[str, Any]:
    shape = getattr(machine, "shape", None)
    return {
        "id": _text(machine, "id"),
        "name": _text(machine, "name"),
        "phase": _text(machine, "phase"),
        "cpus": _number(shape, "cpus"),
        "memory_bytes": _number(shape, "memory"),
        "kind": _text(shape, "kind"),
        "worker": _text(machine, "on") or _text(machine, "worker"),
        "labels": _labels(machine),
    }


def _point_dict(point: Any) -> dict[str, Any]:
    shape = getattr(point, "shape", None)
    return {
        "id": _text(point, "id"),
        "name": _text(point, "name"),
        "of": _text(point, "of"),
        "cpus": _number(shape, "cpus"),
        "memory_bytes": _number(shape, "memory"),
        "pinned": getattr(point, "pinned", None) is not None,
        "labels": _labels(point),
    }


class ClusterTelemetry:
    """Collects cluster snapshots and fans updates out to listeners."""

    def __init__(
        self,
        client_factory: Callable[[], virtax.Client] | None = None,
        history_size: int = 120,
    ) -> None:
        self.client_factory: Callable[[], virtax.Client] = client_factory or _default_client
        self._client: Any = None
        self._poll_lock = threading.Lock()
        self._lock = threading.Lock()
        self._history: deque[ClusterSnapshot] = deque(maxlen=history_size)
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_BUFFER_SIZE)
        self._event_seq = 0
        self._report: dict[str, Any] | None = None
        self._variance: dict[str, Any] | None = None
        self._listeners: list[Listener] = []

    # -- cluster polling ---------------------------------------------------

    def poll_once(self) -> ClusterSnapshot:
        """Take one snapshot. Raises whatever the SDK raises when it cannot.

        The client is kept between polls and replaced after a failure. No lock
        is held while blocking cluster RPCs are in flight.
        """
        with self._poll_lock:
            if self._client is None:
                self._client = self.client_factory()
            client = self._client
        try:
            snapshot = self._collect(client)
        except Exception:
            with self._poll_lock:
                if self._client is client:
                    stale, self._client = self._client, None
                else:
                    stale = None
            self._close_client(stale)
            raise
        with self._lock:
            self._history.append(snapshot)
        self._notify("snapshot", to_jsonable(snapshot))
        return snapshot

    def close(self) -> None:
        with self._poll_lock:
            stale, self._client = self._client, None
        self._close_client(stale)

    @staticmethod
    def _close_client(client: Any) -> None:
        try:
            if client is not None:
                client.close()
        except Exception:
            log.debug("closing the cluster client failed", exc_info=True)

    @staticmethod
    def _collect(client: Any) -> ClusterSnapshot:
        version = client.cluster.version()
        totals = client.cluster.totals()
        nodes = client.cluster.nodes()
        machines = [_machine_dict(m) for m in client.machine.list()]
        points = [_point_dict(p) for p in client.point.list()]
        disks = list(client.disk.list())

        leader = _text(nodes, "leader")
        node_dicts = [_control_dict(n, leader) for n in getattr(nodes, "controls", None) or ()]
        node_dicts += [_member_dict(n) for n in getattr(nodes, "members", None) or ()]

        api = getattr(client, "api", None)
        return ClusterSnapshot(
            timestamp=time.time(),
            api=api if isinstance(api, str) else os.environ.get("VIRTAX_API", ""),
            build=_text(version, "build"),
            workers=_number(totals, "workers"),
            machines_total=len(machines),
            machines_running=sum(m["phase"] == "running" for m in machines),
            cpus_total=_number(totals, "cpus"),
            memory_total_bytes=_number(totals, "memory"),
            memory_used_bytes=_number(totals, "memory_used"),
            pool_total_bytes=_number(totals, "pool"),
            pool_used_bytes=_number(totals, "pool_used"),
            points_count=len(points),
            disks_count=len(disks),
            nodes=node_dicts,
            machines=machines,
            points=points,
        )

    def latest(self) -> ClusterSnapshot | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            snapshots = list(self._history)
        return [to_jsonable(s) for s in snapshots]

    # -- events ------------------------------------------------------------

    def record_arena_event(self, event: dict[str, Any]) -> None:
        """Append an event, stamped with `timestamp` and `seq`, and publish it.

        An engine event's own `ts` becomes its `timestamp`.
        """
        entry = to_jsonable(event)
        emitted_at = entry.pop("ts", None)
        if not isinstance(entry.get("timestamp"), (int, float)):
            entry["timestamp"] = emitted_at if isinstance(emitted_at, (int, float)) else time.time()
        with self._lock:
            self._event_seq += 1
            entry["seq"] = self._event_seq
            self._events.append(entry)
        self._notify("event", dict(entry))

    def recent_events(self, limit: int = 100) -> list[dict[str, Any]]:
        """The newest `limit` events, oldest first."""
        if limit <= 0:
            return []
        with self._lock:
            return [dict(e) for e in list(self._events)[-limit:]]

    # -- results -----------------------------------------------------------

    def set_last_report(self, report: ArenaReport | dict[str, Any]) -> None:
        payload = copy.deepcopy(to_jsonable(report))
        with self._lock:
            self._report = payload
        self._notify("report", copy.deepcopy(payload))

    def get_last_report(self) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(self._report)

    def set_last_variance(self, comparison: VarianceComparison | dict[str, Any]) -> None:
        payload = copy.deepcopy(to_jsonable(comparison))
        with self._lock:
            self._variance = payload
        self._notify("variance", copy.deepcopy(payload))

    def get_last_variance(self) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(self._variance)

    def load_saved_results(self, results_dir: Path) -> None:
        """Load results saved by earlier runs. Missing or corrupt files are skipped."""
        for filename, store in (
            (ARENA_RESULT_FILE, self.set_last_report),
            (VARIANCE_RESULT_FILE, self.set_last_variance),
        ):
            path = Path(results_dir) / filename
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as exc:
                log.warning("ignoring unreadable result file %s: %s", path, exc)
                continue
            if isinstance(payload, dict):
                store(payload)
            else:
                log.warning("ignoring %s: expected a JSON object", path)

    # -- subscriptions -----------------------------------------------------

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Call `listener(kind, payload)` on every update; returns an unsubscriber.

        `kind` is "snapshot", "event", "report" or "variance". Listeners run on
        the publishing thread and must return quickly.
        """
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def _notify(self, kind: str, payload: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(kind, payload)
            except Exception:
                log.exception("telemetry listener failed")
