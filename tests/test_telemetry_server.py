"""Tests for the telemetry collector and the dashboard server."""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import virtax_arena
from virtax_arena.models import (
    ArenaConfig,
    ArenaReport,
    CandidateResult,
    TimingStats,
    VarianceComparison,
)
from virtax_arena.server import INDEX_HTML, create_app
from virtax_arena.telemetry import EVENT_BUFFER_SIZE, ClusterTelemetry, to_jsonable, write_json

GIB = 1024**3


class FakeClient:
    """Stands in for virtax.Client with the attributes the collector reads."""

    api = "10.1.2.3"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.closed = False
        shape = NS(cpus=2, memory=GIB, kind="oci")
        control = NS(name="c1", at="10.1.2.3", build="b1", cpus=4, memory_total=8 * GIB,
                     architecture="x86-64")
        worker = NS(name="w1", at="10.1.2.4", cpus=8, memory_total=16 * GIB,
                    memory_in_use=4 * GIB, memory_reclaimable=GIB, pool=100, pool_free=60,
                    membership="serving", placement="included", health="alive")
        ingress = NS(name="i1", at="10.1.2.5", membership="serving", health="alive")
        self.cluster = NS(
            version=self._version,
            totals=lambda: NS(workers=1, machines=2, cpus=8, memory=16 * GIB,
                              memory_used=4 * GIB, pool=100, pool_used=40),
            nodes=lambda: NS(controls=(control,), members=(worker, ingress), leader="c1"),
        )
        self.machine = NS(list=lambda: [
            NS(id="m1", name="one", phase="running", shape=shape, labels={"a": "b"}, on="w1"),
            NS(id="m2", name=None, phase="stopped", shape=shape, labels={}),
            NS(id="m3", name="three", phase="stopped", shape=shape, labels={}, worker="w2"),
        ])
        self.point = NS(list=lambda: [
            NS(id="p1", name="golden", of="m1", shape=shape, labels={}, pinned=NS(workers=1)),
            NS(id="p2", name=None, of="m1", shape=shape, labels={}),
        ])
        self.disk = NS(list=lambda: [NS(id="d1", name="disk", size=5, labels={})])

    def _version(self):
        if self.fail:
            raise ConnectionError("no route")
        return NS(build="b1", rules=8)

    def close(self) -> None:
        self.closed = True


def make_stats(median: float = 10.0) -> TimingStats:
    return TimingStats([median], median, median, 0.0, median, median, median, 0.0, 0.0)


def make_report(arena_id: str = "a1") -> ArenaReport:
    result = CandidateResult("base", "m1", "pass", 5.0, 1.0, 2.0, 0, make_stats(), 1.0, "baseline")
    return ArenaReport(arena_id, "2026-12-25T00:00:00Z", "10.1.2.3", "b1", "img", "p1",
                       900.0, 50.0, 4000.0, ArenaConfig(), [result])


def make_variance() -> VarianceComparison:
    return VarianceComparison("2026-12-25T00:00:00Z", "10.1.2.3", "sort", 7, [900.0], [90.0],
                              make_stats(10), make_stats(11), 10.0, 0.5, 10.0)


@pytest.fixture
def telemetry() -> ClusterTelemetry:
    return ClusterTelemetry(client_factory=FakeClient)  # type: ignore[arg-type]


@pytest.fixture
def client(telemetry, tmp_path) -> TestClient:
    return TestClient(create_app(telemetry, results_dir=tmp_path, poll_interval_sec=0, host="testserver"))


@pytest.fixture
def fake_engine(monkeypatch):
    """Install a stand-in engine module whose run blocks until released."""
    state = NS(release=threading.Event(), error=None, configs=[], factories=[])

    class PatchArena:
        def __init__(self, client, config, on_event=None, *, client_factory=None, defer_teardown=True):
            state.configs.append(config)
            state.factories.append(client_factory)
            self.on_event = on_event

        def run(self, seed_files, patches, setup_cmd=None):
            self.on_event({"type": "fork", "candidate": "base"})
            assert state.release.wait(5)
            if state.error:
                raise state.error
            return make_report("demo-run")

    module = ModuleType("virtax_arena.engine")
    module.PatchArena = PatchArena
    module.load_demo_suite = lambda: ({"a.py": "x"}, ["patch"])
    monkeypatch.setitem(sys.modules, "virtax_arena.engine", module)
    yield state
    state.release.set()


def wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def event_types(telemetry) -> list[str]:
    return [e["type"] for e in telemetry.recent_events()]


def sse_messages(body: str) -> list[tuple[str, dict]]:
    found = re.findall(r"^event: (\w+)\ndata: (.*)$", body, re.M)
    return [(kind, json.loads(data)) for kind, data in found]


# -- telemetry ---------------------------------------------------------------


def test_poll_once_maps_every_field(telemetry):
    snap = telemetry.poll_once()
    assert (snap.api, snap.build, snap.workers, snap.cpus_total) == ("10.1.2.3", "b1", 1, 8)
    assert (snap.memory_total_bytes, snap.memory_used_bytes) == (16 * GIB, 4 * GIB)
    assert (snap.pool_total_bytes, snap.pool_used_bytes) == (100, 40)
    assert (snap.machines_total, snap.machines_running) == (3, 1)
    assert (snap.points_count, snap.disks_count) == (2, 1)
    assert [(n["role"], n["leader"]) for n in snap.nodes] == [
        ("control", True), ("worker", False), ("ingress", False)]
    assert snap.nodes[1]["pool_free"] == 60
    assert snap.nodes[2]["cpus"] is None
    assert snap.machines[0]["worker"] == "w1"
    assert snap.machines[1]["worker"] == "" and snap.machines[1]["name"] == ""
    assert snap.machines[2]["worker"] == "w2"
    assert [p["pinned"] for p in snap.points] == [True, False]
    assert telemetry.latest() is snap


def test_client_is_reused_then_replaced_after_failure():
    made: list[FakeClient] = []

    def factory():
        made.append(FakeClient())
        return made[-1]

    telemetry = ClusterTelemetry(factory)
    telemetry.poll_once()
    telemetry.poll_once()
    assert len(made) == 1
    made[0].fail = True
    with pytest.raises(ConnectionError):
        telemetry.poll_once()
    assert made[0].closed
    telemetry.poll_once()
    assert len(made) == 2
    telemetry.close()
    assert made[1].closed


def test_history_is_bounded():
    telemetry = ClusterTelemetry(FakeClient, history_size=3)
    for _ in range(5):
        telemetry.poll_once()
    history = telemetry.history()
    assert len(history) == 3
    assert history[-1]["timestamp"] == telemetry.latest().timestamp


def test_events_are_stamped_copied_and_bounded(telemetry):
    original = {"type": "x", "value": float("nan")}
    telemetry.record_arena_event(original)
    assert original.keys() == {"type", "value"}
    event = telemetry.recent_events()[0]
    assert event["seq"] == 1 and event["timestamp"] > 0 and event["value"] is None
    for i in range(EVENT_BUFFER_SIZE + 10):
        telemetry.record_arena_event({"type": "n", "i": i, "timestamp": 1.0})
    assert len(telemetry.recent_events(10_000)) == EVENT_BUFFER_SIZE
    assert [e["i"] for e in telemetry.recent_events(2)] == [508, 509]
    assert telemetry.recent_events(1)[0]["timestamp"] == 1.0
    assert telemetry.recent_events(0) == []
    telemetry.record_arena_event({"event": "e", "ts": 7.5})
    last = telemetry.recent_events(1)[0]
    assert last["timestamp"] == 7.5 and "ts" not in last


def test_concurrent_events_get_unique_sequence_numbers(telemetry):
    def work():
        for _ in range(50):
            telemetry.record_arena_event({"type": "t"})

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [e["seq"] for e in telemetry.recent_events(500)] == list(range(1, 401))


def test_listeners_receive_updates_and_failures_are_contained(telemetry):
    got: list[str] = []

    def broken(kind, payload):
        raise RuntimeError("bad listener")

    telemetry.subscribe(broken)
    unsubscribe = telemetry.subscribe(lambda kind, payload: got.append(kind))
    telemetry.poll_once()
    telemetry.record_arena_event({"type": "x"})
    telemetry.set_last_report(make_report())
    telemetry.set_last_variance(make_variance())
    unsubscribe()
    telemetry.record_arena_event({"type": "y"})
    assert got == ["snapshot", "event", "report", "variance"]


def test_results_round_trip_through_disk(telemetry, tmp_path):
    telemetry.load_saved_results(tmp_path / "missing")
    assert telemetry.get_last_report() is None and telemetry.get_last_variance() is None
    write_json(tmp_path / "latest_arena.json", make_report())
    write_json(tmp_path / "latest_variance.json", make_variance())
    telemetry.load_saved_results(tmp_path)
    assert telemetry.get_last_report() == make_report().to_dict()
    assert telemetry.get_last_variance() == make_variance().to_dict()
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("content", ["{broken", "[1, 2]"])
def test_unusable_saved_results_are_skipped(telemetry, tmp_path, content):
    (tmp_path / "latest_arena.json").write_text(content)
    telemetry.load_saved_results(tmp_path)
    assert telemetry.get_last_report() is None


def test_to_jsonable_is_strict_json():
    value = {"inf": float("inf"), "t": (1, 2), 3: NS(a=1), "dc": ArenaConfig()}
    out = to_jsonable(value)
    json.dumps(out, allow_nan=False)
    assert out["inf"] is None and out["t"] == [1, 2] and out["dc"]["cpus"] == 1


# -- server ------------------------------------------------------------------


def test_index_is_self_contained(client):
    res = client.get("/")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/html")
    assert res.text == INDEX_HTML.read_text(encoding="utf-8")
    assert not re.search(r"(?:src|href)=[\"'](?:https?:)?//", res.text)
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in res.text


def test_index_has_expected_mounts_and_no_external_assets(client):
    html = client.get("/").text
    for mount in (
        "status-bar", "conn-dot", "conn", "version", "point-cache", "clocksource",
        "canary-badge", "sse-status", "run",
        "k-best-speedup", "k-fork-speedup", "k-cv-compare", "k-warm-total",
        "waterfall", "variance-chart", "candidate-table", "results",
        "inspector", "inspector-name", "inspector-close", "inspector-summary",
        "inspector-stages", "inspector-samples", "inspector-checksum",
        "inspector-error", "inspector-stdout", "inspector-stderr",
        "timeline", "log", "chart", "nodes", "machines", "points",
    ):
        assert f'id="{mount}"' in html, f"missing mount #{mount}"
    assert not re.search(r"<script[^>]+\bsrc=", html, re.I)
    assert not re.search(r"<link[^>]+\bhref=[\"'](?:https?:)?//", html, re.I)
    assert not re.search(r"@import|url\([\"']?(?:https?:)?//", html, re.I)
    assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", html)
    assert "/api/canary/latest" in html and "/api/demo" in html and "/api/stream" in html


def test_health_cluster_and_history(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["has_snapshot"] is False
    assert health["demo_running"] is False
    assert health["version"]
    assert health["results_loaded"] == {
        "arena": False,
        "variance": False,
        "canary": False,
        "gate": False,
        "bench": False,
    }
    assert client.get("/api/history").json() == []
    first = client.get("/api/cluster")
    assert first.status_code == 200 and first.json()["machines_running"] == 1
    assert client.get("/api/cluster").json() == first.json()
    health = client.get("/api/health").json()
    assert health["has_snapshot"] is True
    assert health["cluster_host"] == "10.1.2.3"
    assert health["cluster_build"] == "b1"
    assert client.get("/api/history").json() == [first.json()]


def test_unreachable_cluster_returns_503(tmp_path):
    telemetry = ClusterTelemetry(lambda: FakeClient(fail=True))
    client = TestClient(create_app(telemetry, tmp_path, 0, host="testserver"))
    res = client.get("/api/cluster")
    assert res.status_code == 503
    assert res.json() == {"error": "cluster_unreachable", "detail": "ConnectionError: no route"}


def test_events_endpoint_honours_limit(client, telemetry):
    for i in range(3):
        telemetry.record_arena_event({"type": "e", "i": i})
    assert [e["i"] for e in client.get("/api/events?limit=2").json()] == [1, 2]
    assert client.get("/api/events?limit=0").status_code == 422


def test_result_endpoints(client, telemetry):
    assert client.get("/api/arena/latest").status_code == 404
    assert client.get("/api/variance/latest").json()["error"] == "no_variance"
    telemetry.set_last_report(make_report())
    telemetry.set_last_variance(make_variance())
    assert client.get("/api/arena/latest").json() == make_report().to_dict()
    assert client.get("/api/variance/latest").json() == make_variance().to_dict()


def test_saved_results_are_served_at_startup(tmp_path):
    write_json(tmp_path / "latest_arena.json", make_report("saved"))
    client = TestClient(create_app(ClusterTelemetry(FakeClient), tmp_path, 0, host="testserver"))
    assert client.get("/api/arena/latest").json()["arena_id"] == "saved"
    assert client.get("/api/health").json()["results_loaded"]["arena"] is True


def test_canary_latest_is_404_when_missing(client):
    res = client.get("/api/canary/latest")
    assert res.status_code == 404
    assert res.json() == {"error": "no_canary", "detail": "No canary run has been recorded yet"}


def test_canary_latest_loads_saved_file(client, tmp_path):
    payload = {"verdict": "pass", "delta_pct": 0.42, "pairs": 30}
    write_json(tmp_path / "latest_canary.json", payload)
    res = client.get("/api/canary/latest")
    assert res.status_code == 200 and res.json() == payload
    assert client.get("/api/health").json()["results_loaded"]["canary"] is True


@pytest.mark.parametrize("content", ["{broken", "[1, 2]"])
def test_unusable_canary_file_is_skipped(client, tmp_path, content):
    (tmp_path / "latest_canary.json").write_text(content)
    assert client.get("/api/canary/latest").status_code == 404
    assert client.get("/api/health").json()["results_loaded"]["canary"] is False


def test_canary_prefers_cached_hub_payload(tmp_path):
    telemetry = ClusterTelemetry(FakeClient)
    telemetry.get_last_canary = lambda: {"verdict": "fail", "delta_pct": 3.0}
    write_json(tmp_path / "latest_canary.json", {"verdict": "pass"})
    client = TestClient(create_app(telemetry, tmp_path, 0, host="testserver"))
    assert client.get("/api/canary/latest").json()["verdict"] == "fail"
    assert client.get("/api/health").json()["results_loaded"]["canary"] is True


def test_demo_runs_once_at_a_time_and_saves(client, telemetry, tmp_path, fake_engine):
    res = client.post("/api/arena/demo")
    assert res.status_code == 202 and res.json() == {"started": True}
    assert client.get("/api/health").json()["demo_running"] is True
    assert client.post("/api/arena/demo").status_code == 409
    fake_engine.release.set()
    wait_for(lambda: "demo_finished" in event_types(telemetry))
    assert fake_engine.factories == [telemetry.client_factory]
    assert event_types(telemetry) == ["demo_started", "fork", "demo_finished"]
    assert client.get("/api/arena/latest").json()["arena_id"] == "demo-run"
    assert json.loads((tmp_path / "latest_arena.json").read_text())["arena_id"] == "demo-run"
    wait_for(lambda: client.get("/api/health").json()["demo_running"] is False)
    wait_for(lambda: client.post("/api/arena/demo").status_code == 202)


def test_failed_demo_is_reported_and_releases_the_slot(client, telemetry, fake_engine):
    fake_engine.error = RuntimeError("boot failed")
    fake_engine.release.set()
    assert client.post("/api/arena/demo").status_code == 202
    wait_for(lambda: "demo_failed" in event_types(telemetry))
    assert telemetry.recent_events()[-1]["message"] == "RuntimeError: boot failed"
    wait_for(lambda: client.post("/api/arena/demo").status_code == 202)


def test_demo_rejects_malformed_origin(client, fake_engine):
    res = client.post("/api/arena/demo", headers={"origin": "http://[broken"})
    assert res.status_code == 400 and res.json()["error"] == "malformed_origin"
    assert fake_engine.configs == []


def test_demo_rejects_oversized_bodies(client, fake_engine):
    res = client.post("/api/arena/demo", content=b" " * (1024 * 1024 + 1))
    assert res.status_code == 413 and res.json()["error"] == "payload_too_large"
    assert fake_engine.configs == []


def test_health_reports_the_package_version(client):
    assert client.get("/api/health").json()["version"] == virtax_arena.__version__


def test_demo_rejects_foreign_origins(client, fake_engine):
    fake_engine.release.set()
    foreign = client.post("/api/arena/demo", headers={"origin": "http://elsewhere.example"})
    assert foreign.status_code == 403 and fake_engine.configs == []
    own = client.post("/api/arena/demo", headers={"origin": "http://testserver"})
    assert own.status_code == 202


@pytest.mark.parametrize(
    ("url", "expected_runs", "expected_cache"),
    [
        ("/api/demo", 5, True),
        ("/api/demo?runs=3", 3, True),
        ("/api/demo?runs=7&no_point_cache=true", 7, False),
        ("/api/arena/demo?runs=2&no_point_cache=1", 2, False),
    ],
)
def test_demo_accepts_query_params(client, telemetry, fake_engine, url, expected_runs, expected_cache):
    fake_engine.release.set()
    res = client.post(url)
    assert res.status_code == 202 and res.json() == {"started": True}
    wait_for(lambda: "demo_finished" in event_types(telemetry))
    config = fake_engine.configs[-1]
    assert config.bench_runs == expected_runs
    assert config.use_point_cache is expected_cache
    wait_for(lambda: client.get("/api/health").json()["demo_running"] is False)


@pytest.mark.parametrize(
    ("body", "expected_runs", "expected_cache"),
    [
        ({"runs": 9}, 9, True),
        ({"no_point_cache": True}, 5, False),
        ({"runs": 4, "no_point_cache": False}, 4, True),
        ({"runs": "6", "no_point_cache": "true"}, 6, False),
    ],
)
def test_demo_accepts_body_params(client, telemetry, fake_engine, body, expected_runs, expected_cache):
    fake_engine.release.set()
    res = client.post("/api/demo", json=body)
    assert res.status_code == 202 and res.json() == {"started": True}
    wait_for(lambda: "demo_finished" in event_types(telemetry))
    config = fake_engine.configs[-1]
    assert config.bench_runs == expected_runs
    assert config.use_point_cache is expected_cache
    wait_for(lambda: client.get("/api/health").json()["demo_running"] is False)


def test_demo_body_overrides_query(client, telemetry, fake_engine):
    fake_engine.release.set()
    res = client.post("/api/demo?runs=2&no_point_cache=true", json={"runs": 8, "no_point_cache": False})
    assert res.status_code == 202
    wait_for(lambda: "demo_finished" in event_types(telemetry))
    config = fake_engine.configs[-1]
    assert config.bench_runs == 8 and config.use_point_cache is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"params": {"runs": 0}},
        {"params": {"runs": "abc"}},
        {"json": {"runs": 0}},
        {"json": {"runs": True}},
        {"json": {"no_point_cache": "maybe"}},
    ],
)
def test_demo_rejects_invalid_params(client, fake_engine, kwargs):
    res = client.post("/api/demo", **kwargs)
    assert res.status_code == 422
    assert fake_engine.configs == []


def test_demo_rejects_invalid_json(client, fake_engine):
    res = client.post("/api/demo", content="{broken", headers={"content-type": "application/json"})
    assert res.status_code == 400 and res.json()["error"] == "invalid_json"
    assert fake_engine.configs == []


def test_stream_replays_current_state(client, telemetry):
    telemetry.poll_once()
    telemetry.set_last_report(make_report())
    telemetry.set_last_variance(make_variance())
    telemetry.record_arena_event({"type": "hello\nworld"})
    res = client.get("/api/stream?limit=4")
    assert res.headers["content-type"].startswith("text/event-stream")
    messages = sse_messages(res.text)
    assert [kind for kind, _ in messages] == ["snapshot", "report", "variance", "event"]
    assert messages[3][1]["type"] == "hello\nworld"


def test_stream_times_out_and_unsubscribes(client, telemetry):
    assert sse_messages(client.get("/api/stream?timeout=0.05").text) == []
    assert telemetry._listeners == []


def test_stream_delivers_live_updates(client, telemetry):
    def publish():
        wait_for(lambda: telemetry._listeners)
        telemetry.record_arena_event({"type": "live"})

    thread = threading.Thread(target=publish)
    thread.start()
    # The event may land in both the backlog and the live queue; either way it arrives.
    messages = sse_messages(client.get("/api/stream?limit=1&timeout=5").text)
    thread.join()
    assert [(kind, data["type"]) for kind, data in messages] == [("event", "live")]


def test_background_poller_reports_outage_once_and_recovery(tmp_path):
    state = NS(fail=True, polls=0)

    def factory():
        state.polls += 1
        return FakeClient(fail=state.fail)

    telemetry = ClusterTelemetry(factory)
    with TestClient(create_app(telemetry, tmp_path, 0.01, host="testserver")):
        wait_for(lambda: state.polls >= 4)
        assert event_types(telemetry) == ["cluster_unreachable"]
        state.fail = False
        wait_for(lambda: "cluster_reachable" in event_types(telemetry))
        assert telemetry.latest() is not None
    assert telemetry._client is None


def test_gate_latest_404_and_disk_load(tmp_path):
    telemetry = ClusterTelemetry(FakeClient)
    with TestClient(create_app(telemetry, tmp_path, 0.0, host="testserver")) as tc:
        res_missing = tc.get("/api/gate/latest")
        assert res_missing.status_code == 404
        assert res_missing.json()["error"] == "no_gate"
        assert tc.get("/api/health").json()["results_loaded"]["gate"] is False

        gate_payload = {
            "decisions": [{"candidate_name": "fast_patch", "verdict": "PASS_PROMOTE", "speedup_pct": 18.4}],
            "canary": {"noisy": False, "resolution_pct": 1.2},
        }
        (tmp_path / "latest_gate.json").write_text(json.dumps(gate_payload), encoding="utf-8")
        res_ok = tc.get("/api/gate/latest")
        assert res_ok.status_code == 200
        assert res_ok.json()["decisions"][0]["verdict"] == "PASS_PROMOTE"
        assert tc.get("/api/health").json()["results_loaded"]["gate"] is True


def test_bench_latest_404_and_disk_load(tmp_path):
    telemetry = ClusterTelemetry(FakeClient)
    with TestClient(create_app(telemetry, tmp_path, 0.0, host="testserver")) as tc:
        res_missing = tc.get("/api/bench/latest")
        assert res_missing.status_code == 404
        assert res_missing.json()["error"] == "no_bench"
        assert tc.get("/api/health").json()["results_loaded"]["bench"] is False

        bench_payload = {
            "image": "python:3.12-slim",
            "overhead_ratios": {"timer_jitter_ratio": 1.2, "syscall_ratio": 1.1, "cow_touch_ratio": 1.05},
            "fork_scaling": [{"concurrency": 1, "p50_ms": 100.0}],
        }
        (tmp_path / "latest_virtax_bench.json").write_text(json.dumps(bench_payload), encoding="utf-8")
        res_ok = tc.get("/api/bench/latest")
        assert res_ok.status_code == 200
        assert res_ok.json()["fork_scaling"][0]["concurrency"] == 1
        assert tc.get("/api/health").json()["results_loaded"]["bench"] is True


def test_demo_whitespace_body_and_non_ascii_runs():
    from virtax_arena.server import _parse_runs

    with pytest.raises(ValueError):
        _parse_runs("²")
    assert _parse_runs(" 12 ") == 12


def test_demo_whitespace_only_post_body_succeeds(client):
    res = client.post("/api/demo", content=b"   \n\t ", headers={"content-type": "application/json"})
    assert res.status_code == 202


def test_index_html_security_and_contract():
    html = (Path(__file__).resolve().parents[1] / "src" / "virtax_arena" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "innerHTML" not in html
    urls = re.findall(r"https?://[^\s\"'<>]+", html)
    assert urls == ["http://www.w3.org/2000/svg"]
    assert 'typeof c.noisy === "boolean"' in html
    assert "c.warnings" in html
    assert "c.recommended_noise_floor_pct" in html
    assert "RESULT_CHECKSUM[ \\t]*=[ \\t]*([^\\s\\r\\n]+)" in html
    assert "list[list.length - 1]" in html
    assert "/api/gate/latest" in html
    assert "/api/bench/latest" in html
    assert "loadGate()" in html
    assert "loadBench()" in html


def test_index_live_hud_results_and_waterfall_contract(client):
    html = client.get("/").text

    # Live Pit-Wall HUD DOM mounts
    for mount in (
        "live-hud",
        "hud-title",
        "hud-phase",
        "hud-cache-pill",
        "hud-vms",
        "hud-progress-pct",
        "hud-clock",
        "hud-close",
        "hud-progress-bar",
        "hud-progress-fill",
        "hud-lanes",
        "hud-ticker-msg",
        "hud-ticker-count",
    ):
        assert f'id="{mount}"' in html, f"missing HUD mount #{mount}"

    # Live Pit-Wall HUD lifecycle functions and SSE event handlers
    for fn in (
        "function raceReset(",
        "function raceHandleEvent(",
        "function raceRender(",
        "function raceStartClock(",
        "function raceStopClock(",
    ):
        assert fn in html, f"missing HUD function {fn}"

    for event_kind in (
        '"demo_started"',
        '"gate_started"',
        '"arena_started"',
        '"point_cache_hit"',
        '"golden_booting"',
        '"candidate_started"',
        '"candidate_forked"',
        '"candidate_applied"',
        '"candidate_tested"',
        '"bench_sample"',
        '"candidate_finished"',
        '"verdicts_assigned"',
        '"arena_finished"',
    ):
        assert event_kind in html, f"missing live SSE handler for {event_kind}"

    # Live Candidate Results in-place patching hooks
    for hook in (
        "function liveBenchStats(",
        "function laneSpeedup(",
        "function laneToCandidate(",
        "function ensureLiveResultRow(",
        "function patchLiveResultRow(",
        "function syncLiveResultsTable(",
        "syncLiveResultsTable(cand, pulseRow)",
        'tr.dataset.live = "1"',
        'tr.classList.add("row-tick")',
    ):
        assert hook in html, f"missing live results hook {hook}"

    # Live Stage Waterfall in-place SVG bar hooks
    for hook in (
        "function waterfallStagesFor(",
        "function ensureLiveWaterfallRow(",
        "function renderWaterfall(results, opts)",
        "renderWaterfall(liveCandidates, { live: true, changed: cand, pulse: pulseWf })",
        'block.dataset.live = "1"',
        '"data-stage": s.key',
        'bar.querySelectorAll("rect[data-stage]")',
        'block.classList.add("wf-tick")',
    ):
        assert hook in html, f"missing live waterfall hook {hook}"


@pytest.mark.parametrize(
    ("host", "status"),
    [("127.0.0.1:8740", 200), ("[::1]:8740", 200), ("localhost:8740", 200), ("evil.example:8740", 400), ("[bad", 400)],
)
def test_only_own_host_names_are_served(client, host, status):
    assert client.get("/api/health", headers={"host": host}).status_code == status


def test_a_foreign_host_name_cannot_start_a_run(client):
    headers = {"host": "evil.example:8740", "origin": "http://evil.example:8740"}
    assert client.post("/api/arena/demo", headers=headers).status_code == 400


def test_gate_demo_runs_and_persists_latest_gate(client, telemetry, fake_engine):
    fake_engine.release.set()
    res = client.post("/api/gate", json={"demo": True, "runs": 3})
    assert res.status_code == 202
    body = res.json()
    assert body["started"] is True and body["mode"] == "demo"
    wait_for(lambda: "gate_finished" in event_types(telemetry))
    wait_for(lambda: client.get("/api/health").json()["demo_running"] is False)
    latest = client.get("/api/gate/latest")
    assert latest.status_code == 200
    assert latest.json()["arena_id"] == "demo-run"
    assert len(latest.json()["decisions"]) == 1


def test_gate_inline_patches_validates_and_runs(client, telemetry, fake_engine, tmp_path):
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "bench.py").write_text("print('ok')\n", encoding="utf-8")
    fake_engine.release.set()
    res = client.post(
        "/api/gate",
        json={
            "repo": str(repo_dir),
            "bench_cmd": "python3 bench.py",
            "runs": 2,
            "patches": [
                {"name": "fast_loop", "patch_diff": "--- a/bench.py\n+++ b/bench.py\n@@ -1 +1 @@\n-print('ok')\n+print('fast')\n"}
            ],
        },
    )
    assert res.status_code == 202
    body = res.json()
    assert body == {"started": True, "mode": "inline", "candidates": 2}
    wait_for(lambda: "gate_finished" in event_types(telemetry))
    wait_for(lambda: client.get("/api/health").json()["demo_running"] is False)


def test_gate_rejects_invalid_params_and_cross_origin(client, fake_engine):
    assert client.post("/api/gate", json={}).status_code == 422
    assert client.post("/api/gate", content="{bad", headers={"content-type": "application/json"}).status_code == 400
    cross = client.post("/api/gate", json={"demo": True}, headers={"origin": "http://evil.example"})
    assert cross.status_code == 403 and cross.json()["error"] == "cross_origin"
    assert fake_engine.configs == []


def test_fs_browse_lists_directories_and_detects_project_profile(client, tmp_path):
    repo = tmp_path / "demo_py_repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (repo / "bench.py").write_text("print(1)\n", encoding="utf-8")
    (repo / "arena.toml").write_text("[arena]\n", encoding="utf-8")
    patches = repo / "patches"
    patches.mkdir()
    (patches / "fast.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    (tmp_path / ".secret_dir").mkdir()

    res = client.get("/api/fs/browse", params={"path": str(tmp_path), "mode": "dir"})
    assert res.status_code == 200
    body = res.json()
    assert body["path"] == str(tmp_path.resolve())
    names = [e["name"] for e in body["entries"]]
    assert "demo_py_repo" in names
    assert ".secret_dir" not in names
    repo_entry = next(e for e in body["entries"] if e["name"] == "demo_py_repo")
    assert repo_entry["is_dir"] is True
    assert repo_entry["is_git"] is True
    assert repo_entry["has_toml"] is True

    # Inside the repo, mode=dir shows both subfolders and files (for reference so folders never look empty)
    res_repo_dir = client.get("/api/fs/browse", params={"path": str(repo), "mode": "dir"})
    assert res_repo_dir.status_code == 200
    dir_file_names = [e["name"] for e in res_repo_dir.json()["entries"] if not e["is_dir"]]
    assert "bench.py" in dir_file_names and "arena.toml" in dir_file_names

    # Inside the repo, mode=toml lists arena.toml and pyproject.toml and detects Python profile
    res_repo = client.get("/api/fs/browse", params={"path": str(repo), "mode": "toml"})
    assert res_repo.status_code == 200
    repo_body = res_repo.json()
    assert repo_body["detected"]["label"] == "Python"
    assert repo_body["detected"]["bench_cmd"] == "python3 bench.py"
    assert repo_body["detected"]["patch_dir"] == str(patches.resolve())
    assert repo_body["detected"]["spec"] == str((repo / "arena.toml").resolve())
    file_names = [e["name"] for e in repo_body["entries"] if not e["is_dir"]]
    assert "arena.toml" in file_names and "bench.py" not in file_names

    # Hidden toggle exposes dotfiles
    res_hidden = client.get("/api/fs/browse", params={"path": str(tmp_path), "mode": "dir", "show_hidden": "true"})
    assert ".secret_dir" in [e["name"] for e in res_hidden.json()["entries"]]

    # Invalid mode and missing path return clean errors
    assert client.get("/api/fs/browse", params={"mode": "bogus"}).status_code == 422
    assert client.get("/api/fs/browse", params={"path": str(tmp_path / "does_not_exist")}).status_code == 404


def test_index_html_contains_browse_modal_and_command_presets(client):
    html = client.get("/").text
    for marker in (
        'id="fs-modal-backdrop"',
        'data-browse-target="gate-repo"',
        'data-browse-target="gate-patch-dir"',
        'data-browse-target="gate-spec"',
        'id="gate-presets-group"',
        'data-preset="python"',
        'data-preset="rust"',
        "/api/fs/browse",
    ):
        assert marker in html, f"missing expected UI marker: {marker}"


