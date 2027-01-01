"""Focused concurrency tests for ClusterTelemetry.poll_once()."""
from __future__ import annotations

import threading
from types import SimpleNamespace as NS
from typing import Any

from virtax_arena.telemetry import ClusterTelemetry


def _make_client(on_version=None, fail_event=None):
    shape = NS(cpus=1, memory=1024, kind="oci")
    state = {"closed": False}

    def version():
        if on_version is not None:
            on_version()
        if fail_event is not None and fail_event.is_set():
            raise ConnectionError("rpc failed")
        return NS(build="b1", rules=1)

    client = NS(
        api="192.0.2.55",
        closed=False,
        cluster=NS(
            version=version,
            totals=lambda: NS(workers=1, machines=0, cpus=4, memory=4096, memory_used=0, pool=100, pool_used=0),
            nodes=lambda: NS(controls=(), members=(), leader=""),
        ),
        machine=NS(list=lambda: [NS(id="m1", name="n1", phase="running", shape=shape, labels={}, on="w1")]),
        point=NS(list=lambda: []),
        disk=NS(list=lambda: []),
    )

    def close() -> None:
        state["closed"] = True
        client.closed = True

    client.close = close
    return client


def test_poll_once_does_not_hold_locks_during_rpc() -> None:
    entered_rpc = threading.Event()
    release_rpc = threading.Event()
    second_entered = threading.Event()
    clients: list[Any] = []

    def factory():
        def on_version():
            if not entered_rpc.is_set():
                entered_rpc.set()
                assert release_rpc.wait(2.0)
            else:
                second_entered.set()

        c = _make_client(on_version=on_version)
        clients.append(c)
        return c

    telemetry = ClusterTelemetry(client_factory=factory)
    errors: list[BaseException] = []

    def run_poll():
        try:
            telemetry.poll_once()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_poll)
    t1.start()
    assert entered_rpc.wait(2.0)

    # State lock methods must stay unblocked while t1 is stuck inside RPC.
    assert telemetry.latest() is None
    telemetry.record_arena_event({"event": "ping"})
    assert len(telemetry.recent_events()) == 1

    # A concurrent poll must also not be blocked by _poll_lock held across RPC.
    t2 = threading.Thread(target=run_poll)
    t2.start()
    assert second_entered.wait(2.0)
    t2.join(timeout=2.0)
    assert not t2.is_alive()

    release_rpc.set()
    t1.join(timeout=2.0)
    assert not t1.is_alive()
    assert errors == []
    assert len(telemetry.history()) == 2
    assert len(clients) == 1

    telemetry.close()
    assert clients[0].closed is True


def test_close_does_not_deadlock_while_rpc_is_in_flight() -> None:
    entered_rpc = threading.Event()
    release_rpc = threading.Event()
    made: list[Any] = []

    def factory():
        def on_version():
            entered_rpc.set()
            assert release_rpc.wait(2.0)

        c = _make_client(on_version=on_version)
        made.append(c)
        return c

    telemetry = ClusterTelemetry(client_factory=factory)
    t = threading.Thread(target=telemetry.poll_once)
    t.start()
    assert entered_rpc.wait(2.0)

    # close() swaps out the client pointer immediately without waiting for the RPC to finish.
    telemetry.close()
    assert made[0].closed is True
    release_rpc.set()
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_stale_failed_poll_does_not_close_replacement_client() -> None:
    entered_first = threading.Event()
    release_first = threading.Event()
    fail_first = threading.Event()
    fail_first.set()
    made: list[Any] = []

    def factory():
        idx = len(made)

        def on_version():
            if idx == 0:
                entered_first.set()
                assert release_first.wait(2.0)

        c = _make_client(on_version=on_version, fail_event=fail_first if idx == 0 else None)
        made.append(c)
        return c

    telemetry = ClusterTelemetry(client_factory=factory)
    exc_box: list[BaseException] = []

    def first_poll():
        try:
            telemetry.poll_once()
        except BaseException as exc:
            exc_box.append(exc)

    t1 = threading.Thread(target=first_poll)
    t1.start()
    assert entered_first.wait(2.0)

    # Simulate replacement happening before t1 unwinds into its except handler.
    telemetry.close()
    snap = telemetry.poll_once()
    assert snap.build == "b1"
    assert len(made) == 2 and made[1].closed is False

    release_first.set()
    t1.join(timeout=2.0)
    assert len(exc_box) == 1 and isinstance(exc_box[0], ConnectionError)
    # Replacement client must remain alive because t1 only drops if self._client is client.
    assert telemetry._client is made[1]
    assert made[1].closed is False
    telemetry.close()
    assert made[1].closed is True
