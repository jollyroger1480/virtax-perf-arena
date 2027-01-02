"""Command line interface: status, demo, variance, canary, gate, bench-virtax, serve and cleanup."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from virtax_arena import __version__
from virtax_arena.models import (
    ArenaConfig,
    ArenaReport,
    CanaryResult,
    ClusterSnapshot,
    PatchSpec,
)
from virtax_arena.telemetry import (
    ARENA_RESULT_FILE,
    VARIANCE_RESULT_FILE,
    ClusterTelemetry,
    to_jsonable,
    write_json,
)

GATE_RESULT_FILE = "latest_gate.json"
CANARY_RESULT_FILE = "latest_canary.json"
VIRTAX_BENCH_RESULT_FILE = "latest_virtax_bench.json"
_SKIP_REPO_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    ".tox",
    ".virtax-state",
})
_SKIP_REPO_SUFFIXES = frozenset({".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx"})
_SKIP_REPO_NAMES = frozenset({".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"})


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _nonneg_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _nonneg_float(text: str) -> float:
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return value


def _parse_scales(text: str) -> tuple[int, ...]:
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise argparse.ArgumentTypeError("must be a comma-separated list of positive integers")
    scales: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid scale {part!r}: must be a positive integer") from exc
        if value < 1:
            raise argparse.ArgumentTypeError(f"scale {value} must be at least 1")
        scales.append(value)
    return tuple(scales)


def _bytes(value: int | None) -> str:
    if value is None:
        return "-"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TiB"


def _num(value: float | None, digits: int = 1, suffix: str = "") -> str:
    if value is None or math.isnan(value):
        return "-"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}{suffix}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(row[i])) for row in [headers, *rows]) for i in range(len(headers))]
    lines = [headers, ["-" * w for w in widths], *rows]
    return "\n".join(
        "  ".join(str(cell).ljust(w) for cell, w in zip(line, widths)).rstrip() for line in lines
    )


def format_status(snap: ClusterSnapshot) -> str:
    parts = [
        f"Cluster   {snap.api}",
        f"Build     {snap.build}",
        f"Workers   {snap.workers} ({snap.cpus_total} CPUs)",
        f"Memory    {_bytes(snap.memory_used_bytes)} / {_bytes(snap.memory_total_bytes)}",
        f"Pool      {_bytes(snap.pool_used_bytes)} / {_bytes(snap.pool_total_bytes)}",
        f"Machines  {snap.machines_running} running / {snap.machines_total} total",
        f"Points    {snap.points_count}",
        f"Disks     {snap.disks_count}",
    ]
    sections = ["\n".join(parts)]
    if snap.nodes:
        rows = [
            [
                n["name"] + (" *" if n.get("leader") else ""),
                n["role"],
                n["at"],
                n.get("health") or "-",
                str(n["cpus"]) if n.get("cpus") is not None else "-",
                _bytes(n.get("memory_total")),
            ]
            for n in snap.nodes
        ]
        table = _table(["NODE", "ROLE", "ADDRESS", "HEALTH", "CPUS", "MEMORY"], rows)
        sections.append(table + "\n(* = leader)")
    if snap.machines:
        rows = [
            [m["id"], m["name"] or "-", m["phase"], str(m["cpus"]),
             _bytes(m["memory_bytes"]), m["worker"] or "-"]
            for m in snap.machines
        ]
        sections.append(_table(["MACHINE", "NAME", "PHASE", "CPUS", "MEMORY", "WORKER"], rows))
    if snap.points:
        rows = [
            [p["id"], p["name"] or "-", p["of"], "yes" if p["pinned"] else "no"]
            for p in snap.points
        ]
        sections.append(_table(["POINT", "NAME", "OF", "PINNED"], rows))
    return "\n\n".join(sections)


def format_report(report: ArenaReport) -> str:
    rows = []
    for r in report.results:
        stats = r.bench_stats
        rows.append([
            r.name,
            r.verdict.upper(),
            _num(r.fork_ms),
            _num(stats.median_ms if stats else None, 2),
            _num(stats.iqr_ms if stats else None, 2),
            _num(stats.cv_pct if stats else None, 1, "%"),
            _num(r.speedup_vs_baseline, 2, "x"),
        ])
    table = _table(
        ["CANDIDATE", "VERDICT", "FORK ms", "MEDIAN ms", "IQR ms", "CV", "SPEEDUP"], rows
    )
    cache_notes = []
    if report.point_cache_hit:
        cache_notes.append("point cache hit")
    elif report.oci_disk_reused:
        cache_notes.append("base disk reused")
    suffix = f" ({', '.join(cache_notes)})" if cache_notes else ""
    return (
        f"Arena {report.arena_id} on {report.cluster_api} ({report.cluster_build})\n"
        f"Golden boot {report.golden_boot_ms:.1f} ms, point capture "
        f"{report.point_capture_ms:.1f} ms, total {report.total_wall_ms / 1000:.1f} s{suffix}\n\n{table}"
    )


def _print_event(event: dict[str, Any]) -> None:
    """Progress goes to stderr so stdout stays clean for the result."""
    kind = event.get("event") or event.get("type") or "event"
    detail = event.get("message")
    if not detail:
        detail = " ".join(
            f"{k}={v}" for k, v in event.items()
            if k not in ("event", "type", "ts", "arena_id", "message")
        )
    print(f"[{kind}] {detail}", file=sys.stderr, flush=True)


def cmd_status(args: argparse.Namespace) -> int:
    telemetry = ClusterTelemetry()
    try:
        snap = telemetry.poll_once()
    finally:
        telemetry.close()
    print(json.dumps(to_jsonable(snap), indent=2) if args.json else format_status(snap))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from virtax_arena.engine import PatchArena, load_demo_suite

    config = ArenaConfig(
        image=args.image,
        cpus=args.cpus,
        memory_mib=args.memory,
        bench_runs=args.runs,
        max_concurrency=args.concurrency,
        use_point_cache=not args.no_point_cache,
        batch_bench=not args.no_batch_bench,
        single_exec=not args.no_single_exec,
        premake_disks=not args.no_premake_disks,
        interleave_ab=args.interleave,
        bench_slots=args.bench_slots,
        noise_floor_pct=args.noise_floor,
    )
    import virtax

    client = virtax.Client()
    try:
        seed_files, patches = load_demo_suite()
        report = PatchArena(
            client,
            config=config,
            on_event=_print_event,
            client_factory=virtax.Client,
            defer_teardown=not args.no_defer_teardown,
        ).run(seed_files, patches)
    finally:
        client.close()
    print(format_report(report))
    write_json(args.out, report)
    print(f"\nSaved {args.out}")
    return 0


def cmd_variance(args: argparse.Namespace) -> int:
    from virtax_arena.variance import format_variance_markdown, run_variance_benchmark

    config = ArenaConfig(
        image=args.image,
        memory_mib=args.memory,
        use_point_cache=not args.no_point_cache,
        batch_bench=not args.no_batch_bench,
        single_exec=not args.no_single_exec,
        premake_disks=not args.no_premake_disks,
    )
    import virtax

    client = virtax.Client()
    try:
        result = run_variance_benchmark(
            client,
            config=config,
            iterations=args.iterations,
            fork_trials=args.fork_trials,
        )
    finally:
        client.close()
    print(format_variance_markdown(result))
    write_json(args.out, result)
    print(f"\nSaved {args.out}")
    return 0


def cmd_canary(args: argparse.Namespace) -> int:
    from virtax_arena.variance import format_canary_markdown, run_aa_canary

    config = ArenaConfig(
        image=args.image,
        cpus=args.cpus,
        memory_mib=args.memory,
        warmup_runs=args.warmups,
        use_point_cache=not args.no_point_cache,
        premake_disks=not args.no_premake_disks,
        noise_floor_pct=args.noise_floor,
    )
    import virtax

    client = virtax.Client()
    try:
        result = run_aa_canary(
            client,
            config=config,
            iterations=args.iterations,
            noise_floor_pct=args.noise_floor,
        )
    finally:
        client.close()
    markdown = format_canary_markdown(result)
    print(markdown)
    write_json(args.out, result)
    md_out = args.md_out if args.md_out is not None else args.out.with_suffix(".md")
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(markdown, encoding="utf-8")
    print(f"\nSaved {args.out} and {md_out}")
    return 0


def _parse_cmd(raw: Any, label: str) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = shlex.split(raw)
        return parts or None
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return list(raw) or None
    raise ValueError(f"{label} must be a command string or list of strings")


def _resolve_relative(base: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else base / path


def _git_files(repo_dir: Path) -> list[Path]:
    """Files git tracks or would add, so ignored files such as keys stay out; empty outside a checkout."""
    command = ["git", "-C", str(repo_dir), "-c", "core.fsmonitor=false", "ls-files", "-coz", "--exclude-standard"]
    try:
        listed = subprocess.run(command, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [repo_dir / os.fsdecode(name) for name in listed.split(b"\0") if name]


def _collect_repo_files(repo_dir: Path) -> dict[str, bytes]:
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"repo directory not found: {repo_dir}")
    seed: dict[str, bytes] = {}
    for path in sorted(_git_files(repo_dir) or repo_dir.rglob("*")):
        # A link could bring in a file from outside the repository.
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(repo_dir)
        if any(part in _SKIP_REPO_DIRS for part in rel.parts[:-1]):
            continue
        if path.suffix.lower() in _SKIP_REPO_SUFFIXES or path.name in _SKIP_REPO_NAMES or path.name.startswith(".env."):
            continue
        seed[rel.as_posix()] = path.read_bytes()
    return seed


def _discover_patch_files(patch_dir: Path) -> list[Path]:
    if not patch_dir.is_dir():
        raise FileNotFoundError(f"patch directory not found: {patch_dir}")
    found = sorted(
        path for path in patch_dir.iterdir()
        if path.is_file() and path.suffix in {".patch", ".diff"}
    )
    if not found:
        raise ValueError(f"no *.patch or *.diff files found in {patch_dir}")
    return found


def _unique_candidate_name(stem: str, suffix: str, seen: set[str]) -> str:
    candidate = stem if stem not in seen else f"{stem}_{suffix.lstrip('.')}"
    counter = 2
    while candidate in seen:
        candidate = f"{stem}_{counter}"
        counter += 1
    seen.add(candidate)
    return candidate


def _load_gate_inputs(
    args: argparse.Namespace,
) -> tuple[ArenaConfig, Mapping[str, str | bytes], list[PatchSpec], list[str] | None]:
    has_spec = args.spec is not None
    has_patch_dir = args.patch_dir is not None
    if args.demo and (has_spec or has_patch_dir):
        raise ValueError("--demo cannot be combined with --spec or --patch-dir")
    if not (args.demo or has_spec or has_patch_dir):
        raise ValueError("specify one of --spec <arena.toml>, --patch-dir <dir>, or --demo")

    defaults = ArenaConfig()
    if args.demo:
        from virtax_arena.engine import load_demo_suite

        demo_files, demo_patches = load_demo_suite()
        config = ArenaConfig(
            image=args.image or defaults.image,
            cpus=args.cpus if args.cpus is not None else defaults.cpus,
            memory_mib=args.memory if args.memory is not None else defaults.memory_mib,
            max_concurrency=args.concurrency if args.concurrency is not None else defaults.max_concurrency,
            warmup_runs=args.warmups if args.warmups is not None else defaults.warmup_runs,
            bench_runs=args.runs if args.runs is not None else defaults.bench_runs,
            bench_slots=args.bench_slots if args.bench_slots is not None else defaults.bench_slots,
            use_point_cache=not args.no_point_cache,
            interleave_ab=args.interleave,
            noise_floor_pct=(
                args.noise_floor_pct if args.noise_floor_pct is not None else defaults.noise_floor_pct
            ),
        )
        return config, demo_files, demo_patches, None

    toml_data: dict[str, Any] = {}
    spec_base = Path.cwd()
    if has_spec:
        spec_path = Path(args.spec).expanduser()
        if not spec_path.is_file():
            raise FileNotFoundError(f"spec file not found: {spec_path}")
        toml_data = tomllib.loads(spec_path.read_text(encoding="utf-8"))
        spec_base = spec_path.parent

    arena_section = toml_data.get("arena")
    arena_cfg: dict[str, Any] = dict(toml_data)
    if isinstance(arena_section, dict):
        arena_cfg.update(arena_section)

    config = ArenaConfig(
        image=args.image or str(arena_cfg.get("image", defaults.image)),
        cpus=int(args.cpus if args.cpus is not None else arena_cfg.get("cpus", defaults.cpus)),
        memory_mib=int(
            args.memory if args.memory is not None else arena_cfg.get("memory_mib", defaults.memory_mib)
        ),
        workdir=str(arena_cfg.get("workdir", defaults.workdir)),
        max_concurrency=int(
            args.concurrency
            if args.concurrency is not None
            else arena_cfg.get("max_concurrency", defaults.max_concurrency)
        ),
        warmup_runs=int(
            args.warmups if args.warmups is not None else arena_cfg.get("warmup_runs", defaults.warmup_runs)
        ),
        bench_runs=int(
            args.runs if args.runs is not None else arena_cfg.get("bench_runs", defaults.bench_runs)
        ),
        exec_timeout_sec=float(arena_cfg.get("exec_timeout_sec", defaults.exec_timeout_sec)),
        label_namespace=str(arena_cfg.get("label_namespace", defaults.label_namespace)),
        use_point_cache=(
            False if args.no_point_cache else bool(arena_cfg.get("use_point_cache", defaults.use_point_cache))
        ),
        batch_bench=bool(arena_cfg.get("batch_bench", defaults.batch_bench)),
        single_exec=bool(arena_cfg.get("single_exec", defaults.single_exec)),
        premake_disks=bool(arena_cfg.get("premake_disks", defaults.premake_disks)),
        interleave_ab=(
            True if args.interleave else bool(arena_cfg.get("interleave_ab", defaults.interleave_ab))
        ),
        bench_slots=int(
            args.bench_slots if args.bench_slots is not None else arena_cfg.get("bench_slots", defaults.bench_slots)
        ),
        noise_floor_pct=float(
            args.noise_floor_pct
            if args.noise_floor_pct is not None
            else arena_cfg.get("noise_floor_pct", defaults.noise_floor_pct)
        ),
    )

    setup_cmd = _parse_cmd(args.setup_cmd, "--setup-cmd")
    if setup_cmd is None:
        setup_cmd = _parse_cmd(toml_data.get("setup_cmd"), "setup_cmd")
    test_cmd = _parse_cmd(args.test_cmd, "--test-cmd")
    if test_cmd is None:
        test_cmd = _parse_cmd(toml_data.get("test_cmd"), "test_cmd")
    bench_cmd = _parse_cmd(args.bench_cmd, "--bench-cmd")
    if bench_cmd is None:
        bench_cmd = _parse_cmd(toml_data.get("bench_cmd"), "bench_cmd")

    seed_files: dict[str, str | bytes] = {}
    repo_raw = args.repo if args.repo is not None else toml_data.get("repo", toml_data.get("target_dir"))
    if repo_raw is not None:
        repo_path = (
            Path(args.repo).expanduser()
            if args.repo is not None
            else _resolve_relative(spec_base, repo_raw)
        )
        seed_files.update(_collect_repo_files(repo_path))

    raw_files = toml_data.get("files")
    if isinstance(raw_files, dict):
        for target_rel, src_rel in raw_files.items():
            seed_files[str(target_rel)] = _resolve_relative(spec_base, src_rel).read_bytes()

    if not seed_files:
        raise ValueError("no seed files found; provide --repo <path> or repo/files in --spec")

    patches: list[PatchSpec] = []
    if has_patch_dir:
        if not bench_cmd:
            raise ValueError("--patch-dir requires --bench-cmd (or bench_cmd in --spec)")
        patch_files = _discover_patch_files(Path(args.patch_dir).expanduser())
        seen_names = {"baseline"}
        patches.append(
            PatchSpec(
                name="baseline",
                test_cmd=list(test_cmd) if test_cmd else None,
                bench_cmd=list(bench_cmd),
                description="Unpatched baseline repository.",
            )
        )
        for patch_file in patch_files:
            name = _unique_candidate_name(patch_file.stem, patch_file.suffix, seen_names)
            patches.append(
                PatchSpec(
                    name=name,
                    patch_diff=patch_file.read_text(encoding="utf-8"),
                    test_cmd=list(test_cmd) if test_cmd else None,
                    bench_cmd=list(bench_cmd),
                    description=f"Patch from {patch_file.name}",
                )
            )
        return config, seed_files, patches, setup_cmd

    raw_candidates = toml_data.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("--spec must define at least one [[candidates]] entry or be paired with --patch-dir")
    for entry in raw_candidates:
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ValueError("each [[candidates]] entry requires a non-empty name")
        patch_diff = str(entry.get("patch_diff", ""))
        if entry.get("patch_file"):
            patch_diff = _resolve_relative(spec_base, entry["patch_file"]).read_text(encoding="utf-8")
        cand_files: dict[str, str] = {}
        raw_cand_files = entry.get("files")
        if isinstance(raw_cand_files, dict):
            for target_rel, src_rel in raw_cand_files.items():
                cand_files[str(target_rel)] = _resolve_relative(spec_base, src_rel).read_text(encoding="utf-8")
        cand_setup = _parse_cmd(entry.get("setup_cmd"), f"candidates.{entry['name']}.setup_cmd")
        cand_test = _parse_cmd(entry.get("test_cmd"), f"candidates.{entry['name']}.test_cmd")
        cand_bench = _parse_cmd(entry.get("bench_cmd"), f"candidates.{entry['name']}.bench_cmd")
        effective_bench = cand_bench if cand_bench is not None else (list(bench_cmd) if bench_cmd else [])
        patches.append(
            PatchSpec(
                name=str(entry["name"]),
                files=cand_files,
                patch_diff=patch_diff,
                setup_cmd=cand_setup,
                test_cmd=cand_test if cand_test is not None else (list(test_cmd) if test_cmd else None),
                bench_cmd=effective_bench,
                description=str(entry.get("description", "")),
            )
        )
    return config, seed_files, patches, setup_cmd


def _canary_check_from_result(result: CanaryResult) -> Any:
    from virtax_arena.gate import CanaryCheck

    return CanaryCheck(
        delta_pct=result.delta_pct,
        cv_a=result.cv_a,
        cv_b=result.cv_b,
        max_cv=max(result.cv_a, result.cv_b),
        resolution_pct=result.recommended_noise_floor_pct,
        noisy=result.noisy,
        reason="; ".join(result.warnings) if result.warnings else "",
    )


def format_gate_decisions(decisions: Sequence[Any], canary_check: Any = None) -> str:
    lines: list[str] = []
    if canary_check is not None:
        state = "NOISY" if canary_check.noisy else "CLEAN"
        lines.append(
            f"A/A Canary  {state} (delta={canary_check.delta_pct:+.2f}%, "
            f"max_cv={canary_check.max_cv:.2f}%, res={canary_check.resolution_pct:.2f}%)"
        )
    rows = [
        [
            d.candidate_name,
            str(d.verdict),
            d.stage_reached,
            _num(d.speedup_pct, 2, "%"),
            _num(d.resolution_pct, 2, "%"),
            "ok" if d.checksum_ok else "MISMATCH",
            d.reason,
        ]
        for d in decisions
    ]
    if rows:
        lines.append(
            _table(["CANDIDATE", "VERDICT", "STAGE", "SPEEDUP", "RESOLUTION", "CHECKSUM", "REASON"], rows)
        )
    else:
        lines.append("No candidate decisions.")
    return "\n\n".join(lines)


def cmd_gate(args: argparse.Namespace) -> int:
    config, seed_files, patches, setup_cmd = _load_gate_inputs(args)

    from virtax_arena.engine import PatchArena
    from virtax_arena.gate import decision_to_dict, evaluate_gate_decision, format_gate_markdown

    canary_result: CanaryResult | None = None
    canary_check: Any = None
    import virtax

    client = virtax.Client()
    try:
        if args.canary_samples > 0:
            from virtax_arena.variance import run_aa_canary

            canary_result = run_aa_canary(
                client,
                config=config,
                iterations=args.canary_samples,
                noise_floor_pct=config.noise_floor_pct,
            )
            canary_check = _canary_check_from_result(canary_result)
        report = PatchArena(
            client,
            config=config,
            on_event=_print_event,
            client_factory=virtax.Client,
            defer_teardown=not args.no_defer_teardown,
        ).run(seed_files, patches, setup_cmd=setup_cmd)
    finally:
        client.close()

    if not report.results:
        decisions = []
        baseline_name = ""
    else:
        named_baseline = next((r for r in report.results if r.name == "baseline"), None)
        if named_baseline is not None and (named_baseline.status != "pass" or named_baseline.bench_stats is None):
            detail = f": {named_baseline.error}" if named_baseline.error else ""
            print(
                f"virtax-arena: baseline candidate failed ({named_baseline.status}){detail}",
                file=sys.stderr,
            )
            return 1
        passing = [r for r in report.results if r.status == "pass" and r.bench_stats is not None]
        baseline = next(
            (r for r in passing if r.name == "baseline"),
            passing[0] if passing else None,
        )
        if baseline is None:
            print("virtax-arena: no passing candidate with benchmark stats to use as baseline", file=sys.stderr)
            return 1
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

    saved: list[Path] = []
    write_json(args.out, payload)
    saved.append(args.out)
    latest_gate = args.out.parent / GATE_RESULT_FILE
    if args.out.name != GATE_RESULT_FILE and args.out.parent.name == "results":
        write_json(latest_gate, payload)
        saved.append(latest_gate)
    if canary_result is not None:
        latest_canary = args.out.parent / CANARY_RESULT_FILE
        write_json(latest_canary, canary_result)
        saved.append(latest_canary)
    if args.md is not None:
        md_text = format_gate_markdown(decisions, canary=canary_check)
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md_text, encoding="utf-8")
        saved.append(args.md)

    print(format_gate_decisions(decisions, canary_check=canary_check))
    print("\nSaved " + ", ".join(str(p) for p in saved))
    return 0


def cmd_bench_virtax(args: argparse.Namespace) -> int:
    from virtax_arena.virtax_bench import format_virtax_bench_markdown, run_virtax_benchmark

    config = ArenaConfig(
        image=args.image,
        cpus=args.cpus,
        memory_mib=args.memory,
        use_point_cache=not args.no_point_cache,
    )
    import virtax

    client = virtax.Client()
    try:
        report = run_virtax_benchmark(
            client,
            config=config,
            scales=args.scales,
            client_factory=virtax.Client,
        )
    finally:
        client.close()
    write_json(args.out, report)
    markdown = format_virtax_bench_markdown(report)
    md_path = args.md if args.md is not None else args.out.with_suffix(".md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Saved {args.out} and {md_path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from virtax_arena.server import create_app

    app = create_app(results_dir=args.results_dir, poll_interval_sec=args.poll_sec, host=args.host)
    # Open event streams never finish by themselves, so shutdown needs a bound.
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=3)
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    from virtax_arena.engine import PatchArena

    import virtax

    client = virtax.Client()
    try:
        config = ArenaConfig(label_namespace=args.namespace)
        arena = PatchArena(client, config=config)
        removed = arena.cleanup(purge_cache=True) if args.purge_cache else arena.cleanup()
    finally:
        client.close()
    summary = ", ".join(f"{kind}: {count}" for kind, count in removed.items())
    print(f"Cleaned up namespace {args.namespace} ({summary or 'nothing to remove'})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="virtax-arena",
        description="Copy-on-write microVM patch evaluation arena for Virtax.",
        epilog="The cluster is taken from VIRTAX_API and VIRTAX_API_KEY.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Any, text: str) -> argparse.ArgumentParser:
        cmd = sub.add_parser(
            name, help=text, description=text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        cmd.set_defaults(handler=handler)
        return cmd

    status = add("status", cmd_status, "Show cluster version, nodes, totals, machines and points")
    status.add_argument("--json", action="store_true", help="print the raw snapshot as JSON")

    default_image = ArenaConfig().image
    demo = add("demo", cmd_demo, "Run the demo patch suite against the cluster")
    demo.add_argument("--image", default=default_image, help="OCI image for the golden microVM")
    demo.add_argument("--cpus", type=_positive_int, default=1, help="CPUs per microVM")
    demo.add_argument("--memory", "--memory-mib", dest="memory", type=_positive_int, default=512,
                      help="memory per microVM, MiB")
    demo.add_argument("--runs", type=_positive_int, default=5, help="timed runs per candidate")
    demo.add_argument("--concurrency", type=_positive_int, default=2, help="parallel forks")
    demo.add_argument("--bench-slots", type=_positive_int, default=1,
                      help="max concurrent benchmark measurements")
    demo.add_argument("--noise-floor", type=_nonneg_float, default=1.5,
                      help="minimum median delta percent required for a win/regression verdict")
    demo.add_argument("--no-point-cache", action="store_true",
                      help="bypass the persistent Point cache and remove the Point after the run")
    demo.add_argument("--no-batch-bench", action="store_true",
                      help="run each benchmark iteration in its own exec call")
    demo.add_argument("--no-single-exec", action="store_true",
                      help="use separate exec calls for apply, test and bench instead of the baked driver")
    demo.add_argument("--no-premake-disks", action="store_true",
                      help="disable parallel pre-copying of fork boot disks after Point capture")
    demo.add_argument("--no-defer-teardown", action="store_true",
                      help="destroy each fork immediately instead of after all bench windows finish")
    demo.add_argument("--interleave", action="store_true",
                      help="alternate baseline and candidate benchmark samples (A B A B...)")
    demo.add_argument("--out", type=Path, default=Path("results") / ARENA_RESULT_FILE,
                      help="result file")

    variance = add("variance", cmd_variance, "Compare Virtax and bare-metal timing variance")
    variance.add_argument("--image", default=default_image, help="OCI image for the guest microVM")
    variance.add_argument("--memory", "--memory-mib", dest="memory", type=_positive_int, default=512,
                          help="memory per microVM, MiB")
    variance.add_argument("--iterations", type=_positive_int, default=7, help="timed iterations")
    variance.add_argument("--fork-trials", type=_positive_int, default=3,
                          help="timed CoW forks")
    variance.add_argument("--no-point-cache", action="store_true",
                          help="bypass the persistent Point cache and remove the Point after the run")
    variance.add_argument("--no-batch-bench", action="store_true",
                          help="run each guest iteration in its own exec call")
    variance.add_argument("--no-single-exec", action="store_true",
                          help="disable the baked single-exec driver flag")
    variance.add_argument("--no-premake-disks", action="store_true",
                          help="disable parallel pre-copying of fork boot disks")
    variance.add_argument("--out", type=Path, default=Path("results") / VARIANCE_RESULT_FILE,
                          help="result file")

    canary = add("canary", cmd_canary, "Run an interleaved A/A baseline noise canary on two forks")
    canary.add_argument("--image", default=default_image, help="OCI image for the guest microVM")
    canary.add_argument("--cpus", type=_positive_int, default=1, help="CPUs per microVM")
    canary.add_argument("--memory", "--memory-mib", dest="memory", type=_positive_int, default=512,
                        help="memory per microVM, MiB")
    canary.add_argument("--iterations", type=_positive_int, default=15, help="interleaved A/A sample pairs")
    canary.add_argument("--warmups", type=_nonneg_int, default=1, help="unmeasured warmup runs per fork")
    canary.add_argument("--noise-floor", type=_nonneg_float, default=1.5,
                        help="maximum allowed A/A median delta percent before marking window noisy")
    canary.add_argument("--no-point-cache", action="store_true",
                        help="bypass the persistent Point cache and remove the Point after the run")
    canary.add_argument("--no-premake-disks", action="store_true",
                        help="disable parallel pre-copying of fork boot disks")
    canary.add_argument("--out", type=Path, default=Path("results") / "latest_canary.json",
                        help="JSON result file")
    canary.add_argument("--md-out", type=Path, default=None,
                        help="Markdown summary path (defaults to --out with .md suffix)")

    gate = add("gate", cmd_gate, "Test and benchmark candidates, then decide which to promote")
    gate.add_argument("--spec", type=Path, default=None, help="TOML arena specification file")
    gate.add_argument("--patch-dir", type=Path, default=None,
                      help="directory of *.patch / *.diff files")
    gate.add_argument("--demo", action="store_true",
                      help="run the built-in demo suite through the gate")
    gate.add_argument("--repo", type=Path, default=None,
                      help="repository directory to seed into the golden microVM")
    gate.add_argument("--setup-cmd", default=None, help="golden setup command (shell string)")
    gate.add_argument("--test-cmd", default=None, help="correctness test command (shell string)")
    gate.add_argument("--bench-cmd", default=None, help="benchmark command (shell string)")
    gate.add_argument("--image", default=None, help="OCI image override for the golden microVM")
    gate.add_argument("--cpus", type=_positive_int, default=None, help="CPUs per microVM")
    gate.add_argument("--memory", "--memory-mib", dest="memory", type=_positive_int, default=None,
                      help="memory per microVM, MiB")
    gate.add_argument("--runs", type=_positive_int, default=None, help="timed runs per candidate")
    gate.add_argument("--warmups", type=_nonneg_int, default=None, help="unmeasured warmup runs per candidate")
    gate.add_argument("--concurrency", type=_positive_int, default=None, help="parallel forks")
    gate.add_argument("--bench-slots", type=_positive_int, default=None,
                      help="max concurrent benchmark measurements")
    gate.add_argument("--canary-samples", type=_nonneg_int, default=0,
                      help="run an A/A noise canary with this many interleaved pairs first (0 disables)")
    gate.add_argument("--noise-floor-pct", "--noise-floor", dest="noise_floor_pct",
                      type=_nonneg_float, default=None,
                      help="minimum speedup/delta percent before promoting or flagging noisy")
    gate.add_argument("--interleave", action="store_true",
                      help="alternate baseline and candidate benchmark samples (A B, B A...)")
    gate.add_argument("--no-point-cache", action="store_true",
                      help="bypass the persistent Point cache and remove the Point after the run")
    gate.add_argument("--no-defer-teardown", action="store_true",
                      help="destroy each fork immediately instead of after all bench windows finish")
    gate.add_argument("--out", type=Path, default=Path("results") / GATE_RESULT_FILE,
                      help="JSON gate result file")
    gate.add_argument("--md", type=Path, default=None, help="optional Markdown summary path")

    bench = add(
        "bench-virtax",
        cmd_bench_virtax,
        "Run Virtax virtualization timing, determinism, and concurrent fork scaling benchmark",
    )
    bench.add_argument("--scales", type=_parse_scales, default=(1, 2),
                       help="comma-separated concurrent fork counts (e.g. 1,2,4)")
    bench.add_argument("--cpus", type=_positive_int, default=1, help="CPUs per microVM")
    bench.add_argument("--memory", "--memory-mib", dest="memory", type=_positive_int, default=512,
                       help="memory per microVM, MiB")
    bench.add_argument("--image", default=default_image, help="OCI image for the guest microVM")
    bench.add_argument("--no-point-cache", action="store_true",
                       help="bypass the persistent Point cache and remove the Point after the run")
    bench.add_argument("--out", type=Path, default=Path("results") / VIRTAX_BENCH_RESULT_FILE,
                       help="JSON result file")
    bench.add_argument("--md", type=Path, default=None,
                       help="Markdown report path (defaults to --out with .md suffix)")

    serve = add("serve", cmd_serve, "Serve the live dashboard")
    serve.add_argument("--host", default="127.0.0.1", help="address to bind")
    serve.add_argument("--port", type=int, default=8740, help="port to bind")
    serve.add_argument("--results-dir", type=Path, default=Path("results"),
                       help="where results are loaded from and saved to")
    serve.add_argument("--poll-sec", type=_positive_float, default=2.0,
                       help="seconds between cluster polls")

    cleanup = add("cleanup", cmd_cleanup, "Remove leftover arena machines and points")
    cleanup.add_argument("--namespace", default="virtax-perf-arena", help="label namespace")
    cleanup.add_argument("--purge-cache", action="store_true",
                         help="also remove cached Points and pristine base OCI disks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"virtax-arena: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
