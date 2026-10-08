"""Long-run stability probe for the public health endpoint.

Unlike bench_health.py (short burst capacity probe), this script runs for
several minutes at a steady concurrency and watches for the two classic
stability failures: latency drift (P95 climbing over time) and resource
growth (RSS / handle count creeping up window over window).

Usage:
    python scripts/stability_health.py [--duration 180] [--concurrency 8]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx
import psutil

BASE_URL = os.environ.get("BENCH_BASE_URL", "http://127.0.0.1:8765")
TARGET = "/api/health"
WINDOW_SECONDS = 10


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


async def _worker(client: httpx.AsyncClient, stop_at: float, latencies: list[float], errors: list[str]) -> None:
    while time.perf_counter() < stop_at:
        started = time.perf_counter()
        try:
            response = await client.get(TARGET)
            if response.status_code != 200:
                errors.append(f"HTTP {response.status_code}")
        except Exception as exc:  # noqa: BLE001 - probe reports every failure mode
            errors.append(type(exc).__name__)
        else:
            latencies.append((time.perf_counter() - started) * 1000)


def _sample_process(proc: psutil.Process) -> dict[str, float]:
    with proc.oneshot():
        memory = proc.memory_info()
        return {
            "rss_mb": round(memory.rss / 1024 / 1024, 1),
            "handles": float(proc.num_handles() if hasattr(proc, "num_handles") else -1),
            "threads": float(proc.num_threads()),
        }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=180, help="total run time in seconds")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    # Resolve the uvicorn process we started so we can watch its resources.
    # Guard against two traps that silently produce garbage samples:
    #   1. bash wrappers carry the whole command line, so they "match" on the port;
    #   2. inline `python -c` helpers (including this script's own inspectors) carry
    #      the app path as source text. Require a real python module invocation.
    proc = None
    for candidate in psutil.process_iter(["pid", "name", "cmdline"]):
        cmdline = candidate.info.get("cmdline") or []
        name = str(candidate.info.get("name") or "")
        joined = " ".join(cmdline)
        if not name.lower().startswith("python"):
            continue
        if "-c" in cmdline:  # inline script, not a server
            continue
        if "uvicorn" not in joined or "main:app" not in joined:
            continue
        if str(args.port) not in joined:
            continue
        proc = psutil.Process(candidate.info["pid"])
        break
    if proc is None:
        raise SystemExit(f"uvicorn on port {args.port} not found; start the API first")

    baseline = _sample_process(proc)
    if baseline["rss_mb"] < 50:
        raise SystemExit(
            f"refusing to trust a {baseline['rss_mb']}MB process as the API server "
            "(a loaded FastAPI app is >100MB); another instance may still hold the port"
        )
    print(f"monitoring pid={proc.pid} baseline rss={baseline['rss_mb']}MB threads={baseline['threads']:.0f}")

    base = f"http://127.0.0.1:{args.port}"
    windows: list[dict[str, object]] = []
    all_latencies: list[float] = []
    all_errors: list[str] = []

    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=10.0, limits=limits) as client:
        started = time.perf_counter()
        window_start = started
        window_latencies: list[float] = []
        window_errors = 0
        lock = asyncio.Lock()

        async def run_window(seconds: float) -> None:
            nonlocal window_latencies, window_errors
            latencies: list[float] = []
            errors: list[str] = []
            stop_at = time.perf_counter() + seconds
            await asyncio.gather(*[_worker(client, stop_at, latencies, errors) for _ in range(args.concurrency)])
            async with lock:
                window_latencies.extend(latencies)
                window_errors += len(errors)

        print(f"stability probe: {args.duration}s @ {args.concurrency} concurrency -> {base}{TARGET}")
        while time.perf_counter() - started < args.duration:
            await run_window(WINDOW_SECONDS)
            now = time.perf_counter()
            elapsed = now - window_start
            sample = _sample_process(proc)
            window = {
                "elapsed_s": round(now - started, 1),
                "requests": len(window_latencies),
                "rps": round(len(window_latencies) / elapsed, 1),
                "errors": window_errors,
                "p50_ms": round(_percentile(window_latencies, 0.50), 1),
                "p95_ms": round(_percentile(window_latencies, 0.95), 1),
                "p99_ms": round(_percentile(window_latencies, 0.99), 1),
                **sample,
            }
            windows.append(window)
            all_latencies.extend(window_latencies)
            all_errors.extend(["err"] * window_errors)
            print(
                f"  t={window['elapsed_s']:>6}s  req={window['requests']:>5}  "
                f"rps={window['rps']:>6}  p95={window['p95_ms']:>6}ms  "
                f"rss={sample['rss_mb']:>7}MB  handles={sample['handles']:>6.0f}  err={window_errors}"
            )
            window_latencies = []
            window_errors = 0
            window_start = now

    total = len(all_latencies)
    duration = time.perf_counter() - started
    first, last = windows[0], windows[-1]
    summary = {
        "target": f"{base}{TARGET}",
        "duration_s": round(duration, 1),
        "concurrency": args.concurrency,
        "total_requests": total,
        "error_count": len(all_errors),
        "error_rate_pct": round(len(all_errors) / total * 100, 3) if total else 0.0,
        "overall_rps": round(total / duration, 1),
        "overall_p50_ms": round(_percentile(all_latencies, 0.50), 1),
        "overall_p95_ms": round(_percentile(all_latencies, 0.95), 1),
        "overall_p99_ms": round(_percentile(all_latencies, 0.99), 1),
        "rss_start_mb": first["rss_mb"],
        "rss_end_mb": last["rss_mb"],
        "rss_growth_mb": round(float(last["rss_mb"]) - float(first["rss_mb"]), 1),
        "handles_start": first["handles"],
        "handles_end": last["handles"],
        "handles_growth": float(last["handles"]) - float(first["handles"]),
        "p95_first_window_ms": first["p95_ms"],
        "p95_last_window_ms": last["p95_ms"],
        "windows": windows,
    }

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "stability-health-result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== summary ===")
    for key, value in summary.items():
        if key != "windows":
            print(f"  {key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())
