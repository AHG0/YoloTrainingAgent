"""GDSAgent /api/health 基准压测：并发 httpx 客户端打满固定时长，输出 RPS 与延迟分位。"""

import asyncio
import json
import statistics
import sys
import time

import httpx

BASE_URL = "http://127.0.0.1:8765"
DURATION_S = 10.0
CONCURRENCY = 16


async def worker(client: httpx.AsyncClient, stop_at: float, latencies: list) -> None:
    while time.perf_counter() < stop_at:
        t0 = time.perf_counter()
        resp = await client.get(f"{BASE_URL}/api/health")
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if resp.status_code != 200:
            sys.stdout.write(f"non-200: {resp.status_code}\n")


async def main() -> None:
    limits = httpx.Limits(max_connections=CONCURRENCY * 2)
    timeout = httpx.Timeout(5.0)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        # 预热
        for _ in range(20):
            await client.get(f"{BASE_URL}/api/health")

        latencies: list = []
        stop_at = time.perf_counter() + DURATION_S
        t0 = time.perf_counter()
        async with asyncio.TaskGroup() as tg:
            for _ in range(CONCURRENCY):
                tg.create_task(worker(client, stop_at, latencies))
        elapsed = time.perf_counter() - t0

    latencies.sort()
    n = len(latencies)
    result = {
        "concurrency": CONCURRENCY,
        "duration_s": round(elapsed, 2),
        "total_requests": n,
        "rps": round(n / elapsed, 1),
        "avg_ms": round(statistics.fmean(latencies), 2),
        "p50_ms": round(latencies[int(n * 0.50)], 2),
        "p95_ms": round(latencies[int(n * 0.95)], 2),
        "p99_ms": round(latencies[min(int(n * 0.99), n - 1)], 2),
        "max_ms": round(latencies[-1], 2),
    }
    print(json.dumps(result, ensure_ascii=False, indent=1))
    with open("artifacts/loadtest-health-result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


asyncio.run(main())
