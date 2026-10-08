"""Locust 压测场景：持续请求 /api/health，用于性能测试与稳定性观察。

运行方式（项目根目录）：
    .venv/Scripts/python.exe -m locust -f scripts/locustfile_health.py \
        --host http://127.0.0.1:8765 --headless -u 8 -r 8 -t 3m \
        --csv artifacts/locust-health --html artifacts/locust-health.html
"""

from locust import HttpUser, constant, task


class HealthProbeUser(HttpUser):
    """无思考时间的持续请求，用于打满固定并发观察吞吐与延迟。"""

    wait_time = constant(0)

    @task
    def probe_health(self) -> None:
        with self.client.get(
            "/api/health",
            name="/api/health",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"unexpected status {response.status_code}")
