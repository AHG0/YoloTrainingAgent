"""GDSAgent 平台全流程只读核对探针.

对运行中的 API 执行分层核对：
  L0 基础设施：health/ready/system-status/openapi
  L1 无参 GET：全部列表与配置端点
  L2 带 ID GET：从 L1 响应中抽取真实 ID 再查详情
  L3 只读链路：各模块的静态/配置查询

所有调用均为 GET（只读），不产生业务副作用。结果写入 JSON 报告。
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "http://127.0.0.1:7000"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / ".workbuddy" / "platform_audit_readonly.json"

# (name, path, expected_top_type) —— expected_top_type: list/dict/any
L0_CHECKS = [
    ("health", "/api/health", "dict"),
    ("ready", "/api/ready", "dict"),
    ("system_status", "/api/system/status", "dict"),
    ("system_overview", "/api/system/overview", "dict"),
    ("openapi", "/openapi.json", "dict"),
    ("metrics", "/metrics", "any"),
]

L1_GET_PATHS = [
    "/api/active-sampler/results",
    "/api/agent-harness/version",
    "/api/agent-harness/cases",
    "/api/agent-harness/executions",
    "/api/alarms",
    "/api/autolabel/batches",
    "/api/autolabel/samples",
    "/api/autolabel/reviews",
    "/api/datasets",
    "/api/model-eval/versions",
    "/api/model-eval/metrics",
    "/api/model-eval/errors",
    "/api/model-eval/reports",
    "/api/reviews",
    "/api/trainer/runtime",
    "/api/trainer/jobs",
    "/api/training-agent/decision-space",
    "/api/training-agent/benchmarks",
    "/api/training-agent/campaigns",
    "/api/training-agent/runs",
    "/api/training-agent/experiments",
]

# 带必填查询参数的 GET 端点：参数值从实验记录中动态提取
PARAM_GET_TEMPLATES = [
    ("/api/training-agent/experiments/best",
     "/api/training-agent/experiments", ("task", "dataset_lineage_root")),
]

# 详情端点模板 -> (列表路径, 响应中取 id 的候选键)
DETAIL_TEMPLATES = [
    ("/api/agent-harness/cases/{id}", "/api/agent-harness/cases", ("case_id", "id")),
    ("/api/agent-harness/executions/{id}", "/api/agent-harness/executions", ("execution_id", "id")),
    ("/api/alarms/{id}", "/api/alarms", ("alarm_id", "id")),
    ("/api/autolabel/batches/{id}", "/api/autolabel/batches", ("batch_id", "id")),
    ("/api/autolabel/samples/{id}", "/api/autolabel/samples", ("sample_id", "id")),
    ("/api/datasets/{id}", "/api/datasets", ("dataset_id", "id")),
    ("/api/model-eval/versions/{id}", "/api/model-eval/versions", ("version_id", "id")),
    ("/api/trainer/jobs/{id}", "/api/trainer/jobs", ("job_id", "id")),
    ("/api/training-agent/benchmarks/{id}", "/api/training-agent/benchmarks", ("benchmark_id", "id")),
    ("/api/training-agent/campaigns/{id}", "/api/training-agent/campaigns", ("campaign_id", "id")),
    ("/api/training-agent/runs/{id}", "/api/training-agent/runs", ("run_id", "id")),
    ("/api/training-agent/experiments/{id}", "/api/training-agent/experiments", ("experiment_id", "id")),
]


def call(path: str, timeout: int = 60) -> dict:
    start = time.monotonic()
    try:
        req = urllib.request.Request(BASE + path, headers={"User-Agent": "platform-audit/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = exc.code
    except Exception as exc:  # noqa: BLE001
        return {"path": path, "status": None, "error": f"{type(exc).__name__}: {exc}",
                "elapsed_ms": round((time.monotonic() - start) * 1000, 1)}
    result = {"path": path, "status": status,
              "elapsed_ms": round((time.monotonic() - start) * 1000, 1)}
    try:
        result["body"] = json.loads(raw)
    except json.JSONDecodeError:
        result["body"] = raw[:500]
    return result


def extract_items(body: object) -> list[dict]:
    if isinstance(body, list):
        return [x for x in body if isinstance(x, dict)]
    if isinstance(body, dict):
        for key in ("items", "data", "results", "records", "runs", "jobs", "datasets",
                    "cases", "executions", "alarms", "batches", "samples", "reviews",
                    "versions", "metrics", "errors", "benchmarks", "campaigns",
                    "experiments", "rows"):
            value = body.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
    return []


def pick_id(item: dict, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = item.get(key)
        if value is not None and str(value) not in {"", "None"}:
            return str(value)
    return None


def summarize(body: object) -> object:
    items = extract_items(body)
    if items:
        return {"count": len(items), "sample_keys": sorted(items[0].keys())[:12]}
    if isinstance(body, dict):
        return {"keys": sorted(body.keys())[:15]}
    if isinstance(body, str):
        return {"text": body[:120]}
    return {"raw": str(body)[:120]}


def main() -> int:
    report: dict = {"checked_at": datetime.now().isoformat(timespec="seconds"),
                    "base": BASE, "checks": [], "details": [], "issues": []}

    for name, path, expected in L0_CHECKS:
        r = call(path)
        r["name"] = name
        body = r.get("body")
        ok = r.get("status") == 200 and (expected == "any" or
             (expected == "dict" and isinstance(body, dict)))
        r["ok"] = bool(ok)
        r["summary"] = summarize(body)
        report["checks"].append(r)
        if not ok:
            report["issues"].append({"level": "L0", "path": path,
                                     "status": r.get("status"), "error": r.get("error")})

    list_cache: dict[str, list[dict]] = {}
    for path in L1_GET_PATHS:
        r = call(path)
        ok = r.get("status") == 200
        r["ok"] = bool(ok)
        r["summary"] = summarize(r.get("body"))
        report["checks"].append(r)
        if ok:
            list_cache[path] = extract_items(r.get("body"))
        else:
            report["issues"].append({"level": "L1", "path": path,
                                     "status": r.get("status"), "error": r.get("error")})

    from urllib.parse import urlencode

    for template, list_path, param_keys in PARAM_GET_TEMPLATES:
        items = list_cache.get(list_path, [])
        params = {}
        if items:
            for key in param_keys:
                if items[0].get(key) is not None:
                    params[key] = str(items[0][key])
        if len(params) != len(param_keys):
            report["details"].append({"path": template, "skipped": True,
                                      "reason": f"cannot derive {param_keys} from {list_path}"})
            continue
        path = template + "?" + urlencode(params)
        r = call(path)
        ok = r.get("status") == 200
        r["ok"] = bool(ok)
        r["summary"] = summarize(r.get("body"))
        report["details"].append(r)
        if not ok:
            report["issues"].append({"level": "L2", "path": path, "status": r.get("status"),
                                     "error": r.get("error")})

    for template, list_path, id_keys in DETAIL_TEMPLATES:
        items = list_cache.get(list_path, [])
        if not items:
            report["details"].append({"path": template, "skipped": True,
                                      "reason": f"no item from {list_path}"})
            continue
        item_id = pick_id(items[0], id_keys)
        if not item_id:
            report["details"].append({"path": template, "skipped": True,
                                      "reason": f"no id key {id_keys} in {sorted(items[0].keys())[:10]}"})
            continue
        path = template.replace("{id}", item_id)
        r = call(path)
        ok = r.get("status") == 200
        r["ok"] = bool(ok)
        r["from_list"] = list_path
        r["item_id"] = item_id
        r["summary"] = summarize(r.get("body"))
        report["details"].append(r)
        if not ok:
            report["issues"].append({"level": "L2", "path": path, "status": r.get("status"),
                                     "error": r.get("error"), "from_list": list_path})

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    total = len(report["checks"]) + len([d for d in report["details"] if not d.get("skipped")])
    passed = sum(1 for c in report["checks"] if c.get("ok")) + \
             sum(1 for d in report["details"] if d.get("ok"))
    print(f"PASS {passed}/{total}  ISSUES {len(report['issues'])}  REPORT {REPORT_PATH}")
    for issue in report["issues"]:
        print(f"  [{issue['level']}] {issue['path']} -> {issue.get('status')} {issue.get('error','')}")
    return 0 if not report["issues"] else 1


if __name__ == "__main__":
    sys.exit(main())
