"""Evaluate GDSAgent with local keyless traces or optional Langfuse upload.

Modes:
  local-summary  Summarize local keyless traces and scores (no keys required).
  auth-check     Verify Langfuse credentials and host.
  replay         Record real persisted agent runs and release gate reports as
                 traces + objective scores (local by default, Langfuse if enabled).
  plan           Run plan-only agent evaluations on registered dataset IDs;
                 local loop by default, ``langfuse.run_experiment`` if enabled.
  serve          Serve a read-only local trace viewer (keyless, Langfuse-compatible
                 trace / observation / score model; not the official Langfuse UI).

Examples:
  python scripts/langfuse_agent_eval.py replay --limit 20
  python scripts/langfuse_agent_eval.py local-summary
  python scripts/langfuse_agent_eval.py serve --port 8899
  python scripts/langfuse_agent_eval.py plan --dataset-id ds_xxx --task water_leak \
      --experiment-name "planner-qwen3-4b"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configure_storage(storage: str | None) -> None:
    """Select the store backend before importing any module that reads settings."""
    if storage:
        os.environ["STORAGE_BACKEND"] = storage


def collect_replay_cases(limit: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from backend.app.stores import model_eval_report_store, training_agent_run_store

    runs = [item.model_dump(mode="json") for item in training_agent_run_store.list()[:limit]]
    reports = [item.model_dump(mode="json") for item in model_eval_report_store.list()[:limit]]
    return runs, reports


def replay_scores(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "agent_run_succeeded": run["status"] != "failed",
        "tool_call_failures": float(
            sum(1 for call in run.get("tool_calls", []) if call.get("outcome") == "failed")
        ),
    }


def report_scores(report: dict[str, Any]) -> dict[str, Any]:
    comparison = report.get("version_comparison") or {}
    return {
        "gate_decision": report.get("deployment_decision") or "unknown",
        "candidate_wins": bool(comparison.get("candidate_wins")),
        "map50_95_delta": float((comparison.get("metric_deltas") or {}).get("map50_95_delta", 0.0)),
        "release_blind_protocol": bool((report.get("audit") or {}).get("holdout_blind")),
    }


def replay(runs: list[dict[str, Any]], reports: list[dict[str, Any]]) -> dict[str, int]:
    """Upload real historical records to Langfuse with deterministic trace ids."""
    from backend.app import observability_langfuse as lf

    for run in runs:
        trace_id = lf.trace_id_for(run["run_id"])
        request = run.get("request") or {}
        runtime = run.get("runtime_version") or {}
        with lf.observation(
            "agent_eval.replay_run",
            as_type="agent",
            trace_id=trace_id,
            input={"run_id": run["run_id"], "request": request},
            output={"status": run["status"], "plan": run.get("plan"), "error": run.get("error")},
            metadata={
                "run_id": run["run_id"],
                "mode": str(request.get("mode", "")),
                "source": "replay",
            },
            version=runtime.get("context_builder_version"),
        ):
            for name, value in replay_scores(run).items():
                lf.score(trace_id=trace_id, name=name, value=value)

    for report in reports:
        trace_id = lf.trace_id_for(report["report_id"])
        with lf.observation(
            "agent_eval.replay_release_gate",
            as_type="evaluator",
            trace_id=trace_id,
            input={
                "report_id": report["report_id"],
                "candidate_version_id": report.get("candidate_version_id"),
                "base_version_id": report.get("base_version_id"),
                "holdout_dataset_id": report.get("holdout_dataset_id"),
            },
            output={"decision": report.get("deployment_decision"), "gate_reasons": report.get("gate_reasons", [])},
            metadata={"report_id": report["report_id"], "source": "replay"},
        ):
            for name, value in report_scores(report).items():
                lf.score(trace_id=trace_id, name=name, value=value)

    lf.flush()
    return {"runs": len(runs), "reports": len(reports)}


def plan_evaluations(output: dict[str, Any]) -> list[tuple[str, float | str | bool]]:
    """Objective plan scores shared by local and Langfuse experiments."""
    return [
        ("plan_succeeded", output["status"] == "planned"),
        (
            "tool_call_failures",
            float(sum(1 for call in output["tool_calls"] if call["outcome"] == "failed")),
        ),
        ("llm_planner_used", output["planner"] != "deterministic"),
    ]


def _run_plan_case(task: str, dataset_id: str) -> dict[str, Any]:
    from backend.app.models.training_agent import TrainingAgentRequest
    from backend.app.services.agents.training_agent import run_training_agent

    run = run_training_agent(
        TrainingAgentRequest(task=task, dataset_id=dataset_id, mode="plan")
    )
    return {
        "run_id": run.run_id,
        "status": run.status,
        "planner": run.plan.planner if run.plan else "",
        "tool_calls": [call.model_dump(mode="json") for call in run.tool_calls],
        "error": run.error,
    }


def run_local_plan_experiment(
    *,
    name: str,
    run_name: str | None,
    dataset_ids: list[str],
    task: str,
) -> dict[str, Any]:
    """Run plan-only evaluations into local keyless traces."""
    from backend.app import observability_langfuse as lf

    results: list[dict[str, Any]] = []
    for dataset_id in dataset_ids:
        output = _run_plan_case(task, dataset_id)
        trace_id = lf.trace_id_for(f"{name}:{output['run_id']}")
        with lf.observation(
            "plan_experiment_item",
            as_type="evaluator",
            trace_id=trace_id,
            input={"task": task, "dataset_id": dataset_id, "experiment": name, "run_name": run_name},
            output=output,
            metadata={"experiment": name, "run_name": run_name, "source": "local_experiment"},
        ):
            for score_name, value in plan_evaluations(output):
                lf.score(trace_id=trace_id, name=score_name, value=value)
        results.append(output)
    lf.flush()
    return {"experiment": name, "run_name": run_name, "results": results}


def run_plan_experiment(
    *,
    name: str,
    run_name: str | None,
    dataset_ids: list[str],
    task: str,
) -> Any:
    """Run plan-only agent evaluations as a Langfuse experiment."""
    from langfuse import Evaluation

    from backend.app import observability_langfuse as lf

    client = lf.get_client()
    if client is None:
        raise RuntimeError("Langfuse is disabled; set LANGFUSE_ENABLED=true and API keys first")
    data = [{"input": {"task": task, "dataset_id": dataset_id}} for dataset_id in dataset_ids]

    def plan_task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        inp = item["input"]
        return _run_plan_case(inp["task"], inp["dataset_id"])

    def plan_evaluator(*, output: dict[str, Any], **kwargs: Any) -> list[Evaluation]:
        return [Evaluation(name=name, value=value) for name, value in plan_evaluations(output)]

    result = client.run_experiment(
        name=name,
        run_name=run_name,
        data=data,
        task=plan_task,
        evaluators=[plan_evaluator],
    )
    lf.flush()
    return result


VIEWER_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Local Traces · GDSAgent</title>
<style>
:root{--bg:#f7f8fa;--panel:#fff;--line:#e5e7eb;--txt:#1f2937;--muted:#6b7280;--accent:#4f46e5;--chip:#eef2ff;--ok:#15803d;--bad:#b91c1c}
*{box-sizing:border-box}body{margin:0;font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--bg);color:var(--txt)}
header{display:flex;align-items:center;gap:14px;padding:12px 18px;background:var(--panel);border-bottom:1px solid var(--line)}
header h1{font-size:15px;margin:0;font-weight:650}header .sub{color:var(--muted);font-size:12px}
header button{margin-left:auto;border:1px solid var(--line);background:#fff;border-radius:6px;padding:6px 12px;cursor:pointer}
.layout{display:grid;grid-template-columns:320px 1fr;min-height:calc(100vh - 49px)}
aside{background:var(--panel);border-right:1px solid var(--line);overflow:auto;max-height:calc(100vh - 49px)}
.aside-head{padding:10px 14px;border-bottom:1px solid var(--line);color:var(--muted);font-size:12px}
.trace{padding:10px 14px;border-bottom:1px solid var(--line);cursor:pointer}
.trace:hover{background:#f9fafb}.trace.sel{background:var(--chip);border-left:3px solid var(--accent);padding-left:11px}
.trace .id{font-family:ui-monospace,Consolas,monospace;font-size:12px;font-weight:600}
.trace .meta{color:var(--muted);font-size:11px;margin-top:3px}
main{padding:18px 22px;overflow:auto;max-height:calc(100vh - 49px)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:14px}
.card h2{margin:0 0 10px;font-size:14px;font-weight:650}
.kv{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.kv code{background:#f3f4f6;padding:2px 6px;border-radius:4px;font-size:12px}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;background:var(--chip);color:var(--accent);margin:2px 4px 2px 0}
.badge.ok{background:#dcfce7;color:var(--ok)}.badge.bad{background:#fee2e2;color:var(--bad)}
details.obs{border:1px solid var(--line);border-radius:6px;margin-bottom:8px;background:#fff}
details.obs>summary{padding:8px 12px;cursor:pointer;display:flex;gap:10px;align-items:center}
details.obs>summary .name{font-weight:600;font-family:ui-monospace,Consolas,monospace}
details.obs>summary .type{color:var(--accent);font-size:11px;background:var(--chip);padding:1px 6px;border-radius:4px}
details.obs>summary .time{margin-left:auto;color:var(--muted);font-size:11px}
.obs-body{padding:0 12px 12px}
.sec-title{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin:8px 0 4px}
pre{margin:0;background:#f8fafc;border:1px solid var(--line);border-radius:5px;padding:8px 10px;overflow:auto;max-height:280px;font:11px/1.45 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word}
.empty{color:var(--muted);padding:30px;text-align:center}
</style>
</head>
<body>
<header>
  <h1>Local Traces</h1>
  <span class="sub">GDSAgent · 零密钥本地 sink（Langfuse 兼容 trace / observation / score 模型）</span>
  <button id="refresh">刷新</button>
</header>
<div class="layout">
  <aside><div class="aside-head" id="count">加载中…</div><div id="list"></div></aside>
  <main id="detail"><div class="empty">选择左侧 trace 查看详情</div></main>
</div>
<script>
let traces = [], selected = null;
const fmt = v => typeof v === 'string' ? v : JSON.stringify(v, null, 2);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function load(){
  const r = await fetch('/api/traces'); traces = await r.json();
  if(!selected && traces.length) selected = traces[0].trace_id;
  render();
}
function render(){
  document.getElementById('count').textContent = `${traces.length} 条 trace · ${traces.reduce((a,t)=>a+t.observations.length,0)} observations · ${traces.reduce((a,t)=>a+Object.keys(t.scores||{}).length,0)} scores`;
  const list = document.getElementById('list');
  list.innerHTML = traces.map(t => {
    const names = [...new Set(t.observations.map(o=>o.name))].join(', ');
    return `<div class="trace ${t.trace_id===selected?'sel':''}" data-id="${t.trace_id}">
      <div class="id">${esc(t.trace_id)}</div>
      <div class="meta">${esc((t.created_at||'').replace('T',' ').slice(0,19))} · ${t.observations.length} obs · ${Object.keys(t.scores||{}).length} scores</div>
      <div class="meta">${esc(names.slice(0,80))}</div></div>`;
  }).join('') || '<div class="empty">暂无 trace</div>';
  list.querySelectorAll('.trace').forEach(el => el.onclick = () => { selected = el.dataset.id; render(); });
  const t = traces.find(x => x.trace_id === selected);
  const d = document.getElementById('detail');
  if(!t){ d.innerHTML = '<div class="empty">选择左侧 trace 查看详情</div>'; return; }
  const scores = Object.values(t.scores||{}).map(s => {
    const v = s.value; const cls = v === true || v === 1 ? 'ok' : v === false ? 'bad' : '';
    return `<span class="badge ${cls}">${esc(s.name)} = ${esc(fmt(v))}</span>`;
  }).join('');
  const obs = t.observations.map(o => `<details class="obs" ${t.observations.length===1?'open':''}>
    <summary><span class="name">${esc(o.name)}</span><span class="type">${esc(o.as_type||'span')}</span>
      <span class="time">${esc((o.started_at||'').replace('T',' ').slice(11,19))} → ${esc((o.finished_at||'').replace('T',' ').slice(11,19))}</span></summary>
    <div class="obs-body">
      ${o.input!=null?`<div class="sec-title">Input</div><pre>${esc(fmt(o.input))}</pre>`:''}
      ${o.output!=null?`<div class="sec-title">Output</div><pre>${esc(fmt(o.output))}</pre>`:''}
      ${o.metadata!=null?`<div class="sec-title">Metadata</div><pre>${esc(fmt(o.metadata))}</pre>`:''}
    </div></details>`).join('');
  d.innerHTML = `<div class="card"><h2>Trace</h2><div class="kv">
      <code>${esc(t.trace_id)}</code><span>created ${esc(t.created_at)}</span><span>updated ${esc(t.updated_at)}</span></div>
      <div style="margin-top:10px">${scores||'<span class="sub">无 score</span>'}</div></div>
    <div class="card"><h2>Observations (${t.observations.length})</h2>${obs||'<div class="empty">无 observation</div>'}</div>`;
}
document.getElementById('refresh').onclick = load;
load();
</script>
</body>
</html>"""

VIEWER_LOCK = threading.Lock()


def read_viewer_traces(trace_dir: Path) -> list[dict[str, Any]]:
    with VIEWER_LOCK:
        items: list[dict[str, Any]] = []
        for path in sorted(trace_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("trace_id"):
                items.append(data)
        items.sort(key=lambda t: t.get("created_at", ""), reverse=True)
        return items


class ViewerHandler(BaseHTTPRequestHandler):
    trace_dir: Path = ROOT / "data" / "agent_shared" / "local_traces"

    def do_GET(self) -> None:
        if self.path == "/api/traces":
            body = json.dumps(read_viewer_traces(self.trace_dir), ensure_ascii=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path in ("/", "/index.html"):
            body = VIEWER_HTML.encode("utf-8")
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def serve_viewer(*, host: str, port: int, trace_dir: Path) -> int:
    ViewerHandler.trace_dir = trace_dir
    server = ThreadingHTTPServer((host, port), ViewerHandler)
    print(f"local trace viewer: http://{host}:{port}  dir={trace_dir}", flush=True)
    server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", choices=["json", "mysql"], help="override STORAGE_BACKEND")
    sub = parser.add_subparsers(dest="command", required=True)

    summary_parser = sub.add_parser("local-summary", help="summarize local keyless traces and scores")
    summary_parser.add_argument("--json", action="store_true", help="print JSON summary")
    sub.add_parser("auth-check", help="verify optional Langfuse credentials and host")
    replay_parser = sub.add_parser("replay", help="record real runs and gate reports")
    replay_parser.add_argument("--limit", type=int, default=50)
    replay_parser.add_argument("--dry-run", action="store_true")
    plan_parser = sub.add_parser("plan", help="run plan-only evaluations")
    plan_parser.add_argument("--dataset-id", action="append", required=True)
    plan_parser.add_argument("--task", default="water_leak")
    plan_parser.add_argument("--experiment-name", default="gdsagent-plan")
    plan_parser.add_argument("--run-name", default=None)
    plan_parser.add_argument("--dry-run", action="store_true")
    serve_parser = sub.add_parser("serve", help="serve read-only local trace viewer")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8899)
    serve_parser.add_argument("--trace-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    configure_storage(args.storage)
    from backend.app import observability_langfuse as lf
    from backend.app.core.config import settings
    from backend.app.observability_local import local_trace_sink

    if args.command == "serve":
        return serve_viewer(
            host=args.host,
            port=args.port,
            trace_dir=args.trace_dir or local_trace_sink.root,
        )

    if args.command == "local-summary":
        summary = local_trace_sink.summary()
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(f"trace_dir={summary['trace_dir']}")
            print(f"traces={summary['trace_count']} observations={summary['observation_count']} "
                  f"errors={summary['error_observations']} scores={summary['score_count']}")
            for score_name, stats in summary["scores_by_name"].items():
                print(f"  {score_name}: {stats}")
        return 0

    if args.command == "auth-check":
        client = lf.get_client()
        if client is None:
            print("Langfuse upload disabled (local keyless traces are active). "
                  "Set LANGFUSE_ENABLED=true, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY to upload.")
            return 2
        ok = client.auth_check()
        print(f"Langfuse auth_check={ok} host={settings.langfuse_base_url}")
        return 0 if ok else 1

    if args.command == "replay":
        runs, reports = collect_replay_cases(args.limit)
        if args.dry_run:
            print(f"dry-run: {len(runs)} agent runs, {len(reports)} gate reports")
            if runs:
                print("  sample run scores:", replay_scores(runs[0]))
            if reports:
                print("  sample report scores:", report_scores(reports[0]))
            return 0
        summary = replay(runs, reports)
        target = "local traces" if not lf.enabled() else "Langfuse"
        print(f"recorded {summary['runs']} agent runs and {summary['reports']} gate reports "
              f"to {target} ({local_trace_sink.root})")
        return 0

    if args.command == "plan":
        if args.dry_run:
            print(f"dry-run: {len(args.dataset_id)} plan cases, experiment={args.experiment_name}")
            return 0
        if lf.enabled():
            result = run_plan_experiment(
                name=args.experiment_name,
                run_name=args.run_name,
                dataset_ids=args.dataset_id,
                task=args.task,
            )
            print(f"experiment={result.run_name} url={getattr(result, 'experiment_url', None)}")
            print(f"results={len(result.item_results)}")
        else:
            result = run_local_plan_experiment(
                name=args.experiment_name,
                run_name=args.run_name,
                dataset_ids=args.dataset_id,
                task=args.task,
            )
            print(f"experiment={result['experiment']} local_traces={len(result['results'])} "
                  f"dir={local_trace_sink.root}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
