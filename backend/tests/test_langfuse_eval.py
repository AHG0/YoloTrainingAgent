"""Langfuse agent evaluation instrumentation tests."""
from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.app import observability_langfuse as lf
from backend.app.models.dataset import DatasetVersion
from backend.app.models.model_eval import ModelVersion, TrainingConfig
from backend.app.models.training_agent import TrainingAgentRequest
from backend.app.services.adapters.llm_adapter import LLMAdapter
from backend.app.services.agents import training_agent
from backend.app.services.model_eval import eval_service
from backend.app.services.model_eval.eval_runner import YoloEvalResult
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.model_eval_report_store import ModelEvalReportStore
from backend.app.stores.model_version_store import ModelVersionStore


class FakeSpan:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class FakeClient:
    def __init__(self) -> None:
        self.observations: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.flushes = 0
        self.spans: list[FakeSpan] = []

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any):
        span = FakeSpan()
        self.observations.append(kwargs)
        self.spans.append(span)
        yield span

    def create_score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)

    def flush(self) -> None:
        self.flushes += 1

    def get_current_trace_id(self) -> str | None:
        return None


@pytest.fixture
def langfuse_client(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    monkeypatch.setattr(lf.settings, "langfuse_enabled", True)
    monkeypatch.setattr(lf.settings, "langfuse_public_key", "pk-lf-test")
    monkeypatch.setattr(lf.settings, "langfuse_secret_key", "sk-lf-test")
    monkeypatch.setattr(lf.settings, "local_trace_enabled", False)
    client = FakeClient()
    monkeypatch.setattr(lf, "_CLIENT", client)
    return client


def test_disabled_facade_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lf.settings, "langfuse_enabled", False)
    monkeypatch.setattr(lf.settings, "local_trace_enabled", False)
    assert lf.enabled() is False
    assert lf.get_client() is None
    with lf.observation("noop", as_type="agent") as span:
        assert span is None
    lf.score(trace_id="0" * 32, name="noop", value=1.0)
    lf.flush()


def test_facade_opens_observation_and_infers_score_types(langfuse_client: FakeClient) -> None:
    trace_id = lf.trace_id_for("run_123")
    assert len(trace_id) == 32
    with lf.observation(
        "agent.run",
        as_type="agent",
        trace_id=trace_id,
        input={"task": "water_leak"},
        metadata={"run_id": "run_123"},
    ) as span:
        assert span is not None
        lf.score(trace_id=trace_id, name="succeeded", value=True)
        lf.score(trace_id=trace_id, name="failures", value=2.0)
        lf.score(trace_id=trace_id, name="gate", value="allow")
    lf.flush()

    assert langfuse_client.observations[0]["trace_context"] == {"trace_id": trace_id}
    assert langfuse_client.observations[0]["as_type"] == "agent"
    assert [item["data_type"] for item in langfuse_client.scores] == [
        "BOOLEAN",
        "NUMERIC",
        "CATEGORICAL",
    ]
    assert [item["score_id"] for item in langfuse_client.scores] == [
        f"{trace_id}-succeeded",
        f"{trace_id}-failures",
        f"{trace_id}-gate",
    ]
    assert langfuse_client.flushes == 1


def test_llm_adapter_reports_generation(langfuse_client: FakeClient) -> None:
    adapter = LLMAdapter({"model_name": "qwen3:4b", "provider": "ollama"})
    adapter._chat = SimpleNamespace(
        invoke=lambda messages, **kwargs: SimpleNamespace(content="{\"ok\": true}")
    )
    result = adapter.invoke_text("system", "human")
    assert result.raw_text == "{\"ok\": true}"
    assert langfuse_client.observations[0]["as_type"] == "generation"
    assert langfuse_client.observations[0]["model"] == "qwen3:4b"
    assert langfuse_client.spans[0].updates[0]["output"] == "{\"ok\": true}"


def test_llm_adapter_marks_error_generation(langfuse_client: FakeClient) -> None:
    adapter = LLMAdapter({"model_name": "qwen3:4b", "provider": "ollama"})

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("ollama timeout")

    adapter._chat = SimpleNamespace(invoke=fail)
    with pytest.raises(RuntimeError, match="ollama timeout"):
        adapter.invoke_text("system", "human")
    assert langfuse_client.spans[0].updates[0]["level"] == "ERROR"


def test_training_agent_reports_trace_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, langfuse_client: FakeClient
) -> None:
    import backend.app.stores._base as base

    monkeypatch.setattr(base, "shared_storage_root", lambda: tmp_path)
    run = training_agent.run_training_agent(
        TrainingAgentRequest(task="water_leak", mode="plan", use_llm_planner=False)
    )
    assert run.status == "planned"
    obs = langfuse_client.observations[0]
    assert obs["name"] == "training_agent_run"
    assert obs["as_type"] == "agent"
    assert obs["trace_context"] == {"trace_id": lf.trace_id_for(run.run_id)}
    assert {item["name"] for item in langfuse_client.scores} == {
        "agent_run_succeeded",
        "tool_call_failures",
    }
    assert next(item["value"] for item in langfuse_client.scores if item["name"] == "agent_run_succeeded") is True


def test_run_model_evaluation_reports_gate_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, langfuse_client: FakeClient
) -> None:
    import backend.app.stores._base as base

    monkeypatch.setattr(base, "shared_storage_root", lambda: tmp_path)
    versions = ModelVersionStore(tmp_path / "versions")
    datasets = DatasetVersionStore(tmp_path / "datasets")
    reports = ModelEvalReportStore(tmp_path / "reports")
    monkeypatch.setattr(eval_service, "model_version_store", versions)
    monkeypatch.setattr(eval_service, "dataset_version_store", datasets)
    monkeypatch.setattr(eval_service, "model_eval_report_store", reports)
    monkeypatch.setattr(eval_service, "eval_metric_store", SimpleNamespace(upsert=lambda *a, **kw: None))
    monkeypatch.setattr(eval_service, "error_case_store", SimpleNamespace(upsert_many=lambda *a, **kw: None))
    monkeypatch.setattr(eval_service, "extract_error_cases", lambda **kw: [])

    versions.upsert(ModelVersion(
        version_id="base", model_name="yolo", task="water_leak", stage="production",
        training_config=TrainingConfig(dataset_version="ds_train", dataset_size=10, notes=""),
    ))
    versions.upsert(ModelVersion(
        version_id="cand", model_name="yolo", task="water_leak", stage="staging",
        training_config=TrainingConfig(dataset_version="ds_train", dataset_size=10, notes=""),
    ))
    datasets.upsert(DatasetVersion(
        dataset_id="ds_release", task="water_leak", source_type="external_yolo",
        purpose="holdout", evaluation_role="release", blind=True,
        data_yaml_path="unused/data.yaml", sample_count=3, is_holdout_locked=True,
    ))
    runner = SimpleNamespace(
        evaluate=lambda model, holdout: YoloEvalResult(
            map50=0.50 if model.version_id == "base" else 0.55,
            map50_95=0.50 if model.version_id == "base" else 0.55,
            precision=0.7, recall=0.6,
        )
    )
    report = eval_service.run_model_evaluation(
        candidate_model_id="cand", base_model_id="base",
        holdout_dataset_id="ds_release", runner=runner, report_id="eval_report_1",
    )
    assert report.deployment_decision == "allow"
    assert langfuse_client.observations[0]["name"] == "release_gate_evaluation"
    scores = {item["name"]: item["value"] for item in langfuse_client.scores}
    assert scores["gate_decision"] == "allow"
    assert scores["candidate_wins"] is True
    assert scores["map50_95_delta"] == pytest.approx(0.05)
    assert scores["release_blind_protocol"] is True


def test_eval_script_replay_uploads_real_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, langfuse_client: FakeClient
) -> None:
    spec = importlib.util.spec_from_file_location(
        "langfuse_agent_eval", Path(__file__).resolve().parents[2] / "scripts" / "langfuse_agent_eval.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    runs = [{
        "run_id": "run_1",
        "status": "planned",
        "request": {"mode": "plan", "task": "water_leak"},
        "runtime_version": {"context_builder_version": "v1"},
        "tool_calls": [{"outcome": "succeeded"}],
        "plan": {"dataset": {"dataset_id": "ds_1"}},
    }]
    reports = [{
        "report_id": "eval_1",
        "candidate_version_id": "cand",
        "base_version_id": "base",
        "holdout_dataset_id": "ds_release",
        "deployment_decision": "reject",
        "gate_reasons": ["map too low"],
        "version_comparison": {"candidate_wins": False, "metric_deltas": {"map50_95_delta": -0.1}},
        "audit": {"holdout_blind": True},
    }]
    summary = module.replay(runs, reports)
    assert summary == {"runs": 1, "reports": 1}
    assert len(langfuse_client.observations) == 2
    assert {item["name"] for item in langfuse_client.scores} == {
        "agent_run_succeeded",
        "tool_call_failures",
        "gate_decision",
        "candidate_wins",
        "map50_95_delta",
        "release_blind_protocol",
    }
    assert langfuse_client.flushes == 1


def _load_eval_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "langfuse_agent_eval", Path(__file__).resolve().parents[2] / "scripts" / "langfuse_agent_eval.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_local_sink_records_observations_scores_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langfuse import Langfuse

    from backend.app.observability_local import local_trace_sink

    monkeypatch.setattr(lf.settings, "langfuse_enabled", False)
    monkeypatch.setattr(lf.settings, "local_trace_enabled", True)
    monkeypatch.setattr(lf.settings, "local_trace_dir", str(tmp_path / "traces"))

    trace_id = lf.trace_id_for("run_keyless")
    assert trace_id == Langfuse.create_trace_id(seed="run_keyless")
    with lf.observation("training_agent_run", as_type="agent", trace_id=trace_id,
                        input={"task": "water_leak"}) as span:
        assert span is not None
        lf.score(trace_id=trace_id, name="agent_run_succeeded", value=True)
        lf.score(trace_id=trace_id, name="tool_call_failures", value=0.0)
        span.update(output={"status": "planned"})
    lf.score(trace_id=trace_id, name="agent_run_succeeded", value=True)

    traces = local_trace_sink.read_traces()
    assert len(traces) == 1
    assert traces[0]["observations"][0]["output"] == {"status": "planned"}
    assert len(traces[0]["observations"][0]["finished_at"]) > 0
    assert len(traces[0]["scores"]) == 2

    summary = local_trace_sink.summary()
    assert summary["trace_count"] == 1
    assert summary["observations_by_type"] == {"agent": 1}
    assert summary["scores_by_name"]["agent_run_succeeded"] == {"count": 1, "true_rate": 1.0}
    assert summary["scores_by_name"]["tool_call_failures"]["mean"] == 0.0


def test_nested_generation_inherits_active_trace_in_local_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.observability_local import local_trace_sink

    monkeypatch.setattr(lf.settings, "langfuse_enabled", False)
    monkeypatch.setattr(lf.settings, "local_trace_enabled", True)
    monkeypatch.setattr(lf.settings, "local_trace_dir", str(tmp_path / "traces"))

    trace_id = lf.trace_id_for("run_nested")
    adapter = LLMAdapter({"model_name": "qwen3:4b", "provider": "ollama"})
    adapter._chat = SimpleNamespace(invoke=lambda *_a, **_kw: SimpleNamespace(content="{\"ok\": true}"))

    with lf.observation("training_agent_run", as_type="agent", trace_id=trace_id):
        assert lf.current_trace_id() == trace_id
        adapter.invoke_text("system", "human")
    assert lf.current_trace_id() is None

    traces = local_trace_sink.read_traces()
    assert len(traces) == 1
    assert traces[0]["trace_id"] == trace_id
    assert [item["name"] for item in traces[0]["observations"]] == [
        "training_agent_run", "llm.invoke_text",
    ]
    root_obs, gen_obs = traces[0]["observations"]
    assert gen_obs["as_type"] == "generation"
    assert gen_obs["parent_observation_id"] == root_obs["observation_id"]


def test_trace_context_binds_reviewer_generation_from_separate_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.observability_local import local_trace_sink

    monkeypatch.setattr(lf.settings, "langfuse_enabled", False)
    monkeypatch.setattr(lf.settings, "local_trace_enabled", True)
    monkeypatch.setattr(lf.settings, "local_trace_dir", str(tmp_path / "traces"))

    trace_id = lf.trace_id_for("run_review")
    with lf.observation("training_agent_run", as_type="agent", trace_id=trace_id):
        pass
    assert lf.current_trace_id() is None

    adapter = LLMAdapter({"model_name": "qwen3:4b", "provider": "ollama"})
    adapter._chat = SimpleNamespace(invoke=lambda *_a, **_kw: SimpleNamespace(content="review"))
    with lf.trace_context(trace_id):
        assert lf.current_trace_id() == trace_id
        adapter.invoke_text("system", "human")
    assert lf.current_trace_id() is None

    traces = local_trace_sink.read_traces()
    assert len(traces) == 1
    assert [item["name"] for item in traces[0]["observations"]] == [
        "training_agent_run", "llm.invoke_text",
    ]
    root_obs, gen_obs = traces[0]["observations"]
    assert gen_obs["parent_observation_id"] == root_obs["observation_id"]


def test_facade_writes_to_both_local_and_langfuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, langfuse_client: FakeClient
) -> None:
    from backend.app.observability_local import local_trace_sink

    monkeypatch.setattr(lf.settings, "local_trace_enabled", True)
    monkeypatch.setattr(lf.settings, "local_trace_dir", str(tmp_path / "traces"))
    trace_id = lf.trace_id_for("dual_write")
    with lf.observation("agent.run", as_type="agent", trace_id=trace_id) as span:
        assert span is not None
        span.update(output={"status": "planned"})
        lf.score(trace_id=trace_id, name="succeeded", value=True)
    assert langfuse_client.observations[0]["trace_context"] == {"trace_id": trace_id}
    assert len(langfuse_client.scores) == 1
    assert local_trace_sink.summary()["trace_count"] == 1


def test_local_replay_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.observability_local import local_trace_sink

    monkeypatch.setattr(lf.settings, "langfuse_enabled", False)
    monkeypatch.setattr(lf.settings, "local_trace_enabled", True)
    module = _load_eval_script()
    runs = [{
        "run_id": "run_local",
        "status": "planned",
        "request": {"mode": "plan", "task": "water_leak"},
        "runtime_version": {"context_builder_version": "v1"},
        "tool_calls": [{"outcome": "succeeded"}],
        "plan": {"dataset": {"dataset_id": "ds_1"}},
    }]
    reports = [{
        "report_id": "eval_local",
        "candidate_version_id": "cand",
        "base_version_id": "base",
        "holdout_dataset_id": "ds_release",
        "deployment_decision": "reject",
        "gate_reasons": ["map too low"],
        "version_comparison": {"candidate_wins": False, "metric_deltas": {"map50_95_delta": -0.1}},
        "audit": {"holdout_blind": True},
    }]
    assert module.replay(runs, reports) == {"runs": 1, "reports": 1}
    summary = local_trace_sink.summary()
    assert summary["trace_count"] == 2
    assert summary["observation_count"] == 2
    assert summary["scores_by_name"]["gate_decision"]["value_counts"] == {"reject": 1}
    assert summary["scores_by_name"]["agent_run_succeeded"] == {"count": 1, "true_rate": 1.0}

    assert module.replay(runs, reports) == {"runs": 1, "reports": 1}
    assert local_trace_sink.summary() == summary


def test_local_plan_experiment_and_summary_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from backend.app.observability_local import local_trace_sink

    monkeypatch.setattr(lf.settings, "langfuse_enabled", False)
    monkeypatch.setattr(lf.settings, "local_trace_enabled", True)
    module = _load_eval_script()
    monkeypatch.setattr(module, "_run_plan_case", lambda task, dataset_id: {
        "run_id": f"run_{dataset_id}",
        "status": "planned",
        "planner": "ollama-json-contract",
        "tool_calls": [],
        "error": None,
    })
    result = module.run_local_plan_experiment(
        name="local-plan", run_name="r1", dataset_ids=["ds_1"], task="water_leak"
    )
    assert len(result["results"]) == 1
    assert module.main(["local-summary", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["trace_count"] == 1
    assert payload["scores_by_name"]["plan_succeeded"] == {"count": 1, "true_rate": 1.0}
    assert payload["scores_by_name"]["llm_planner_used"] == {"count": 1, "true_rate": 1.0}
    assert local_trace_sink.summary()["score_count"] == 3
