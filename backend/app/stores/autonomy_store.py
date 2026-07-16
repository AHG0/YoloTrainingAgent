from __future__ import annotations

from backend.app.models.benchmark import BenchmarkRun
from backend.app.models.dataset import DatasetLeakageReport
from backend.app.models.experiment import CampaignState
from backend.app.stores._base import JsonFileStore, shared_storage_root

benchmark_store = JsonFileStore(
    shared_storage_root() / "benchmarks", BenchmarkRun, "benchmark_id"
)
campaign_state_store = JsonFileStore(
    shared_storage_root() / "campaign_states", CampaignState, "campaign_id"
)
leakage_report_store = JsonFileStore(
    shared_storage_root() / "leakage_reports", DatasetLeakageReport, "report_id"
)
