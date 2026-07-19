from pathlib import Path

import pytest

from scripts import reset_training_evidence


def test_reset_targets_stay_inside_agent_data_root():
    targets = reset_training_evidence._artifact_targets(include_model_assets=True)
    root = (reset_training_evidence.PROJECT_ROOT / "data" / "agent_shared").resolve()

    assert targets
    assert all(target.resolve().is_relative_to(root) for target in targets)
    assert root / "dataset_versions" not in targets
    assert root / "external_datasets" not in targets


def test_safe_child_rejects_parent_escape(tmp_path: Path):
    with pytest.raises(RuntimeError, match="escaped data root"):
        reset_training_evidence._safe_child(tmp_path, "../outside")
