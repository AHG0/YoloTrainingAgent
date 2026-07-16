"""Deterministic reconstruction of an Optuna study from persisted campaign trials."""
from __future__ import annotations

import math

from backend.app.models.experiment import ExperimentRecord
from backend.app.models.training import TrainingHyperParams
from backend.app.models.training_agent import TrainingAgentConstraints
from backend.app.services.agents.training_decision_space import load_training_decision_space
from backend.app.stores import experiment_store


def suggest_campaign_candidate(
    experiment: ExperimentRecord,
    constraints: TrainingAgentConstraints,
    *,
    remaining_epochs: int,
) -> TrainingHyperParams:
    try:
        import optuna
        from optuna.distributions import CategoricalDistribution, FloatDistribution
        from optuna.trial import create_trial
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Optuna is unavailable; install backend requirements") from exc

    max_epochs = max(1, min(constraints.max_epochs, remaining_epochs))
    batch_values = [value for value in (4, 8, 16, 32, 64) if value <= constraints.max_batch] or [1]
    epochs_values = sorted({max(1, max_epochs // 2), max_epochs})
    approved_weights = list(load_training_decision_space().parameters["base_weights"].values)
    if constraints.preferred_model:
        if constraints.preferred_model not in approved_weights:
            raise ValueError(
                f"preferred_model is outside the approved YOLO allowlist: {constraints.preferred_model}"
            )
        weight_values = [constraints.preferred_model]
    else:
        weight_values = approved_weights
    distributions = {
        "base_weights": CategoricalDistribution(weight_values),
        "epochs": CategoricalDistribution(epochs_values),
        "imgsz": CategoricalDistribution([320, 480, 640]),
        "batch": CategoricalDistribution(batch_values),
        "lr0": FloatDistribution(0.0001, 0.02, log=True),
    }
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=constraints.seed,
            n_startup_trials=1,
        ),
    )
    history = sorted(
        experiment_store.list(lambda item: item.campaign_id == experiment.campaign_id),
        key=lambda item: item.round_index,
    )
    metric = experiment.budget.primary_metric
    for item in history:
        if metric not in item.metrics or not math.isfinite(float(item.metrics[metric])):
            continue
        params = {
            "base_weights": item.hyper_params.base_weights,
            "epochs": item.hyper_params.epochs,
            "imgsz": item.hyper_params.imgsz,
            "batch": item.hyper_params.batch,
            "lr0": item.hyper_params.lr0,
        }
        if any(params[name] not in distribution.choices for name, distribution in distributions.items() if hasattr(distribution, "choices")):
            continue
        try:
            study.add_trial(create_trial(params=params, distributions=distributions, value=item.metrics[metric]))
        except ValueError:
            continue
    trial = study.ask()
    epochs = trial.suggest_categorical("epochs", epochs_values)
    return TrainingHyperParams(
        base_weights=trial.suggest_categorical("base_weights", weight_values),
        epochs=epochs,
        imgsz=trial.suggest_categorical("imgsz", [320, 480, 640]),
        batch=trial.suggest_categorical("batch", batch_values),
        lr0=trial.suggest_float("lr0", 0.0001, 0.02, log=True),
        patience=min(epochs, max(1, experiment.hyper_params.patience)),
        device=constraints.device,
        seed=(constraints.seed + experiment.round_index) % 2_147_483_648,
    )
