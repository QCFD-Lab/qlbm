"""Small, reproducible geometry learning studies used by demo notebooks.

Unobserved labels never enter fitting. Full grid and physical link metrics are
reconstruction diagnostics. Held-out metrics use only unsampled coordinates.
Oracle verification checks implementation of the learned predicate, not whether
that predicate matches the physical geometry.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .benchmark import StudyRun, oracle_counts
from .dataset import mask_grid_bits, sample_data
from .metrics import classification_metrics, link_metrics, prediction_metrics
from .models import GeometryModel, geometry_model_class, geometry_model_options
from .simulation import verify_oracle_statevector


def nested_sample_indices(
    size: int, fractions: tuple[float, ...] | list[float], seed: int
) -> dict[float, np.ndarray]:
    """Uniform sampling without replacement. All fractions share one permutation.

    Counts are ceil(fraction * size). Fractions must give distinct sample counts.
    A seed controls only sample locations, independently of the model seed.
    No class balancing or resampling based on the known geometry is performed.
    """
    if not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("size must be an integer >= 2.")
    values = np.asarray(fractions, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Provide a nonempty sequence of finite sampling fractions.")
    if np.any((values <= 0) | (values > 1)):
        raise ValueError("Sampling fractions must be in (0, 1].")
    counts = np.ceil(values * size).astype(int)
    if len(np.unique(counts)) != len(counts):
        raise ValueError("Fractions must produce distinct sample counts on this grid.")
    order = np.random.default_rng(seed).permutation(size)
    return {float(f): order[:n].copy() for f, n in zip(values, counts)}


@dataclass
class GeometryTrial:
    """Fitted package model, observations, deployed prediction and measured results."""

    truth: np.ndarray
    train: np.ndarray
    heldout: np.ndarray
    record: dict
    model: GeometryModel | None = None
    prediction: np.ndarray | None = None


def evaluate_geometry_model(
    truth: np.ndarray,
    train: np.ndarray,
    model_name: str,
    *,
    model_options: dict | None = None,
    model_seed: int = 7,
    data_seed: int = 0,
    requested_fraction: float | None = None,
    max_verify_qubits: int = 18,
    max_cost_qubits: int = 64,
    max_estimated_cx: int = 20_000,
    max_instructions: int = 100_000,
) -> GeometryTrial:
    """Fit only supplied observations, then measure geometry and controlled oracle.

    Unknown model names/options fail early. Fit, cost and phase failures are kept
    as separate statuses. Sparse signed distance training is deliberately rejected.
    That is, deriving distances from the complete truth would leak unseen labels. 
    Supply a fully observed dataset for distance models, or select an occupancy model.
    Skipped verification is never a pass, even when geometric errors are zero.
    """
    mask_grid_bits(truth)
    train = np.asarray(train)
    if (
        train.ndim != 1
        or not len(train)
        or not np.issubdtype(train.dtype, np.integer)
        or np.any(train < 0)
        or np.any(train >= truth.size)
        or len(np.unique(train)) != len(train)
    ):
        raise ValueError("train must contain distinct, in-range integer grid indices.")
    if not 1 <= max_verify_qubits <= 24 or max_cost_qubits < 1:
        raise ValueError("Use max_verify_qubits in [1, 24] and max_cost_qubits > 0.")
    if max_estimated_cx < 1 or max_instructions < 1:
        raise ValueError("Circuit budgets must be positive.")
    cls = geometry_model_class(model_name)
    options = geometry_model_options(model_name, model_options, model_seed)
    model = cls(**options)
    heldout = np.setdiff1d(np.arange(truth.size), train)
    record: dict = dict(
        model=model_name,
        model_class=f"{cls.__module__}.{cls.__name__}",
        model_options=json.dumps(options, sort_keys=True),
        model_seed=model_seed,
        data_seed=data_seed,
        requested_fraction=requested_fraction,
        sample_count=len(train),
        sample_fraction=len(train) / truth.size,
        grid_points=truth.size,
        heldout_count=len(heldout),
        solid_samples=int(truth.ravel()[train].sum()),
        status="not_run",
        reason="",
        dependency_import_seconds=np.nan,
        fit_seconds=np.nan,
        synthesis_seconds=np.nan,
        fit_call_seconds=np.nan,
        full_error=np.nan,
        full_balanced_error=np.nan,
        full_solid_iou=np.nan,
        train_error=np.nan,
        heldout_error=np.nan,
        heldout_balanced_error=np.nan,
        heldout_solid_iou=np.nan,
        relevant_errors=np.nan,
        false_solid=np.nan,
        false_fluid_shell=np.nan,
        bb_link_error=np.nan,
        sr_link_error=np.nan,
        bb_ancilla_error=np.nan,
        sr_ancilla_error=np.nan,
        cx=np.nan,
        qubits=np.nan,
        depth=np.nan,
        estimated_cx=np.nan,
        transpile_seconds=np.nan,
        cost_status="not_run",
        cost_reason="",
        phase_status="not_run",
        phase_reason="",
        phase_seconds=np.nan,
        max_amplitude_error=np.nan,
        workspace_leakage=np.nan,
    )
    trial = GeometryTrial(truth.copy(), train.copy(), heldout, record)
    if getattr(model, "mode", None) == "signed_distance" and len(heldout):
        record.update(
            status="unsupported_data",
            reason="Sparse occupancy labels do not supply signed distances. Choose an occupancy model or fraction=1.",
        )
        return trial
    start = perf_counter()
    try:
        # Separate lazy dependency imports from fitting timings (no model warm-up).
        dependency = {
            "tree": "sklearn.tree",
            "forest": "sklearn.ensemble",
            "svm": "sklearn.svm",
            "polynomial": "sklearn.linear_model",
            "sparse": "sklearn.linear_model",
            "oblique": "sklearn.linear_model",
        }.get(model_name)
        if model_name in ("distance", "siren", "hash", "adaptive", "neuralnet"):
            dependency = "qlbm.datadriven.models._neural_backend"
        if dependency:
            importlib.import_module(dependency)
        record["dependency_import_seconds"] = perf_counter() - start
        start = perf_counter()
        model.fit(sample_data(truth, train))
        record["fit_call_seconds"] = perf_counter() - start
        trial.model = model
        trial.prediction = pred = model.predict_mask()
        record.update(
            status="fitted",
            fit_seconds=model.fit_time,
            synthesis_seconds=model.compile_time,
            **{
                "full_" + k: v
                for k, v in prediction_metrics(
                    pred, truth, np.arange(truth.size)
                ).items()
            },
            train_error=float(np.mean(pred.ravel()[train] != truth.ravel()[train])),
            **classification_metrics(pred, truth),
        )
        if len(heldout):
            record.update(
                {
                    "heldout_" + k: v
                    for k, v in prediction_metrics(pred, truth, heldout).items()
                }
            )
        for name, boundary in (("bb", "bounceback"), ("sr", "specular")):
            metrics = link_metrics({boundary: truth}, {boundary: pred})
            record[name + "_link_error"] = metrics["link_error_rate"]
            record[name + "_ancilla_error"] = metrics["ancilla_violation_rate"]
    except Exception as exc:
        record.update(status="fit_failed", reason=f"{type(exc).__name__}: {exc}")
        if not np.isfinite(record["fit_call_seconds"]):
            record["fit_call_seconds"] = perf_counter() - start
        return trial
    oracle = model.compile()
    qubits = int(sum(oracle.grid_bits) + 2 + oracle.num_work_qubits)
    record.update(qubits=qubits, estimated_cx=float(oracle.estimated_cx(1)))
    if qubits > max_cost_qubits:
        record["cost_status"] = "skipped_qubit_budget"
    else:
        try:
            record.update(
                oracle_counts(
                    model,
                    max_estimated_cx=max_estimated_cx,
                    max_instructions=max_instructions,
                )
            )
            record["qubits"] = qubits
        except Exception as exc:
            record.update(
                cost_status="failed", cost_reason=f"{type(exc).__name__}: {exc}"
            )
    if qubits > max_verify_qubits or record["estimated_cx"] > max_estimated_cx:
        record.update(
            phase_status="skipped_budget",
            phase_reason="Controlled oracle exceeds verification qubit/CX budget.",
        )
    elif record["cost_status"] != "measured":
        record.update(
            phase_status="skipped_cost_check",
            phase_reason="Oracle cost check did not complete within budget.",
        )
    else:
        start = perf_counter()
        try:
            check = verify_oracle_statevector(oracle, num_controls=1, seed=0)
            passed = (
                check["max_amplitude_error"] <= 1e-9
                and check["workspace_leakage"] <= 1e-9
            )
            record.update(
                phase_status="passed" if passed else "failed",
                max_amplitude_error=check["max_amplitude_error"],
                workspace_leakage=check["workspace_leakage"],
            )
        except Exception as exc:
            record.update(
                phase_status="failed", phase_reason=f"{type(exc).__name__}: {exc}"
            )
        finally:
            record["phase_seconds"] = perf_counter() - start
    return trial


def save_geometry_trials(run: StudyRun, trials: list[GeometryTrial]) -> pd.DataFrame:
    """Save every row, observed/unseen indices and actual fitted predictions."""
    package = Path(__file__).resolve().parents[1]
    run.manifest["qlbm_source_sha256"] = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    rows = []
    for i, trial in enumerate(trials):
        key = f"trial_{i:03d}_{trial.record['model']}_n{len(trial.train)}_s{trial.record['data_seed']}"
        rows.append(dict(trial.record, artifact=key))
        arrays = dict(truth=trial.truth, train=trial.train, heldout=trial.heldout)
        if trial.prediction is not None:
            arrays["prediction"] = trial.prediction
        run.arrays(key, **arrays)
    return run.table("trials", rows)


def summarize_geometry_trials(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and sample SD across datasets, with explicit counts for each metric.

    SD describes seed variation, not a confidence interval. Missing measurements
    stay missing. Observed counts expose failed fits and skipped circuit checks.
    """
    metrics = [
        "full_error",
        "full_balanced_error",
        "full_solid_iou",
        "heldout_error",
        "bb_link_error",
        "sr_link_error",
        "fit_seconds",
        "synthesis_seconds",
        "cx",
    ]
    grouped = frame.groupby(by, sort=False, dropna=False)
    result = grouped[metrics].agg(["mean", "std", "count"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    result["attempts"] = grouped.size()
    return result.reset_index()
