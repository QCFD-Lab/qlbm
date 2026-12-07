"""Reusable experiment helpers for benchmarking data-driven ZA boundary conditions."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit

from qlbm.components.ab.ab import ABQLBM
from qlbm.components.ab.reflection.agnosotic_reflection import (
    ABZoneAgnosticReflectionOracle,
)
from qlbm.lattice import ABLattice

from .dataset import grid_coords as grid_coords
from .dataset import sample_data as sample_data
from .geometry import Geometry, GeometryDataset, make_dataset
from .geometry import signed_raster_distance as signed_raster_distance
from .metrics import circuit_metrics, classification_metrics, link_metrics
from .metrics import compiled_counts as compiled_counts
from .metrics import prediction_metrics as prediction_metrics
from .models import (
    BinarizedNetworkModel,
    DecisionTreeModel,
    GeometryModel,
    KernelSVMDistilledModel,
    LookupTableModel,
    PolynomialThresholdModel,
    RandomForestModel,
    SparsePolynomialModel,
)
from .models.neural import NeuralGeometryModel
from .operators import DataDrivenABLayout, DataDrivenABQLBM, make_ab_lattice
from .oracles import CompiledOracle
from .simulation import make_learned_lattice


def in_situ_oracle_circuit(
    oracle: CompiledOracle, num_controls: int = 0
) -> QuantumCircuit:
    """The oracle as it appears inside the ABQLBM circuit (grid, velocity, object ancilla, work register).

    Using the lattice context makes costs directly comparable with qlbm's analytic oracles, since the
    transpiler may borrow idle qubits, for example the velocity register, as auxiliaries for multi controlled gates.
    """
    nx, ny = oracle.grid_bits
    bc = "specular" if num_controls else "bounceback"
    layout = DataDrivenABLayout(make_ab_lattice(nx, ny), {bc: oracle})
    qc = layout.circuit.copy_empty_like()
    if num_controls:
        layout.apply_oracle(qc, bc, layout.sr_qubits()[0], controls=[layout.a_o()])
    else:
        layout.apply_oracle(qc, bc, layout.a_o())
    return qc


def evaluate_model(
    geometry: Geometry,
    model: GeometryModel,
    dataset: GeometryDataset | None = None,
    boundary: str = "bounceback",
    targets: Sequence[str] = ("cx",),
    max_estimated_cx: float = 2e5,
) -> Dict:
    """Fit a model and collect classification, link level, and oracle cost metrics in one row."""
    dataset = dataset if dataset is not None else make_dataset(geometry)
    model.fit(dataset)
    pred = model.predict_mask()
    row: Dict = {
        "geometry": geometry.name,
        "grid_bits": int(sum(geometry.grid_bits)),
        "n_per_dim": geometry.grid_bits[0],
        **model.complexity(),
        **classification_metrics(pred, geometry.mask),
        **link_metrics({boundary: geometry.mask}, {boundary: pred}),
    }
    if targets and model.oracle.estimated_cx(0) <= max_estimated_cx:
        start = perf_counter()
        row.update(circuit_metrics(in_situ_oracle_circuit(model.oracle), targets))
        row["transpile_time_s"] = perf_counter() - start
    return row


def analytic_block_lattice(
    nx: int, ny: int, bounds, boundary: str = "bounceback"
) -> ABLattice:
    """A qlbm lattice with an axis aligned cuboid, inclusive integer bounds."""
    (xl, xh), (yl, yh) = bounds
    return ABLattice(
        {
            "lattice": {"dim": {"x": 2**nx, "y": 2**ny}, "velocities": "d2q9"},
            "geometry": [
                {"shape": "cuboid", "x": [xl, xh], "y": [yl, yh], "boundary": boundary}
            ],
        }
    )


def analytic_ymonomial_lattice(
    nx: int, ny: int, comparator: str = "<", boundary: str = "bounceback"
) -> ABLattice:
    """A qlbm lattice with the ``y [comparator] x**2`` monomial obstacle."""
    return ABLattice(
        {
            "lattice": {"dim": {"x": 2**nx, "y": 2**ny}, "velocities": "d2q9"},
            "geometry": [
                {
                    "shape": "ymonomial",
                    "exponent": 2,
                    "comparator": comparator,
                    "boundary": boundary,
                }
            ],
        }
    )


def analytic_oracle_circuit(
    lattice: ABLattice, boundary: str = "bounceback"
) -> QuantumCircuit:
    """The analytic ZA oracle of qlbm for the lattice's single shape."""
    shape = lattice.shapes[boundary][0]
    return ABZoneAgnosticReflectionOracle(lattice, shape).circuit


def qlbm_step_circuit(lattice: ABLattice, zone_agnostic: bool) -> QuantumCircuit:
    """A qlbm ABQLBM time step with analytic zone-agnostic (``True``) or segment wise (``False``) boundary conditions."""
    return ABQLBM(lattice, use_agnostic_bcs=zone_agnostic).circuit


def data_driven_step_circuit(
    oracle: CompiledOracle, boundary: str = "bounceback"
) -> QuantumCircuit:
    """Data-driven ABQLBM time step for a compiled oracle."""
    nx, ny = oracle.grid_bits
    layout = DataDrivenABLayout(make_ab_lattice(nx, ny), {boundary: oracle})
    return DataDrivenABQLBM(layout).circuit


def summarize_trajectories(
    results: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, float]]:
    """Final and maximum values of trajectory metrics per model."""
    out = {}
    for name, res in results.items():
        out[name] = {
            k: float(np.max(v))
            for k, v in res.items()
            if isinstance(v, np.ndarray) and v.ndim == 1
        }
    return out


# Reproducible model fitting and benchmark measurements.


def versions():
    result = dict(python=platform.python_version(), platform=platform.platform())
    for package in [
        "qlbm",
        "qiskit",
        "qiskit-aer",
        "numpy",
        "scipy",
        "scikit-learn",
        "torch",
    ]:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not installed"
    return result


class StudyRun:
    """Each run gets its own directory; complete manifests fingerprint every output."""

    def __init__(self, study, config):
        self.config = dict(config)
        self.study = study
        encoded = json.dumps(config, sort_keys=True).encode()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = stamp + "_" + hashlib.sha256(encoded).hexdigest()[:8]
        root = Path(os.environ.get("QLBM_DEMO_OUTPUT", "outputs/datadriven")).resolve()
        self.path = root / study / config["profile"] / run_id
        for directory in ["tables", "figures", "data"]:
            (self.path / directory).mkdir(parents=True, exist_ok=False)
        self.manifest = dict(
            schema_version=1,
            study=study,
            run_id=run_id,
            config=self.config,
            versions=versions(),
            status="running",
            inference_scope="fixed synthetic geometries, quick runs are demonstrations",
        )
        self.json("manifest.json", self.manifest)

    def json(self, name, value):
        (self.path / name).write_text(json.dumps(value, indent=2, default=str) + "\n")

    def table(self, name, rows):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        frame.to_csv(self.path / "tables" / f"{name}.csv", index=False)
        return frame

    def arrays(self, name, **values):
        np.savez_compressed(self.path / "data" / f"{name}.npz", **values)

    def finish(self, **checks):
        self.manifest.update(status="complete", checks=checks)
        self.manifest["files_sha256"] = {
            str(p.relative_to(self.path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(self.path.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        }
        import qlbm.datadriven

        package = Path(qlbm.datadriven.__file__).parent
        self.manifest["datadriven_source_sha256"] = {
            str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.rglob("*.py"))
        }
        self.manifest["notebook_code_sha256"] = {
            p.name: hashlib.sha256(
                "\n\n".join(
                    "".join(cell["source"])
                    for cell in json.loads(p.read_text())["cells"]
                    if cell["cell_type"] == "code"
                ).encode()
            ).hexdigest()
            for p in [
                Path.cwd() / (self.study + ".ipynb"),
                Path.cwd() / "demos/datadriven" / (self.study + ".ipynb"),
            ]
            if p.is_file()
        }
        self.json("manifest.json", self.manifest)
        return self.path


def split_indices(size, seed):
    order = np.random.default_rng(seed).permutation(size)
    train = order[: int(0.6 * size)]
    validation = order[int(0.6 * size) : int(0.8 * size)]
    test = order[int(0.8 * size) :]
    assert len(np.unique(np.r_[train, validation, test])) == size
    return train, validation, test


def deployed_metrics(model, truth, test):
    pred = model.predict_mask()
    return {
        **{"test_" + k: v for k, v in prediction_metrics(pred, truth, test).items()},
        "full_error": float(np.mean(pred != truth)),
        "constant_prediction": bool(pred.all() or not pred.any()),
        **link_metrics({"bounceback": truth}, {"bounceback": pred}),
    }


def oracle_counts(model, *, max_estimated_cx=200_000, max_instructions=1_000_000):
    oracle = model.compile()
    estimate = float(oracle.estimated_cx(1))
    if estimate > max_estimated_cx:
        return dict(
            cx=np.nan,
            depth=np.nan,
            qubits=np.nan,
            transpile_seconds=np.nan,
            estimated_cx=estimate,
            cost_status="skipped_estimated_cx_budget",
        )
    return dict(
        **compiled_counts(
            oracle.standalone_circuit(1), max_instructions=max_instructions
        ),
        estimated_cx=estimate,
    )


def step_counts(
    model,
    boundary="bounceback",
    *,
    max_estimated_cx=200_000,
    max_instructions=1_000_000,
):
    if model.compile().estimated_cx(1) > max_estimated_cx:
        return dict(
            cx=np.nan,
            depth=np.nan,
            qubits=np.nan,
            transpile_seconds=np.nan,
            cost_status="skipped_estimated_cx_budget",
        )
    return compiled_counts(
        ABQLBM(
            make_learned_lattice(model.compile(), boundary), use_agnostic_bcs=True
        ).circuit,
        max_instructions=max_instructions,
    )


def classical_reference(model, coords):
    """Reference from fitted structures where available."""
    if isinstance(model, NeuralGeometryModel):
        return model.teacher_predict(coords), "neural_teacher"
    if isinstance(model, BinarizedNetworkModel):
        return model.network_predict(coords), "integer_network"
    if isinstance(model, (SparsePolynomialModel, PolynomialThresholdModel)):
        return model.polynomial.evaluate(coords) >= 0, "integer_polynomial"
    if isinstance(model, DecisionTreeModel):
        return model.tree.predict(coords).astype(bool), "sklearn_tree"
    if isinstance(model, RandomForestModel):
        votes = np.array(
            [
                model.forest.classes_[t.predict(coords).astype(int)].astype(bool)
                for t in model.forest.estimators_
            ]
        )
        return votes.sum(axis=0) > len(votes) // 2, "hard_tree_majority"
    if isinstance(model, LookupTableModel):
        return model.solid[tuple(coords.T)], "memorised_labels"
    if isinstance(model, KernelSVMDistilledModel):
        return model.teacher_mask[tuple(coords.T)], "svm_teacher_no_dont_cares"
    # These checks verify circuit versus its deployed classical evaluator only.
    return model.predict(coords), "deployed_evaluator_consistency_only"


def fit_or_load_model(
    model_class,
    dataset: GeometryDataset,
    *,
    model_options: dict | None = None,
    fit_options: dict | None = None,
    cache_dir: str | Path | None = None,
    retrain: bool = False,
) -> GeometryModel:
    """Fit once, or restore an identical locally cached model and its oracle.

    The key includes the observations, including order, weights and don't-cares,
    constructor/fit options, package source and dependency versions. Validation
    and test labels never enter this function. The original fit/synthesis times
    are retained. ``model.cache_info_`` records this call's elapsed time separately.

    Cached joblib files are executable Python objects. Set ``retrain=True`` to
    refresh an entry, or ``cache_dir=None`` to disable persistence.
    """
    import tempfile

    import joblib

    from qlbm.datadriven.models import GeometryModel

    if not isinstance(model_class, type) or not issubclass(model_class, GeometryModel):
        raise TypeError("model_class must be a GeometryModel subclass.")
    dataset.validate()
    options = dict(model_options or {})
    fit_options = dict(fit_options or {})
    started = perf_counter()
    unfitted = model_class(**options)
    # Include the complete installed qlbm source: oracle/compiler changes also
    # invalidate a fit. Read on every request so edits in a live kernel are seen.
    package_root = Path(__file__).resolve().parents[1]
    source_hash = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        source_hash.update(str(path.relative_to(package_root)).encode())
        source_hash.update(path.read_bytes())
    signature = {
        "schema": 1,
        "class": f"{model_class.__module__}.{model_class.__qualname__}",
        "model_configuration": vars(unfitted),
        "fit_options": fit_options,
        "dataset": (
            dataset.grid_bits,
            dataset.coords,
            dataset.labels,
            dataset.weights,
            dataset.certified_dont_care,
        ),
        "source": source_hash.hexdigest(),
        "versions": versions(),
    }
    key = joblib.hash(signature, hash_name="sha1")
    entry = None if cache_dir is None else Path(cache_dir).expanduser().resolve() / key
    reason = "disabled" if entry is None else "refresh" if retrain else "missing"
    if entry is not None and not retrain:
        record_path, model_path = entry / "record.json", entry / "model.joblib"
        if record_path.is_file() and model_path.is_file():
            try:
                record = json.loads(record_path.read_text())
                digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
                if record["key"] != key or record["model_sha256"] != digest:
                    raise ValueError("Cache fingerprint mismatch.")
                model = joblib.load(model_path)
                if not isinstance(model, model_class):
                    raise TypeError("Cache model type mismatch.")
                predicted_hash = hashlib.sha256(
                    model.predict_mask().tobytes()
                ).hexdigest()
                if predicted_hash != record["prediction_sha256"]:
                    raise ValueError("Cached predicate mismatch.")
                model.cache_info_ = dict(
                    key=key,
                    status="hit",
                    reason="identical_request",
                    call_seconds=perf_counter() - started,
                )
                return model
            except (OSError, ValueError, KeyError, TypeError, EOFError):
                reason = "invalid_entry"
    model = unfitted.fit(dataset, **fit_options)
    model.cache_info_ = dict(
        key=key, status="trained", reason=reason, call_seconds=perf_counter() - started
    )
    if entry is not None:
        entry.mkdir(parents=True, exist_ok=True)
        # Atomic replacement prevents partial single file artifacts from being loaded.
        with tempfile.TemporaryDirectory(dir=entry) as temporary:
            model_path = Path(temporary) / "model.joblib"
            joblib.dump(model, model_path, compress=3)
            record = dict(
                key=key,
                model_class=signature["class"],
                source_sha256=signature["source"],
                versions=signature["versions"],
                model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                prediction_sha256=hashlib.sha256(
                    model.predict_mask().tobytes()
                ).hexdigest(),
                fit_seconds=model.fit_time,
                synthesis_seconds=model.compile_time,
            )
            record_path = Path(temporary) / "record.json"
            record_path.write_text(json.dumps(record, indent=2) + "\n")
            os.replace(model_path, entry / "model.joblib")
            os.replace(record_path, entry / "record.json")
    model.cache_info_["call_seconds"] = perf_counter() - started
    return model
