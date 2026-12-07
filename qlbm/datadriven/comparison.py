"""Bounded native ABQLBM boundary comparisons for demo notebooks.

All routes use the same physical mask and initial amplitudes. The native circuit
is executed directly on Aer so full state validation can be performed while
retaining only one dense snapshot at a time.
This diagnostic path does not replace QiskitRunner's sampled/VTK workflow.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from qlbm.components.ab import ABQLBM
from qlbm.lattice import ABLattice

from .classical import ClassicalLBM
from .geometry import (
    GEOMETRIES,
    Geometry,
    make_dataset,
    relevance_mask,
    signed_raster_distance,
)
from .geometry import comparison_geometry as comparison_geometry
from .metrics import compiled_counts, link_metrics
from .models import GeometryModel, geometry_model_class, geometry_model_options
from .simulation import (
    make_learned_lattice,
    physical_indices,
    verify_oracle_statevector,
)

METHODS = ("analytical", "za", "learned", "learned_dc")
METHOD_LABELS = {
    "analytical": "Analytical segments",
    "za": "Analytical ZA",
    "learned": "Learned: full grid",
    "learned_dc": "Learned: interior don't-care",
}
BOUNDARIES = ("bounceback", "specular")


@dataclass
class BoundaryCase:
    """One geometry/boundary/representation combination and its measured results."""

    geometry: str
    boundary: str
    method: str
    solid: np.ndarray
    relevant: np.ndarray
    lattice: ABLattice | None = None
    circuit: QuantumCircuit | None = None
    model: GeometryModel | None = None
    record: dict = field(default_factory=dict)
    initial: np.ndarray | None = None
    probability: np.ndarray | None = None
    reference: np.ndarray | None = None
    diagnostics: pd.DataFrame | None = None

    @property
    def key(self) -> str:
        """Stable output name; each comparison run has its own parent directory."""
        return f"{self.geometry}_{self.boundary}_{self.method}"




def comparison_initial_state(solid: np.ndarray) -> np.ndarray:
    """Prepare up to four nearby incoming NE links with distinct coherent phases.

    Prefer paths that first hit after 2 steps without crossing a periodic seam.
    The same amplitudes are used by every representation and both boundary laws.
    """
    n, m = solid.shape
    fluid = np.argwhere(~solid)
    first, second = (fluid + 1) % [n, m], (fluid + 2) % [n, m]
    candidates = fluid[
        ~solid[tuple(first.T)]
        & solid[tuple(second.T)]
        & np.all(fluid + 2 < [n, m], axis=1)
    ]
    if not len(candidates):
        raise ValueError("No incoming two-step packet exists for this geometry.")
    anchor = candidates[
        np.argmin(np.sum((candidates - np.array([n, m]) / 2) ** 2, axis=1))
    ]
    order = np.argsort(np.sum((candidates - anchor) ** 2, axis=1), kind="stable")
    selected = candidates[order[:4]]
    initial = np.zeros((n, m, 9), complex)
    initial[selected[:, 0], selected[:, 1], 5] = np.exp(
        0.5j * np.pi * np.arange(len(selected))
    ) / np.sqrt(len(selected))
    return initial


def prepare_boundary_comparison(
    grid_bits: int = 3,
    *,
    geometries: tuple[str, ...] = GEOMETRIES,
    model_name: str = "quadtree",
    model_options: dict | None = None,
    seed: int = 7,
    max_verify_qubits: int = 18,
    max_verify_cx: int = 50_000,
) -> list[BoundaryCase]:
    """Fit the selected package model twice per geometry, reusing fits for BB/SR.

    Model options override comparison defaults and use the model constructor's
    names. Geometry mismatches, missing optional dependencies and verification
    budget skips remain explicit rows, with predictions retained when available.
    Only predicates passing the required label and oracle checks enter simulation.
    Fits are fresh, not cached. Distance models receive periodic raster distances
    derived from the complete physical mask, including in the don't-care variant.
    """
    geometries = tuple(geometries)
    if not geometries or len(set(geometries)) != len(geometries):
        raise ValueError("Choose a nonempty sequence of distinct geometries.")
    if set(geometries).difference(GEOMETRIES):
        raise ValueError(f"Choose geometries from {GEOMETRIES}.")
    if not 1 <= max_verify_qubits <= 24 or max_verify_cx < 1:
        raise ValueError("Use max_verify_qubits in [1, 24] and max_verify_cx > 0.")
    cls = geometry_model_class(model_name)
    options = geometry_model_options(model_name, model_options, seed)
    if model_name == "quadtree":
        options.setdefault("prior_weight", 0.0)
    cls(**options)  # Catch unknown constructor options before any fits.
    options_json = json.dumps(options, sort_keys=True)
    cases = []
    for geometry in geometries:
        solid, shape = comparison_geometry(geometry, grid_bits)
        relevant = relevance_mask(solid)
        models, predictions, training = {}, {}, {}
        for method in ("learned", "learned_dc"):
            data = make_dataset(
                Geometry(geometry, solid), dont_care=method == "learned_dc"
            )
            record = dict(
                model_name=model_name,
                model_class=f"{cls.__module__}.{cls.__name__}",
                model_options=options_json,
                training_points=len(data),
                fit_seconds=np.nan,
                synthesis_seconds=np.nan,
                fit_call_seconds=np.nan,
                phase_status="not_run",
                status="prepared",
                reason="",
            )
            training[method] = record
            start = perf_counter()
            try:
                model = cls(**options)
                if getattr(model, "mode", None) == "signed_distance":
                    distances = signed_raster_distance(solid)[tuple(data.coords.T)]
                    model.fit(data, signed_distances=distances)
                    record["distance_supervision"] = "complete physical raster"
                else:
                    model.fit(data)
                models[method] = model
                predictions[method] = pred = model.predict_mask()
                required = relevant if method == "learned_dc" else np.ones_like(solid)
                mismatches = int(np.sum(pred[required] != solid[required]))
                record.update(
                    fit_seconds=model.fit_time,
                    synthesis_seconds=model.compile_time,
                    fit_call_seconds=perf_counter() - start,
                    predicate_mismatches=int(np.sum(pred != solid)),
                    required_mismatches=mismatches,
                )
                if mismatches:
                    record.update(
                        status="geometry_mismatch",
                        reason=f"{mismatches} required labels misclassified; tune MODEL_OPTIONS.",
                    )
                    continue
                oracle = model.compile()
                # Guard before constructing the circuit or allocating a statevector.
                qubits = sum(oracle.grid_bits) + 2 + oracle.num_work_qubits
                if qubits > max_verify_qubits or oracle.estimated_cx(1) > max_verify_cx:
                    record.update(
                        status="skipped_budget",
                        phase_status="skipped_budget",
                        reason="Controlled oracle exceeds the verification qubit/CX budget.",
                    )
                    continue
                check = verify_oracle_statevector(oracle, num_controls=1, seed=seed)
                valid = (
                    check["max_amplitude_error"] <= 1e-9
                    and check["workspace_leakage"] <= 1e-9
                )
                record.update(
                    phase_status="passed" if valid else "failed",
                    oracle_phase_error=check["max_amplitude_error"],
                    oracle_workspace_leakage=check["workspace_leakage"],
                )
                if not valid:
                    record.update(
                        status="validation_failed", reason="Oracle verification failed."
                    )
            except Exception as exc:
                record.update(
                    status="preparation_failed", reason=f"{type(exc).__name__}: {exc}"
                )
            finally:
                record["preparation_seconds"] = perf_counter() - start
        for boundary in BOUNDARIES:
            for method in METHODS:
                case = BoundaryCase(geometry, boundary, method, solid, relevant)
                case.record = dict(
                    geometry=geometry,
                    boundary=boundary,
                    method=method,
                    status="prepared",
                    reason="",
                    model_name="",
                    model_class="",
                    model_options="{}",
                    phase_status="not_applicable",
                    oracle_phase_error=np.nan,
                    predicate_mismatches=np.nan,
                    required_mismatches=np.nan,
                    backend="",
                    cost_compile_seconds=np.nan,
                    grid_size=solid.shape[0],
                    solid_points=int(solid.sum()),
                    dont_care_points=int((~relevant).sum()),
                    fit_seconds=0.0,
                    synthesis_seconds=0.0,
                    fit_call_seconds=0.0,
                    training_points=0,
                    build_seconds=np.nan,
                    compile_seconds=np.nan,
                    simulation_seconds=np.nan,
                    validation_seconds=np.nan,
                    qubits=np.nan,
                    cx=np.nan,
                    depth=np.nan,
                    max_amplitude_error=np.nan,
                    max_probability_l1=np.nan,
                    max_solid_probability=np.nan,
                    max_nonphysical_probability=np.nan,
                )
                if method == "analytical" and geometry != "rectangle":
                    case.record.update(
                        status="unsupported",
                        reason="Native segment reflection requires cuboid wall data.",
                    )
                elif method == "za" and geometry == "circle":
                    case.record.update(
                        status="unsupported",
                        reason="Native analytical circle ZA oracle is not implemented.",
                    )
                else:
                    start = perf_counter()
                    if method in training:
                        case.model = models.get(method)
                        case.record.update(training[method])
                        if case.record["status"] != "prepared":
                            cases.append(case)
                            continue
                        assert case.model is not None
                        case.lattice = make_learned_lattice(
                            case.model.compile(), boundary
                        )
                        links = link_metrics(
                            {boundary: solid}, {boundary: predictions[method]}
                        )
                        case.record.update(links)
                        if (
                            links["link_error_rate"]
                            or links["ancilla_violation_rate"]
                            or links["inadmissible_links"]
                        ):
                            case.record.update(
                                status="validation_failed",
                                reason="Physical-link verification failed.",
                            )
                            cases.append(case)
                            continue
                    else:
                        n = solid.shape[0]
                        case.lattice = ABLattice(
                            {
                                "lattice": {
                                    "dim": {"x": n, "y": n},
                                    "velocities": "d2q9",
                                },
                                "geometry": [dict(shape, boundary=boundary)],
                            }
                        )
                    case.circuit = ABQLBM(
                        case.lattice, use_agnostic_bcs=method != "analytical"
                    ).circuit
                    case.record.update(
                        build_seconds=perf_counter() - start,
                        qubits=case.circuit.num_qubits,
                    )
                cases.append(case)
    return cases


def _physical_indices(lattice: ABLattice, shape: tuple[int, int]) -> np.ndarray:
    """Indices for all x/y/D2Q9 states with all other registers clean."""
    x, y, v = np.indices((*shape, 9)).reshape(3, -1)
    return physical_indices(
        x, y, v, lattice.grid_index(0), lattice.grid_index(1), lattice.velocity_index()
    )


def run_boundary_case(
    case: BoundaryCase,
    *,
    steps: int = 6,
    seed: int = 7,
    max_qubits: int = 24,
    max_cx: int = 150_000,
    initial: np.ndarray | None = None,
    backend_method: str = "auto",
) -> BoundaryCase:
    """Execute a native ABQLBM circuit on Aer and validate it.

    Auto uses statevector through 20 qubits and MPS above that. MPS uses a
    1e-12 truncation threshold without a bond cap. Full snapshots are checked at
    1e-9 (statevector) or 1e-7 (MPS). No dense trajectory is retained. Runtime
    comparisons across different backends are not controlled speed comparisons.
    Reported runtime includes all saves. The coherent packet is a regression check.
    """
    if not isinstance(max_qubits, int) or not 1 <= max_qubits <= 24:
        raise ValueError("max_qubits must be an integer in [1, 24].")
    if not isinstance(steps, int) or not 1 <= steps <= 32:
        raise ValueError("steps must be an integer in [1, 32].")
    if case.record["status"] not in ("prepared", "passed"):
        return case
    if case.circuit is None or case.lattice is None:
        raise ValueError("Prepare the case before simulation.")
    if case.circuit.num_qubits > max_qubits:
        case.record.update(
            status="skipped_budget", reason=f"Exceeds {max_qubits}-qubit budget."
        )
        return case
    lattice = case.lattice
    psi0 = (
        comparison_initial_state(case.solid)
        if initial is None
        else np.asarray(initial, dtype=complex)
    )
    if psi0.shape != (*case.solid.shape, 9) or not np.isfinite(psi0).all():
        raise ValueError(
            "Initial amplitudes must be finite and have shape (nx, ny, 9)."
        )
    if np.any(np.abs(psi0[case.solid]) > 1e-12) or not np.isclose(
        np.sum(abs(psi0) ** 2), 1.0
    ):
        raise ValueError(
            "Initial amplitudes must be normalized and supported on fluid."
        )
    case.initial = psi0.copy()
    n, m = case.solid.shape
    indices = _physical_indices(lattice, case.solid.shape)
    # Prepare only the physical grid/velocity registers; scratch starts at zero.
    physical_qubits = lattice.grid_index() + lattice.velocity_index()
    physical_state = np.zeros(2 ** len(physical_qubits), complex)
    x, y, v = np.indices((n, m, 9))
    physical_state[(x + n * y + n * m * v).ravel()] = psi0.ravel()
    initial_circuit = QuantumCircuit(case.circuit.num_qubits)
    initial_circuit.append(StatePreparation(physical_state), physical_qubits)
    if backend_method not in ("auto", "statevector", "matrix_product_state"):
        raise ValueError("Choose auto, statevector, or matrix_product_state.")
    method = (
        ("statevector" if case.circuit.num_qubits <= 20 else "matrix_product_state")
        if backend_method == "auto"
        else backend_method
    )
    tolerance = 1e-9 if method == "statevector" else 1e-7
    backend = AerSimulator(
        method=method,
        max_parallel_threads=1,
        seed_simulator=seed,
        matrix_product_state_truncation_threshold=1e-12,
        matrix_product_state_max_bond_dimension=None,
    )
    case.record.update(
        backend=method,
        validation_tolerance=tolerance,
        one_statevector_mib=16 * 2**case.circuit.num_qubits / 2**20,
    )
    counts = compiled_counts(case.circuit, max_instructions=None, seed=seed)
    case.record.update(
        cost_compile_seconds=counts["transpile_seconds"], cx=counts["cx"], depth=counts["depth"]
    )
    if case.record["cx"] > max_cx:
        case.record.update(
            status="skipped_budget", reason=f"Exceeds {max_cx}-CX step budget."
        )
        return case
    start = perf_counter()
    step, preparation = transpile(
        [case.circuit, initial_circuit],
        backend=backend,
        optimization_level=0,
        qubits_initially_zero=False,
        seed_transpiler=seed,
        num_processes=1,
    )
    case.record.update(compile_seconds=perf_counter() - start, aer_gates=step.size())
    start = perf_counter()
    reference = ClassicalLBM({case.boundary: case.solid}).run(psi0, steps)
    case.reference = np.sum(abs(reference) ** 2, axis=3)
    validation_seconds = perf_counter() - start
    probabilities: list[np.ndarray] = []
    diagnostics: list[dict[str, float]] = []
    simulation_seconds = 0.0
    carried_state = None
    for t in range(steps + 1):
        start = perf_counter()
        if t == 0:
            execution = preparation.copy()
        else:
            execution = QuantumCircuit(step.num_qubits)
            if method == "matrix_product_state":
                execution.set_matrix_product_state(carried_state)
            else:
                execution.set_statevector(carried_state)
            execution.compose(step, inplace=True)
        if method == "matrix_product_state":
            execution.save_matrix_product_state()
        execution.save_statevector()
        result = backend.run(execution, shots=1).result()
        if not result.success:
            raise RuntimeError(f"Aer failed for {case.key}: {result.status}")
        data = result.data(0)
        state = np.asarray(data["statevector"])
        iteration_seconds = perf_counter() - start
        simulation_seconds += iteration_seconds
        start = perf_counter()
        # Full snapshots validate both physical amplitudes and scratch cleanup.
        amplitudes = state[indices].reshape(n, m, 9)
        rho = (
            Statevector(state).probabilities(qargs=lattice.grid_index()).reshape(m, n).T
        )
        probabilities.append(rho)
        diagnostics.append(
            dict(
                step=t,
                amplitude_error=float(np.max(abs(amplitudes - reference[t]))),
                probability_l1=float(np.sum(abs(rho - case.reference[t]))),
                total_probability=float(rho.sum()),
                solid_probability=float(rho[case.solid].sum()),
                nonphysical_probability=float(
                    max(0.0, rho.sum() - np.sum(abs(amplitudes) ** 2))
                ),
                execution_seconds=simulation_seconds
                - sum(d["execution_seconds"] for d in diagnostics),
            )
        )
        validation_seconds += perf_counter() - start
        carried_state = (
            data["matrix_product_state"] if method == "matrix_product_state" else state
        )
        del state, data, result
    case.record.update(
        simulation_seconds=simulation_seconds, validation_seconds=validation_seconds
    )
    case.probability = np.asarray(probabilities)
    case.diagnostics = pd.DataFrame(diagnostics)
    diag = case.diagnostics
    case.record.update(
        max_amplitude_error=float(diag.amplitude_error.max()),
        max_probability_l1=float(diag.probability_l1.max()),
        max_solid_probability=float(diag.solid_probability.max()),
        max_nonphysical_probability=float(diag.nonphysical_probability.max()),
        max_normalization_error=float(abs(diag.total_probability - 1).max()),
    )
    passed = (
        max(
            case.record[k]
            for k in (
                "max_amplitude_error",
                "max_probability_l1",
                "max_solid_probability",
                "max_nonphysical_probability",
                "max_normalization_error",
            )
        )
        < tolerance
    )
    case.record.update(
        status="passed" if passed else "validation_failed",
        reason=""
        if passed
        else "Native circuit disagrees with the physical reference, inspect diagnostics.",
    )
    return case


def run_boundary_comparison(
    cases: list[BoundaryCase],
    *,
    steps: int = 6,
    seed: int = 7,
    max_qubits: int = 24,
    max_cx: int = 150_000,
    backend_method: str = "auto",
) -> pd.DataFrame:
    """Run every case with explicit statuses and retain partial failure evidence."""
    for case in cases:
        try:
            run_boundary_case(
                case,
                steps=steps,
                seed=seed,
                max_qubits=max_qubits,
                max_cx=max_cx,
                backend_method=backend_method,
            )
        except Exception as exc:
            case.record.update(
                status="execution_failed", reason=f"{type(exc).__name__}: {exc}"
            )
        print(f"{case.key}: {case.record['status']}", flush=True)
    return pd.DataFrame([case.record for case in cases])


def save_boundary_comparison(
    cases: list[BoundaryCase], output: Path, settings: dict
) -> Path:
    """Save public case data, timings and provenance to a fresh run directory."""
    from .benchmark import versions

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame([case.record for case in cases])
    frame.to_csv(output / "comparison.csv", index=False)
    for case in cases:
        arrays: dict[str, Any] = dict(physical_solid=case.solid, relevant=case.relevant)
        if case.model is not None:
            arrays["predicate"] = case.model.predict_mask()
        elif case.method not in ("learned", "learned_dc"):
            arrays["predicate"] = case.solid
        if case.initial is not None:
            arrays["initial_amplitudes"] = case.initial
        if case.probability is not None:
            arrays.update(
                probability=case.probability, reference_probability=case.reference
            )
        np.savez_compressed(output / f"{case.key}.npz", **arrays)
        if case.diagnostics is not None:
            case.diagnostics.to_csv(output / f"{case.key}_validation.csv", index=False)
    package = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__),
        *sorted((package / "datadriven/models").glob("*.py")),
        package / "datadriven/classical.py",
        package / "datadriven/geometry.py",
        package / "components/ab/ab.py",
        package / "components/ab/reflection/agnosotic_reflection.py",
        package / "components/ab/reflection/standard_reflection.py",
    ]
    manifest = dict(
        settings=settings,
        versions=versions(),
        status_counts=frame.status.value_counts().to_dict(),
        source_sha256={
            str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        backend="Per case auto selection: statevector through 20 qubits. MPS above, one thread, no bond cap, truncation 1e-12",
        observable="simulator position probability; numerical MPS truncation, no finite shot measurements",
        training="two fresh fit attempts per selected geometry, reused for BB and SR. Per case timings overlap",
        model_configurations=frame.loc[
            frame.method.isin(["learned", "learned_dc"]),
            ["model_name", "model_class", "model_options"],
        ]
        .drop_duplicates()
        .to_dict(orient="records"),
        validation="predicate and all-fluid-link checks for learned cases. Coherent packet quantum regression",
        limitations=[
            "Collisionless D2Q9, periodic domain",
            "Staircase SR, not smooth normal reflection",
            "Unsupported and failed native baselines are not successful comparisons",
        ],
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output
