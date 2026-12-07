"""Classification, physics, and circuit metrics for data-driven boundary conditions."""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter
from typing import Dict, Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile

from .classical import D2Q9, BasisStates, ClassicalLBM, ZAEmulator
from .geometry import relevance_mask

HERON_BASIS = ["cz", "rz", "sx", "x", "id"]
CX_BASIS = ["cx", "u"]


def classification_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """Pointwise and ZA classification metrics of a learned solid mask.

    ``relevant_*`` metrics are restricted to the points at which a ZA oracle is queried
    (all fluid points and the solid shell). The remaining deep interior points are don't-cares.
    """
    rel = relevance_mask(true)
    shell = true & rel
    inter = np.sum(pred & true & rel)
    union = np.sum((pred | true) & rel)
    fluid = ~true
    return {
        "accuracy": float(np.mean(pred == true)),
        "relevant_accuracy": float(np.mean(pred[rel] == true[rel])),
        "relevant_errors": int(np.sum(pred[rel] != true[rel])),
        "relevant_iou": float(inter / union) if union else 1.0,
        "false_solid": int(np.sum(pred & fluid)),
        "false_fluid_shell": int(np.sum(~pred & shell)),
        "dont_care_points": int(np.sum(~rel)),
    }


def _compare_fluid_links(lbm, learned):
    """Compare the emulated and exact updates from every physical fluid link."""
    x, y, v = lbm.fluid_links()
    xo, yo, vo, admissible = lbm.link_map(x, y, v)
    em = ZAEmulator(learned).step(BasisStates.clean(x, y, v))
    same = (em.x == xo) & (em.y == yo) & (em.v == vo) & em.ancilla_clean
    return x, y, v, same, admissible, em.ancilla_clean


def link_metrics(
    true_solids: Dict[str, np.ndarray], learned: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """One step link level comparison of learned ZA boundaries against exact classical boundary conditions.

    Links start at every true fluid point. False solid predictions remain in the
    denominator. excluded_common_fluid_links reports what an intersection only
    comparison would omit.

    Returns
    -------
    Dict[str, float]
        ``link_error_rate`` (fraction of links whose destination differs),
        ``reflection_accuracy`` (fraction of truly reflected links reflected exactly),
        ``false_reflection_rate`` (fraction of free links that the learned boundary alters),
        ``ancilla_violation_rate`` (fraction of links leaving dirty ancillas),
        ``inadmissible_links`` (exact rule sends a population into the solid).
    """
    lbm = ClassicalLBM(true_solids)
    learned_solid = np.zeros_like(lbm.solid)
    for m in learned.values():
        learned_solid |= m
    start = ~lbm.solid
    excluded = start & learned_solid
    x, y, v, same, admissible, clean = _compare_fluid_links(lbm, learned)
    nx, ny = lbm.shape
    d = D2Q9[v]
    free = ~lbm.solid[(x + d[:, 0]) % nx, (y + d[:, 1]) % ny]
    reflected = ~free
    return {
        "links": int(len(x)),
        "excluded_common_fluid_links": int(9 * np.sum(excluded)),
        "link_error_rate": float(np.mean(~same)),
        "reflection_accuracy": float(np.mean(same[reflected]))
        if reflected.any()
        else 1.0,
        "false_reflection_rate": float(np.mean(~same[free])) if free.any() else 0.0,
        "ancilla_violation_rate": float(np.mean(~clean)),
        "inadmissible_links": int(np.sum(~admissible)),
    }


def erroneous_link_mask(
    true_solids: Dict[str, np.ndarray], learned: Dict[str, np.ndarray]
) -> np.ndarray:
    """Boolean array ``E[x, y, v]`` of fluid links whose one-step outcome differs from the exact rule."""
    lbm = ClassicalLBM(true_solids)
    x, y, v, same, _, _ = _compare_fluid_links(lbm, learned)
    out = np.zeros(lbm.shape + (9,), dtype=bool)
    out[x, y, v] = ~same
    return out


def density_error_bound(
    reference_probabilities: np.ndarray, erroneous: np.ndarray
) -> np.ndarray:
    r"""Upper bound :math:`\|p_t - \hat p_t\|_1 \leq 2\sum_{s<t} p_s(E)` on the distribution error.

    Both evolutions are permutations of the same basis, so the error can only grow through
    probability mass on erroneous links :math:`E`.
    """
    mass = np.array([np.sum(p[erroneous]) for p in reference_probabilities])
    return np.concatenate([[0.0], 2 * np.cumsum(mass[:-1])])


def trajectory_metrics(
    reference: np.ndarray,
    test_density: np.ndarray,
    true_solid: np.ndarray,
    *,
    representation: str | None = None,
) -> Dict[str, np.ndarray]:
    """Density errors of a trajectory against a reference amplitude or probability trajectory ``(T+1, nx, ny, 9)``."""
    if representation not in (None, "amplitudes", "probabilities"):
        raise ValueError("representation must be amplitudes or probabilities.")
    if representation is None and not np.iscomplexobj(reference):
        raise ValueError("Specify representation for real-valued reference arrays.")
    ref_p = (
        np.abs(reference) ** 2
        if representation == "amplitudes"
        or (representation is None and np.iscomplexobj(reference))
        else reference
    )
    ref_rho = ref_p.sum(axis=3)
    return {
        "density_l1": np.abs(ref_rho - test_density).sum(axis=(1, 2)),
        "density_linf": np.abs(ref_rho - test_density).max(axis=(1, 2)),
        "total_mass": test_density.sum(axis=(1, 2)),
        "mass_in_true_solid": np.array([rho[true_solid].sum() for rho in test_density]),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Circuit metrics
# ──────────────────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def aer_gate_target():
    """The Qiskit Aer gate set as a width unlimited :class:`qiskit.transpiler.Target`.

    ``AerSimulator().target`` is capped by the memory needed for statevector simulation. It is 
    29 qubits on a typical laptop. Cost measurements only need its gate set, which this copy 
    provides for any width.
    """
    from qiskit.transpiler import Target
    from qiskit_aer import AerSimulator

    aer = AerSimulator().target
    target = Target(num_qubits=None)
    for name in aer.operation_names:
        target.add_instruction(aer.operation_from_name(name), name=name)
    return target


def circuit_metrics(
    qc: QuantumCircuit,
    targets: Sequence[str] = ("aer", "cx", "heron"),
    optimization_level: int = 0,
) -> Dict[str, float]:
    """Transpiled depth and gate counts.

    Parameters
    ----------
    qc : QuantumCircuit
        The circuit.
    targets : Sequence[str]
        ``"aer"`` (Qiskit Aer native gates, as in the ZA paper), ``"cx"`` (``cx`` + ``u``),
        ``"heron"`` (IBM Heron ``cz``, ``rz``, ``sx``, ``x``).
    optimization_level : int
        Qiskit preset optimization level.
    """
    out: Dict[str, float] = {"qubits": qc.num_qubits}
    for target in targets:
        if target == "aer":
            t = transpile(
                qc,
                target=aer_gate_target(),
                optimization_level=optimization_level,
                qubits_initially_zero=False,
            )
            out["aer_depth"] = t.depth()
            out["aer_size"] = t.size()
        elif target == "cx":
            t = transpile(
                qc,
                basis_gates=CX_BASIS,
                optimization_level=optimization_level,
                qubits_initially_zero=False,
            )
            out["cx_depth"] = t.depth()
            out["cx_count"] = t.count_ops().get("cx", 0)
            out["cx_size"] = t.size()
        elif target == "heron":
            t = transpile(
                qc,
                basis_gates=HERON_BASIS,
                optimization_level=optimization_level,
                qubits_initially_zero=False,
            )
            out["heron_depth"] = t.depth()
            out["cz_count"] = t.count_ops().get("cz", 0)
        else:
            raise ValueError(f"Unknown target {target}")
    return out


def prediction_metrics(pred, truth, indices):
    """Classification errors restricted to the supplied grid indices."""
    actual, expected = pred.ravel()[indices], truth.ravel()[indices]
    rates = [
        float(np.mean(actual[expected == c] != c))
        for c in [False, True]
        if np.any(expected == c)
    ]
    union = np.sum(actual | expected)
    return dict(
        error=float(np.mean(actual != expected)),
        balanced_error=float(np.mean(rates)) if len(rates) == 2 else np.nan,
        solid_iou=float(np.sum(actual & expected) / union) if union else 1.0,
        solid_recall=float(np.mean(actual[expected])) if expected.any() else np.nan,
        both_classes=bool(len(rates) == 2),
    )


def compiled_counts(circuit, *, max_instructions=1_000_000, seed=0):
    """Measure CX gates and depth in a fixed basis under an optional instruction cap."""
    if max_instructions is not None and len(circuit.data) > max_instructions:
        return dict(
            cx=np.nan,
            depth=np.nan,
            qubits=circuit.num_qubits,
            transpile_seconds=np.nan,
            cost_status="skipped_instruction_budget",
        )
    begin = perf_counter()
    qc = transpile(
        circuit,
        basis_gates=["u", "cx"],
        optimization_level=0,
        qubits_initially_zero=False,
        seed_transpiler=seed,
    )
    return dict(
        cost_status="measured",
        cx=int(qc.count_ops().get("cx", 0)),
        depth=qc.depth(),
        qubits=qc.num_qubits,
        transpile_seconds=perf_counter() - begin,
    )
