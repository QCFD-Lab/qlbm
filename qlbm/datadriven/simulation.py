"""Gate level verification and statevector simulation utilities for learned ZA boundary conditions."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ControlledGate

from .classical import BasisStates, ZAEmulator
from .operators import DataDrivenABLayout
from .oracles import CompiledOracle


@lru_cache(maxsize=4)
def aer_backend(method: str = "statevector", threads: int = 0):
    """A cached :class:`qiskit_aer.AerSimulator`."""
    from qiskit_aer import AerSimulator

    return AerSimulator(method=method, max_parallel_threads=threads)


def _bits_to_index(values: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    idx = np.zeros(len(values), dtype=np.int64)
    for bit, q in enumerate(qubits):
        idx |= ((values >> bit) & 1).astype(np.int64) << q
    return idx


def physical_indices(x, y, v, gx, gy, velocity):
    """Encode positions and D2Q9 velocities with all other registers clean."""
    return _bits_to_index(x, gx) | _bits_to_index(y, gy) | _bits_to_index(v, velocity)


def basis_indices(layout: DataDrivenABLayout, states: BasisStates) -> np.ndarray:
    """Statevector indices of basis states in the layout, ancillas as given, work qubits zero."""
    gx, gy = layout.grid_qubits()
    idx = physical_indices(states.x, states.y, states.v, gx, gy, layout.velocity_qubits())
    idx |= states.a_o.astype(np.int64) << layout.a_o()
    if layout.sr_register is not None:
        a_x, a_y, a_xy = layout.sr_qubits()
        idx |= (
            (states.a_x.astype(np.int64) << a_x)
            | (states.a_y.astype(np.int64) << a_y)
            | (states.a_xy.astype(np.int64) << a_xy)
        )
    return idx


def physical_to_statevector(layout: DataDrivenABLayout, psi: np.ndarray) -> np.ndarray:
    """Embed physical amplitudes ``psi[x, y, v]`` into the full statevector with clean ancillas."""
    x, y, v = np.nonzero(np.abs(psi) > 0)
    sv = np.zeros(2**layout.num_qubits, dtype=complex)
    sv[basis_indices(layout, BasisStates.clean(x, y, v))] = psi[x, y, v]
    return sv


def statevector_to_physical(
    layout: DataDrivenABLayout, sv: np.ndarray, shape: Tuple[int, int]
) -> Tuple[np.ndarray, float]:
    """Physical amplitudes on the clean ancilla subspace and the probability outside it."""
    nx, ny = shape
    xx, yy, vv = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(9), indexing="ij")
    idx = basis_indices(layout, BasisStates.clean(xx.ravel(), yy.ravel(), vv.ravel()))
    psi = np.asarray(sv)[idx].reshape(nx, ny, 9)
    return psi, float(max(0.0, 1.0 - np.sum(np.abs(psi) ** 2)))


def run_statevector(
    circuit: QuantumCircuit, initial: np.ndarray | None = None
) -> np.ndarray:
    """Final statevector of ``circuit`` on Aer, optionally starting from ``initial``."""
    backend = aer_backend()
    qc = QuantumCircuit(circuit.num_qubits)
    if initial is not None:
        qc.set_statevector(initial)
    qc.compose(
        transpile(circuit, backend, optimization_level=0, qubits_initially_zero=False),
        inplace=True,
    )
    qc.save_statevector()
    return np.asarray(backend.run(qc).result().data(0)["statevector"])


# ──────────────────────────────────────────────────────────────────────────────
# Oracle verification
# ──────────────────────────────────────────────────────────────────────────────


def verify_oracle_statevector(
    oracle: CompiledOracle, num_controls: int = 0, seed: int = 0
) -> Dict:
    r"""Check a random phase superposition of coordinates, controls and both target values.

    This is a numerical regression check. Use verify_oracle_basis for exhaustive 
    small grid clean work input checks. The result includes phase sensitive amplitude 
    error and workspace leakage.
    """
    qc = oracle.standalone_circuit(num_controls)
    if qc.num_qubits > 24:
        raise ValueError("Statevector verification is limited to 24 qubits.")
    n_grid = int(sum(oracle.grid_bits))
    target_index = n_grid + num_controls
    n_in = target_index + 1
    rng = np.random.default_rng(seed)
    amps_in = np.exp(2j * np.pi * rng.random(2**n_in)) / np.sqrt(2**n_in)
    initial = np.zeros(2**qc.num_qubits, dtype=complex)
    initial[: 2**n_in] = amps_in
    out = run_statevector(qc, initial)

    inputs = np.arange(2**n_in)
    coords = np.stack(
        [
            (inputs >> int(sum(oracle.grid_bits[:d]))) & (2 ** oracle.grid_bits[d] - 1)
            for d in range(len(oracle.grid_bits))
        ],
        axis=1,
    )
    f = oracle.evaluate(coords)
    ctrl_all = ((inputs >> n_grid) & (2**num_controls - 1)) == (2**num_controls - 1)
    target_bit = (f & ctrl_all).astype(np.int64)
    expected = np.zeros_like(initial)
    expected[inputs ^ (target_bit << target_index)] = amps_in
    fidelity = float(np.abs(np.vdot(expected, out)) ** 2)
    return {
        "fidelity": fidelity,
        "max_amplitude_error": float(np.max(np.abs(expected - out))),
        "workspace_leakage": float(np.sum(np.abs(out[2**n_in :]) ** 2)),
        "num_qubits": qc.num_qubits,
        "points": int(2**n_grid),
    }


def classical_reversible_truth_table(
    qc: QuantumCircuit, input_qubits: Sequence[int], target: int
) -> np.ndarray:
    """Truth table of a circuit made of X/CX/CCX/MCX gates (with control states), by bitwise simulation.

    Scales to large grids for ESOP oracles that cannot be simulated as statevectors.
    """
    n_in = len(input_qubits)
    inputs = np.arange(2**n_in, dtype=np.int64)
    bits = np.zeros((2**n_in, qc.num_qubits), dtype=bool)
    for k, q in enumerate(input_qubits):
        bits[:, q] = (inputs >> k) & 1
    for inst in qc.data:
        name = inst.operation.name
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        if name == "x":
            bits[:, qubits[0]] ^= True
        elif (
            isinstance(inst.operation, ControlledGate)
            and inst.operation.base_gate.name == "x"
        ):
            ctrls, tgt = qubits[:-1], qubits[-1]
            state = inst.operation.ctrl_state
            cond = np.ones(len(inputs), dtype=bool)
            for k, c in enumerate(ctrls):
                cond &= bits[:, c] == bool((state >> k) & 1)
            bits[:, tgt] ^= cond
        elif name == "barrier":
            continue
        else:
            raise ValueError(f"Gate {name} is not a classical reversible gate.")
    other = [q for q in range(qc.num_qubits) if q not in input_qubits and q != target]
    if other and bits[:, other].any():
        raise AssertionError("Work qubits are not returned clean.")
    return bits[:, target]


# ──────────────────────────────────────────────────────────────────────────────
# Operator verification and dynamics
# ──────────────────────────────────────────────────────────────────────────────


def verify_step_against_emulator(
    layout: DataDrivenABLayout, step: QuantumCircuit, fluid: np.ndarray, seed: int = 0
) -> Dict:
    """Compare one gate level time step with the bit exact emulator on a random superposition of all fluid links."""
    rng = np.random.default_rng(seed)
    nx, ny = fluid.shape
    fx, fy = np.nonzero(fluid)
    x = np.repeat(fx, 9)
    y = np.repeat(fy, 9)
    v = np.tile(np.arange(9), len(fx))
    amps = np.exp(2j * np.pi * rng.random(len(x))) / np.sqrt(len(x))
    init_states = BasisStates.clean(x, y, v)
    initial = np.zeros(2**layout.num_qubits, dtype=complex)
    initial[basis_indices(layout, init_states)] = amps
    out = run_statevector(step, initial)

    emulator = ZAEmulator({bc: o.mask() for bc, o in layout.oracles.items()})
    final = emulator.step(init_states)
    expected = np.zeros_like(initial)
    np.add.at(expected, basis_indices(layout, final), amps)
    fidelity = float(np.abs(np.vdot(expected, out)) ** 2)
    return {
        "fidelity": fidelity,
        "max_amplitude_error": float(np.max(np.abs(expected - out))),
        "emulated_dirty_fraction": float(np.mean(~final.ancilla_clean)),
        "num_qubits": layout.num_qubits,
        "num_links": int(len(x)),
    }


class QuantumQLBMSimulator:
    """Multi step statevector simulation of a data-driven ABQLBM time step circuit on Aer.

    Parameters
    ----------
    layout : DataDrivenABLayout
        The qubit layout.
    step : QuantumCircuit
        One time step (e.g. :class:`.DataDrivenABQLBM` circuit).
    """

    def __init__(self, layout: DataDrivenABLayout, step: QuantumCircuit):
        self.layout = layout
        self.backend = aer_backend()
        self.step = transpile(
            step, self.backend, optimization_level=0, qubits_initially_zero=False
        )

    def run(
        self, psi0: np.ndarray, num_steps: int, reference: np.ndarray | None = None
    ) -> Dict[str, np.ndarray]:
        """Simulate ``num_steps`` steps from physical amplitudes ``psi0[x, y, v]``.

        Parameters
        ----------
        psi0 : np.ndarray
            Initial physical amplitudes.
        num_steps : int
            Number of time steps.
        reference : np.ndarray | None
            Optional predicted amplitude trajectory ``(T+1, nx, ny, 9)`` (e.g. from :class:`.ZAEmulator`).
            If given, the amplitudes on its support are saved at every step to compute the fidelity.

        Returns
        -------
        Dict[str, np.ndarray]
            ``density`` ``(T+1, nx, ny)`` (all ancilla branches), ``clean_probability`` ``(T+1,)``,
            and ``fidelity`` ``(T+1,)`` if a reference is given.
        """
        layout = self.layout
        nx, ny = psi0.shape[:2]
        gx, gy = layout.grid_qubits()
        grid_qubits = gx + gy
        anc = layout.ancilla_qubits()
        qc = QuantumCircuit(layout.num_qubits)
        qc.set_statevector(physical_to_statevector(layout, psi0))
        supports: List[Tuple[np.ndarray, np.ndarray]] = []
        for t in range(1, num_steps + 1):
            qc.compose(self.step, inplace=True)
            qc.save_probabilities(grid_qubits, label=f"rho_{t}")
            qc.save_probabilities(anc, label=f"anc_{t}")
            if reference is not None:
                x, y, v = np.nonzero(np.abs(reference[t]) > 1e-14)
                idx = basis_indices(layout, BasisStates.clean(x, y, v))
                supports.append((idx, reference[t][x, y, v]))
                qc.save_amplitudes([int(i) for i in idx], label=f"amp_{t}")
        data = self.backend.run(qc).result().data(0)

        rho0 = np.sum(np.abs(psi0) ** 2, axis=2)
        density = [rho0]
        clean = [1.0]
        fidelity = [1.0]
        for t in range(1, num_steps + 1):
            p = np.asarray(data[f"rho_{t}"])
            # Probabilities are ordered by the integer of grid_qubits (little endian: x bits then y bits).
            density.append(_grid_probs_to_xy(p, len(gx), len(gy)))
            clean.append(float(np.asarray(data[f"anc_{t}"])[0]))
            if reference is not None:
                _, ref_amps = supports[t - 1]
                amps = np.asarray(data[f"amp_{t}"])
                fidelity.append(
                    float(
                        np.abs(np.vdot(ref_amps, amps)) ** 2
                        / np.sum(np.abs(ref_amps) ** 2)
                    )
                )
        out = {"density": np.stack(density), "clean_probability": np.array(clean)}
        if reference is not None:
            out["fidelity"] = np.array(fidelity)
        return out


def _grid_probs_to_xy(p: np.ndarray, nx_bits: int, ny_bits: int) -> np.ndarray:
    """Reshape marginal probabilities over ``[x bits, y bits]`` into ``rho[x, y]``."""
    return np.asarray(p).reshape(2**ny_bits, 2**nx_bits).T


def make_learned_lattice(oracle: CompiledOracle, boundary: str = "bounceback"):
    """Attach a learned predicate to the standard D2Q9 ABLattice registers."""
    from qlbm.lattice import ABLattice

    if boundary not in ("bounceback", "specular"):
        raise ValueError("Choose bounceback or specular.")
    nx, ny = (2**n for n in oracle.grid_bits)
    return ABLattice(
        {"lattice": {"dim": {"x": nx, "y": ny}, "velocities": "d2q9"}, "geometry": []},
        boundary_oracles={boundary: oracle},
    )


def boundary_block_circuit(oracle: CompiledOracle, boundary: str = "bounceback"):
    """An executable, grouped view of the native ABQLBM time step.

    The two block definitions are the actual native streaming and ZA reflection
    circuits. Decomposition exposes their gates without changing the algorithm.
    BB/SR is a classical construction choice, not an extra encoded quantum input.
    """
    from qlbm.components.ab.reflection import ABZoneAgnosticReflectionOperator
    from qlbm.components.ab.streaming import ABStreamingOperator

    lattice = make_learned_lattice(oracle, boundary)
    circuit = lattice.circuit.copy_empty_like()
    stream = ABStreamingOperator(lattice).circuit
    reflection = ABZoneAgnosticReflectionOperator(lattice, None).circuit
    circuit.append(stream.to_gate(label="Streaming S"), circuit.qubits)
    circuit.append(
        reflection.to_gate(
            label="BB boundary [geometry oracle]"
            if boundary == "bounceback"
            else "SR boundary [geometry oracle + directional queries]"
        ),
        circuit.qubits,
    )
    return lattice, circuit


def run_standard_simulation(
    oracle: CompiledOracle,
    output,
    *,
    boundary: str = "bounceback",
    initial_position: tuple[int, int] = (0, 0),
    initial_velocity: int = 1,
    steps: int = 3,
    shots: int = 256,
    seed: int = 7,
    physical_mask: np.ndarray | None = None,
    max_qubits: int = 20,
) -> dict:
    """Run a fitted oracle with qlbm's SimulationConfig and QiskitRunner.

    This bounded example prepares a single position/velocity basis state. It
    never fits or changes the oracle. Supply the physical mask when approximate
    or don't-care predicates differ from the intended geometry.
    """
    import hashlib
    import json
    from importlib.metadata import version
    from pathlib import Path

    from qiskit_aer import AerSimulator

    from qlbm.components.ab import ABQLBM, ABGridMeasurement
    from qlbm.components.common import EmptyPrimitive
    from qlbm.infra.runner import QiskitRunner, SimulationConfig

    lattice = make_learned_lattice(oracle, boundary)
    shape = tuple(2**n for n in oracle.grid_bits)
    if len(initial_position) != 2 or any(
        not isinstance(p, (int, np.integer)) or not 0 <= p < n
        for p, n in zip(initial_position, shape)
    ):
        raise ValueError("Initial position must be a valid lattice coordinate.")
    if (
        not isinstance(initial_velocity, (int, np.integer))
        or not 0 <= initial_velocity < 9
    ):
        raise ValueError("Initial velocity must be a D2Q9 index in [0, 8].")
    if (
        not isinstance(steps, int)
        or steps < 1
        or not isinstance(shots, int)
        or shots < 1
    ):
        raise ValueError("steps and shots must be positive integers.")
    if lattice.circuit.num_qubits > max_qubits:
        raise ValueError("Circuit exceeds the declared statevector qubit budget.")
    mask = oracle.mask() if physical_mask is None else np.asarray(physical_mask)
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError(
            "physical_mask must be a Boolean mask matching the oracle grid."
        )
    if mask[initial_position]:
        raise ValueError("Initial position must be physical fluid.")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    initial = lattice.circuit.copy_empty_like()
    for value, register in [
        (initial_position[0], lattice.grid_index(0)),
        (initial_position[1], lattice.grid_index(1)),
        (initial_velocity, lattice.velocity_index()),
    ]:
        for bit, index in enumerate(register):
            if (int(value) >> bit) & 1:
                initial.x(index)
    backend = AerSimulator(
        method="statevector", seed_simulator=seed, max_parallel_threads=1
    )
    config = SimulationConfig(
        initial_conditions=initial,
        algorithm=ABQLBM(lattice, use_agnostic_bcs=True),
        postprocessing=EmptyPrimitive(lattice),
        measurement=ABGridMeasurement(lattice),
        target_platform="QISKIT",
        compiler_platform="QISKIT",
        optimization_level=0,
        execution_backend=backend,
        sampling_backend=None,
        statevector_sampling=False,
    )
    config.validate()
    config.prepare_for_simulation()
    QiskitRunner(config, lattice).run(
        steps, shots, str(output), statevector_snapshots=True
    )
    np.save(output / "physical_solid.npy", mask)
    manifest = dict(
        schema_version=2,
        purpose="standard-runner integration example",
        boundary=boundary,
        oracle=oracle.summary(),
        grid_shape=list(shape),
        initial_position=list(initial_position),
        initial_velocity=int(initial_velocity),
        steps=steps,
        shots=shots,
        seed=seed,
        qubits=lattice.circuit.num_qubits,
        physical_mask_source="supplied"
        if physical_mask is not None
        else "oracle_predicate",
        physical_mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        versions={
            name: version(name) for name in ("qlbm", "qiskit", "qiskit-aer", "numpy")
        },
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_geometry_simulation(
    geometry: str = "rectangle",
    model_name: str = "tree",
    boundary: str = "bounceback",
    *,
    output=None,
    grid_bits: int = 3,
    sample_fraction: float = 1.0,
    model_options: dict | None = None,
    geometry_options: dict | None = None,
    cache_dir=None,
    retrain: bool = False,
    seed: int = 0,
    initial_position: tuple[int, int] | None = None,
    initial_velocity: int = 1,
    steps: int = 3,
    shots: int = 256,
    max_qubits: int = 20,
) -> dict:
    """Convenience workflow shared by notebooks and the simulation CLI.

    Train/load geometry -> compile -> standard runner. ``neuralnet`` is an
    occupancy MLP. The named SIREN/hash/adaptive models remain separate choices.
    Sparse sampling can produce geometric errors, which are recorded.
    With ``distance``, distances come from the known reference raster.
    """
    import json
    import os
    from datetime import datetime, timezone
    from pathlib import Path

    from .benchmark import fit_or_load_model
    from .dataset import sample_data
    from .geometry import make_geometry, signed_raster_distance
    from .metrics import classification_metrics, link_metrics
    from .models import geometry_model_class, geometry_model_options

    aliases = {"bb": "bounceback", "sr": "specular", "specularreflection": "specular"}
    boundary = aliases.get(boundary.lower(), boundary.lower())
    if boundary not in ("bounceback", "specular"):
        raise ValueError("Choose bounceback/BB or specular/specularreflection/SR.")
    if not isinstance(grid_bits, int) or not 1 <= grid_bits <= 8:
        raise ValueError(
            "grid_bits must be an integer in [1, 8] for this bounded demo."
        )
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1].")
    truth = make_geometry(geometry, grid_bits, **dict(geometry_options or {})).mask
    train = (
        np.arange(truth.size)
        if sample_fraction == 1
        else np.random.default_rng(seed).permutation(truth.size)[
            : max(1, int(sample_fraction * truth.size))
        ]
    )
    data = sample_data(truth, train)
    cls = geometry_model_class(model_name)
    options = geometry_model_options(model_name, model_options, seed)
    fit_options = (
        {"signed_distances": signed_raster_distance(truth).ravel()[train]}
        if model_name == "distance"
        else {}
    )
    model = fit_or_load_model(
        cls,
        data,
        model_options=options,
        fit_options=fit_options,
        cache_dir=(
            cache_dir
            if cache_dir is not None
            else os.environ.get(
                "QLBM_MODEL_CACHE", str(Path.home() / ".cache/qlbm/geometry-models")
            )
        ),
        retrain=retrain,
    )
    if initial_position is None:
        fluid = np.argwhere(~truth)
        if len(fluid) == 0:
            raise ValueError("The geometry has no physical fluid cell.")
        directions = np.array(
            [
                (0, 0),
                (1, 0),
                (0, 1),
                (-1, 0),
                (0, -1),
                (1, 1),
                (-1, 1),
                (-1, -1),
                (1, -1),
            ]
        )
        if (
            not isinstance(initial_velocity, (int, np.integer))
            or not 0 <= initial_velocity < 9
        ):
            raise ValueError("Initial velocity must be a D2Q9 index in [0, 8].")
        arrivals = (fluid + directions[initial_velocity]) % np.array(truth.shape)
        incoming = fluid[truth[tuple(arrivals.T)]]
        initial_position = tuple(
            int(p) for p in (incoming[0] if len(incoming) else fluid[0])
        )
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = (
            Path("outputs/datadriven/standard_runner")
            / f"{geometry}_{model_name}_{boundary}"
            / stamp
        )
    manifest = run_standard_simulation(
        model.compile(),
        output,
        boundary=boundary,
        initial_position=initial_position,
        initial_velocity=initial_velocity,
        steps=steps,
        shots=shots,
        seed=seed,
        physical_mask=truth,
        max_qubits=max_qubits,
    )
    pred = model.predict_mask()
    manifest.update(
        geometry=geometry,
        model=model_name,
        model_options=options,
        geometry_options=dict(geometry_options or {}),
        sample_fraction=sample_fraction,
        training_points=len(train),
        cache=model.cache_info_,
        fit_seconds=model.fit_time,
        synthesis_seconds=model.compile_time,
        classification=classification_metrics(pred, truth),
        boundary_links=link_metrics({boundary: truth}, {boundary: pred}),
        output=str(Path(output).resolve()),
    )
    np.savez_compressed(
        Path(output) / "geometry_model_data.npz",
        truth=truth,
        prediction=pred,
        training_indices=train,
        training_coords=data.coords,
        training_labels=data.labels,
    )
    (Path(output) / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
