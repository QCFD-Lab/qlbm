"""Sampling and time-loop behaviour of the :class:`.QiskitRunner`."""

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator, StatevectorSimulator
from qiskit_aer.noise import (  # type: ignore[import-untyped]
    NoiseModel,
    ReadoutError,
)

from qlbm.components.common import EmptyPrimitive
from qlbm.components.ms import MSQLBM, GridMeasurement, MSInitialConditions
from qlbm.components.spacetime import (
    PointWiseSpaceTimeInitialConditions,
    SpaceTimeGridVelocityMeasurement,
    SpaceTimeQLBM,
)
from qlbm.infra.compiler import CircuitCompiler
from qlbm.infra.result import SpaceTimeResult
from qlbm.infra.runner import QiskitRunner
from qlbm.infra.runner.simulation_config import SimulationConfig
from qlbm.lattice import MSLattice
from qlbm.lattice.lattices.spacetime_lattice import SpaceTimeLattice
from qlbm.tools.exceptions import ExecutionException

OUTPUT_DIR = "test/artifacts"
NUM_STEPS = 2
SHOTS = 20000


def ms_config(sampling_backend=AerSimulator(method="statevector")):
    """A collisionless MS configuration with statevector sampling."""
    lattice = MSLattice("test/resources/symmetric_2d_1_obstacle.json")
    config = SimulationConfig(
        initial_conditions=MSInitialConditions(lattice),
        algorithm=MSQLBM(lattice),
        postprocessing=EmptyPrimitive(lattice),
        measurement=GridMeasurement(lattice),
        target_platform="QISKIT",
        compiler_platform="QISKIT",
        optimization_level=0,
        statevector_sampling=True,
        execution_backend=AerSimulator(method="statevector"),
        sampling_backend=sampling_backend,
    )
    config.validate()
    config.prepare_for_simulation()
    return config, lattice


def test_statevector_sampling_matches_aer_counts():
    """Counts drawn from the saved statevector follow the same distribution, in the same format, as an Aer measurement of it."""
    config, lattice = ms_config()
    runner = QiskitRunner(config, lattice, seed=7)

    circuit = QuantumCircuit(*(config.measurement.qregs + config.measurement.cregs))
    circuit.compose(config.initial_conditions, inplace=True)
    circuit.compose(config.algorithm, inplace=True)
    circuit.save_statevector(label="step")
    statevector = config.execution_backend.run(circuit).result().data(0)["step"]

    measurement = QuantumCircuit(*(config.measurement.qregs + config.measurement.cregs))
    measurement.compose(runner.statevector_to_circuit(statevector), inplace=True)
    measurement.compose(config.postprocessing, inplace=True)
    measurement.compose(config.measurement, inplace=True)
    aer_counts = (
        config.sampling_backend.run(measurement, shots=SHOTS).result().get_counts()
    )

    counts = runner._sample(statevector, SHOTS)

    assert sum(counts.values()) == SHOTS
    assert {len(key) for key in counts} == {len(key) for key in aer_counts}
    tolerance = 4 / np.sqrt(SHOTS)
    for key in set(counts) | set(aer_counts):
        assert abs(counts.get(key, 0) - aer_counts.get(key, 0)) / SHOTS < tolerance


def reference_trajectory(config, num_steps):
    """The per-step statevectors computed by qiskit's own ``Statevector`` evolution."""
    state = Statevector.from_instruction(config.initial_conditions)
    trajectory = [np.asarray(state.data)]
    for _ in range(num_steps):
        state = state.evolve(config.algorithm)
        trajectory.append(np.asarray(state.data))
    return trajectory


def saved_trajectory(directory, num_steps):
    """The statevectors a runner wrote to ``directory``."""
    return [
        np.load(f"{directory}/statevectors/step_{step}.npy")
        for step in range(num_steps + 1)
    ]


def test_snapshot_loop_reproduces_the_statevector_evolution(monkeypatch, tmp_path):
    """The snapshot loop writes the trajectory qiskit's ``Statevector`` evolution gives, with one snapshot per job."""
    config, lattice = ms_config()
    reference = reference_trajectory(config, NUM_STEPS)
    jobs = []
    sizes = []
    backend_run = config.execution_backend.run

    def counting_run(circuit, **kwargs):
        jobs.append(circuit.count_ops().get("save_statevector", 0))
        sizes.append(circuit.size())
        return backend_run(circuit, **kwargs)

    monkeypatch.setattr(config.execution_backend, "run", counting_run)
    directory = str(tmp_path)
    QiskitRunner(config, lattice, save_statevector_to_disk=True, seed=1).run(
        NUM_STEPS, SHOTS, directory, statevector_snapshots=True
    )

    # Memory grows with the step count if jobs hold more snapshots or gates over time.
    assert jobs == [1] * (NUM_STEPS + 1)
    assert len(set(sizes[1:])) == 1  # Step 0 has no algorithm.
    for step, (saved, expected) in enumerate(
        zip(saved_trajectory(directory, NUM_STEPS), reference, strict=True)
    ):
        np.testing.assert_allclose(saved, expected, atol=1e-12, err_msg=f"step {step}")


def test_measurement_circuit_with_gates_is_rejected_under_statevector_sampling(
    monkeypatch,
):
    """Sampling the saved statevector reproduces only a measure-only measurement circuit."""
    config, lattice = ms_config()
    measurement = QuantumCircuit(*(config.measurement.qregs + config.measurement.cregs))
    measurement.h(0)
    measurement.compose(config.measurement, inplace=True)
    config.measurement = measurement
    runner = QiskitRunner(config, lattice, seed=3)

    def unexpected_run(*args, **kwargs):
        pytest.fail("The measurement must be rejected before anything is simulated.")

    monkeypatch.setattr(config.execution_backend, "run", unexpected_run)
    with pytest.raises(ExecutionException, match="measure-only"):
        runner.run(0, 16, f"{OUTPUT_DIR}/gated-measurement", statevector_snapshots=True)


@pytest.mark.parametrize(
    "pairs",
    [
        [(0, 0), (0, 1)],  # One qubit into two bits.
        [(0, 0), (0, 0)],  # The same measurement twice.
        [(0, 0), (1, 0)],  # Two qubits into one bit: can give wrong counts silently.
    ],
)
def test_repeated_measurement_is_rejected_under_statevector_sampling(pairs):
    """Sampling the saved statevector needs every qubit and classical bit at most once."""
    config, lattice = ms_config()
    measurement = QuantumCircuit(*(config.measurement.qregs + config.measurement.cregs))
    for qubit, clbit in pairs:
        measurement.measure(qubit, clbit)
    config.measurement = measurement

    with pytest.raises(ExecutionException, match="at most once"):
        QiskitRunner(config, lattice).run(0, 16, f"{OUTPUT_DIR}/repeated-measurement")


def test_sampling_backend_is_optional_with_statevector_sampling():
    """With statevector sampling the configuration validates and runs without a sampling backend."""
    config, lattice = ms_config(sampling_backend=None)
    result = QiskitRunner(config, lattice, seed=3).run(
        1, 128, f"{OUTPUT_DIR}/no-sampling-backend", statevector_snapshots=True
    )
    assert result is not None


def test_spacetime_reinitialization_is_not_transpiled_for_aer():
    """The re-synthesised initial conditions run unchanged on Aer; transpiling them would give the same state."""
    lattice = SpaceTimeLattice(
        1,
        {
            "lattice": {"dim": {"x": 8}, "velocities": "D1Q2"},
            "geometry": [{"shape": "cuboid", "x": [3, 4], "boundary": "bounceback"}],
        },
    )
    backend = AerSimulator(method="statevector")
    reinitializer = lattice.create_reinitializer(CircuitCompiler("QISKIT", "QISKIT"))
    # Two occupied gridpoints as a counts dictionary: velocities first, then the grid.
    counts = {"01010": 5, "11101": 3}
    circuit = reinitializer.reinitialize(None, counts, backend=backend)

    assert "mcx" in circuit.count_ops()

    def statevector(qc):
        qc = qc.copy()
        qc.save_statevector(label="state")
        return np.asarray(backend.run(qc).result().data(0)["state"])

    np.testing.assert_allclose(
        statevector(circuit),
        statevector(transpile(circuit, backend=backend, optimization_level=0)),
        atol=1e-12,
    )


def small_ms_config(method="statevector", statevector_sampling=True, **backend_options):
    """A 4x4 obstacle-free MS configuration that uses one backend for everything."""
    lattice = MSLattice(
        {
            "lattice": {"dim": {"x": 4, "y": 4}, "velocities": {"x": 4, "y": 4}},
            "geometry": [],
        }
    )
    backend = AerSimulator(method=method, **backend_options)
    config = SimulationConfig(
        initial_conditions=MSInitialConditions(lattice),
        algorithm=MSQLBM(lattice),
        postprocessing=EmptyPrimitive(lattice),
        measurement=GridMeasurement(lattice),
        target_platform="QISKIT",
        compiler_platform="QISKIT",
        optimization_level=0,
        statevector_sampling=statevector_sampling,
        execution_backend=backend,
        sampling_backend=backend,
    )
    config.validate()
    config.prepare_for_simulation()
    return config, lattice


def spacetime_config(dim, velocities, particles, method, statevector_sampling):
    """An obstacle-free, one-step SpaceTime configuration."""
    lattice = SpaceTimeLattice(
        1, {"lattice": {"dim": dim, "velocities": velocities}, "geometry": []}
    )
    backend = AerSimulator(method=method)
    config = SimulationConfig(
        initial_conditions=PointWiseSpaceTimeInitialConditions(lattice, particles),
        algorithm=SpaceTimeQLBM(lattice),
        postprocessing=EmptyPrimitive(lattice),
        measurement=SpaceTimeGridVelocityMeasurement(lattice),
        target_platform="QISKIT",
        compiler_platform="QISKIT",
        optimization_level=0,
        statevector_sampling=statevector_sampling,
        execution_backend=backend,
        sampling_backend=backend,
    )
    config.validate()
    config.prepare_for_simulation()
    return config, lattice


# The Aer methods that cannot run ``mcx``, with and without statevector sampling.
NO_MCX_CASES = [
    ("matrix_product_state", True),
    ("matrix_product_state", False),
    ("density_matrix", False),
]


def d1q2_config(method, statevector_sampling):
    """A SpaceTime configuration with two occupied gridpoints."""
    return spacetime_config(
        {"x": 8},
        "D1Q2",
        [((3,), (True, False)), ((5,), (True, True))],
        method,
        statevector_sampling,
    )


@pytest.mark.parametrize("method,statevector_sampling", NO_MCX_CASES)
def test_spacetime_snapshots_run_without_native_mcx(method, statevector_sampling):
    """Reinitialization transpiles for the Aer methods that cannot run ``mcx``."""
    config, lattice = d1q2_config(method, statevector_sampling)
    QiskitRunner(config, lattice).run(
        2, 256, f"{OUTPUT_DIR}/spacetime-{method}", statevector_snapshots=True
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Follow-up: CircuitCompiler must transpile with qubits_initially_zero=False",
)
@pytest.mark.parametrize("method,statevector_sampling", NO_MCX_CASES)
def test_spacetime_counts_without_native_mcx_match_statevector(
    method, statevector_sampling, monkeypatch
):
    """Every Aer method finds the same occupied states as ``statevector``."""
    occupied = []

    def record_occupied(result, counts, step):
        # The first two bits of a D1Q2 key are the velocities.
        occupied.append({key for key in counts if "1" in key[:2]})

    monkeypatch.setattr(SpaceTimeResult, "save_timestep_counts", record_occupied)

    def run(run_method):
        occupied.clear()
        config, lattice = d1q2_config(run_method, statevector_sampling)
        QiskitRunner(config, lattice, seed=1).run(
            2,
            8000,
            f"{OUTPUT_DIR}/spacetime-counts-{run_method}",
            statevector_snapshots=True,
        )
        return list(occupied)

    assert run(method) == run("statevector")


@pytest.mark.parametrize("statevector_sampling", [True, False])
def test_recompile_each_step_runs_on_matrix_product_state(statevector_sampling):
    """Recompiling at every step works for a method that does not list ``set_statevector``."""
    config, lattice = small_ms_config("matrix_product_state", statevector_sampling)
    reference = reference_trajectory(config, NUM_STEPS)
    directory = f"{OUTPUT_DIR}/recompile-mps-{int(statevector_sampling)}"
    QiskitRunner(config, lattice, save_statevector_to_disk=True).run(
        NUM_STEPS, 256, directory, statevector_snapshots=True, recompile_each_step=True
    )
    for saved, expected in zip(
        saved_trajectory(directory, NUM_STEPS), reference, strict=True
    ):
        assert abs(np.vdot(expected, saved)) ** 2 == pytest.approx(1, abs=1e-6)


def test_recompile_each_step_keeps_populated_qubits_intact(monkeypatch):
    """The recompiled algorithm must not borrow qubits that hold data as clean ancillas."""
    # Two particles that collide at (1, 1) in the first step.
    config, lattice = spacetime_config(
        {"x": 4, "y": 4},
        "D2Q4",
        [((0, 1), (True, False, False, False)), ((2, 1), (False, False, True, False))],
        "statevector",
        True,
    )
    reference = QuantumCircuit(config.algorithm.num_qubits)
    reference.compose(config.initial_conditions, inplace=True)
    reference.compose(config.algorithm_copy, inplace=True)
    reference = transpile(
        reference,
        backend=config.execution_backend,
        optimization_level=0,
        qubits_initially_zero=False,
    )
    reference.save_statevector(label="state")
    expected = config.execution_backend.run(reference).result().data(0)["state"]

    runner = QiskitRunner(config, lattice, seed=1)
    states = []
    sample = runner._sample

    def recording_sample(statevector, num_shots):
        states.append(statevector)
        return sample(statevector, num_shots)

    monkeypatch.setattr(runner, "_sample", recording_sample)
    runner.run(
        1,
        4096,
        f"{OUTPUT_DIR}/recompile-d2q4",
        statevector_snapshots=True,
        recompile_each_step=True,
    )
    fidelity = abs(np.vdot(np.asarray(expected), np.asarray(states[1]))) ** 2
    assert fidelity == pytest.approx(1, abs=1e-6)


def test_time_loop_without_snapshots_supports_statevector_sampling(monkeypatch):
    """Re-simulating from the initial conditions samples the same states as the snapshot loop."""
    config, lattice = small_ms_config()
    reference = reference_trajectory(config, NUM_STEPS)
    runner = QiskitRunner(config, lattice, seed=1)
    states = []
    sample = runner._sample

    def recording_sample(statevector, num_shots):
        states.append(np.asarray(statevector))
        return sample(statevector, num_shots)

    monkeypatch.setattr(runner, "_sample", recording_sample)
    runner.run(NUM_STEPS, 256, f"{OUTPUT_DIR}/no-snapshots")
    np.testing.assert_allclose(states, reference, atol=1e-12)


def sampled_counts(runner, monkeypatch):
    """Run ``runner`` for two steps and return the counts it sampled at every step."""
    counts = []
    sample = type(runner)._sample

    def recording_sample(statevector, num_shots):
        counts.append(sample(runner, statevector, num_shots))
        return counts[-1]

    monkeypatch.setattr(runner, "_sample", recording_sample)
    runner.run(NUM_STEPS, 4096, f"{OUTPUT_DIR}/seeded", statevector_snapshots=True)
    return counts


@pytest.mark.parametrize("seed", [0, 42])
def test_backend_seed_makes_sampling_repeatable(seed, monkeypatch):
    """A seeded backend gives the same counts when a runner is reused and when it is rebuilt."""
    runner = QiskitRunner(*small_ms_config(seed_simulator=seed))
    first = sampled_counts(runner, monkeypatch)
    assert sampled_counts(runner, monkeypatch) == first
    rebuilt = QiskitRunner(*small_ms_config(seed_simulator=seed))
    assert sampled_counts(rebuilt, monkeypatch) == first


@pytest.mark.parametrize(
    "seed,sampling,execution,expected",
    [
        (0, 1, 2, 0),
        (None, 0, 2, 0),
        (None, None, 2, 2),
        # Aer accepts these seeds, NumPy does not.
        (None, -1, 2, 2**64 - 1),
        (None, 42.0, 2, 42),
    ],
)
def test_seed_precedence(seed, sampling, execution, expected):
    """The runner seed comes first, then the sampling and the execution backend."""
    config, lattice = small_ms_config(seed_simulator=execution)
    config.sampling_backend = AerSimulator(seed_simulator=sampling)
    runner = QiskitRunner(config, lattice, seed=seed)
    assert runner.rng.random() == np.random.default_rng(expected).random()


def readout_flip_model():
    """A noise model that flips every measured bit."""
    noise_model = NoiseModel()
    noise_model.add_all_qubit_readout_error(ReadoutError([[0, 1], [1, 0]]))
    return noise_model


@pytest.mark.parametrize(
    "sampling_backend,warns",
    [
        (AerSimulator(noise_model=readout_flip_model()), True),
        (AerSimulator(), False),
        (AerSimulator(noise_model=NoiseModel()), False),
        (StatevectorSimulator(), False),  # Has no ``noise_model`` option.
    ],
    ids=["noisy", "noiseless", "empty-noise-model", "no-noise-option"],
)
def test_ignored_sampling_noise_is_reported(sampling_backend, warns, caplog):
    """Statevector sampling warns when it ignores the noise of the sampling backend."""
    config, lattice = small_ms_config()
    config.sampling_backend = sampling_backend
    with caplog.at_level("WARNING", logger="qlbm"):
        QiskitRunner(config, lattice).run(0, 16, f"{OUTPUT_DIR}/noise")
    assert ("noise model" in caplog.text) == warns
