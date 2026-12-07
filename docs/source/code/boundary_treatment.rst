Data-driven geometry boundaries
===============================

Fit a geometry model to solid/fluid labels, compile it into a reversible
geometry oracle, and use it with the existing ``ABQLBM`` boundary operator.
Training runs classically, the compiled oracle runs inside the quantum circuit.

Installation
------------

From a repository checkout containing the extension:

.. code-block:: bash

    python -m pip install -e ".[cpu,datadriven,stl]"


Quick start
-----------

Masks use ``mask[x, y]`` indexing: ``True`` means solid. Each grid dimension
must be a power of two.

.. code-block:: python

    import numpy as np

    from qlbm.datadriven.dataset import GeometryDataset
    from qlbm.datadriven.models import DecisionTreeModel
    from qlbm.lattice import ABLattice
    from qlbm.components.ab import ABQLBM

    solid = np.zeros((4, 8), dtype=bool)
    solid[2, 1:4] = True

    data = GeometryDataset.from_mask(solid)
    model = DecisionTreeModel(random_state=0).fit(data)

    lattice = ABLattice(
        {
            "lattice": {
                "dim": {"x": 4, "y": 8},
                "velocities": "d2q9",
            },
            "geometry": [],
        },
        boundary_oracles={"bounceback": model.compile()},
    )
    algorithm = ABQLBM(lattice, use_agnostic_bcs=True)

Replace ``"bounceback"`` with ``"specular"`` for specular reflection.
This example builds the circuit. For a complete simulation, see
``demos/simulation/ab_simulation_datadriven.py``.

User simulation notebook
------------------------

:download:`Boundary treatment comparison <../../../demos/simulation/ab_simulation_boundary_treatments.ipynb>`
compares analytical, ZA and learned geometry circuits for BB and SR.
It includes interior don't-care training, classical reference checks, timings
and plots. Set ``GEOMETRIES``, ``MODEL`` and ``MODEL_OPTIONS`` in its settings cell,
then run all cells. Both learned variants use the selected package model, fitted
once per geometry/variant and shared between BB and SR. For rectangle only, use
``GEOMETRIES = ("rectangle",)``. Incorrect required labels and verification budget
skips are reported explicitly. These cases are not simulated. Unsupported native
shape/method combinations remain visible.

* :download:`Compare learned geometry models <../../../demos/simulation/ab_simulation_datadriven_geometry_models.ipynb>`:
  choose ``MODELS`` and per model options. Compare identical observations across models.
* :download:`Geometry sampling density <../../../demos/simulation/ab_simulation_datadriven_sampling_density.ipynb>`:
  choose ``MODEL``, ``SAMPLE_FRACTIONS`` and ``DATA_SEEDS``. Compare nested datasets
  on a fixed lattice while holding the model seed constant.
Both report geometry error, BB/SR link diagnostics, training time and controlled
oracle cost/verification. Full grid reconstruction is distinct from unseen point
accuracy. Full data runs have no unseen point score. Sparse signed distance
models require extra supervision and are explicitly unsupported in these studies.

:download:`From an STL mesh to a collisionless QLBM simulation <../../../demos/simulation/ab_simulation_datadriven_stl_geometry.ipynb>`
uses ``STLGeometry`` to take a 2D cross section of a closed mesh.
Choose ``STL_FILE``, ``MODEL`` and ``SAMPLE_FRACTION`` in the settings cell.
The notebook fits the model to sampled solid/fluid labels, compiles its
geometry oracle and runs collisionless D2Q9 transport with bounce back
or specular reflection.
Compare the quantum trajectory with classical transport on the learned mask
to check the circuit. Compare it with transport on the original STL slice
to see how geometry reconstruction affects reflection.

Finding the right workflow
--------------------------

Import the workflow from ``qlbm.datadriven``. Use ``evaluate_geometry_model``
for one geometry fit, ``run_geometry_simulation`` for a single runner based
simulation, or ``prepare_boundary_comparison`` and ``run_boundary_comparison``
for validated BB/SR trajectories across several representations.

For contributors, ``studies`` evaluates fits across datasets, ``comparison``
orchestrates boundary experiments, ``simulation`` executes circuits, and
``benchmark`` supplies experiment records, cached fits and circuit baselines.
Geometry and label sampling live in ``geometry`` and ``dataset``, measurements
in ``metrics``, and figures in ``plotting``. The ``arithmetic``, ``oracles`` and
``synthesis`` modules preserve import paths for circuits in ``qlbm.components.common``.

Working with models
-------------------

Models share the same workflow:

* ``fit(data)`` trains the model and prepares its compiled oracle.
* ``predict(coords)`` returns the deployed predicate's labels.
* ``predict_mask()`` returns its complete grid mask.
* ``compile()`` returns the prepared oracle.

Use ``GeometryDataset.from_samples`` when only some coordinates are labelled.
Coordinates must be integers and labels Boolean. Optional weights must be
finite and nonnegative. An unobserved point is not automatically safe to ignore.

Model choices
-------------

Modules are under ``qlbm.datadriven.models``.

.. list-table::
   :header-rows: 1
   :widths: 32 20 48

   * - Model
     - Module
     - Approach
   * - ``DecisionTreeModel``
     - ``tree.py``
     - Axis-aligned decision tree.
   * - ``QuadtreeModel``
     - ``quadtree.py``
     - Grid-based partition and Boolean cover.
   * - ``SparsePolynomialModel``
     - ``sparse.py``
     - Low-degree polynomial with a limited number of terms.
   * - ``ObliqueTreeModel``
     - ``oblique.py``
     - Decision tree with linear splits.
   * - ``BinarizedNetworkModel``
     - ``binarized.py``
     - Network with binary weights and activations.
   * - ``SignedDistanceModel``
     - ``neural.py``
     - Neural field trained on signed distances.
   * - ``SirenGeometryModel``
     - ``neural.py``
     - Neural field with sinusoidal activations.
   * - ``HashGridGeometryModel``
     - ``neural.py``
     - Multiresolution hash features and a neural decoder.
   * - ``AdaptiveDepthGeometryModel``
     - ``neural.py``
     - SAND-inspired field with spatially varying evaluation depth.

The convenience functions in ``experimental.py`` return fitted models.

Neural models
-------------

Neural models are classical teachers. Their grid predictions are converted
into Boolean oracles. The quantum circuit does not execute the neural network.

* Exact distillation preserves the teacher's decisions on the finite grid.
  It does not correct geometry errors or guarantee a small circuit.
* ``teacher_predict`` and ``teacher_values`` inspect the teacher.
  ``fit_report_`` reports training and distillation statistics, not held-out
  accuracy.
* For sparse signed distance training, call
  ``model.fit(data, signed_distances=distances)``. Supply distances in grid cell
  units, positive inside the solid. Zero is classified as solid.
* Without supplied distances, distance mode requires a complete mask containing
  both fluid and solid. It derives a periodic raster distance approximation.
* Neural distillation enumerates the grid and defaults to a 65,536 point limit.

Validation and limits
---------------------

* Supported simulations use binary encoded, collisionless D2Q9 with periodic
  outer boundaries and one boundary type per lattice.
* Do not mix learned and analytic geometry in the same lattice. Construct a new
  lattice when changing its geometry.
* Initialise from the physical fluid region. Save the physical mask and model
  metadata separately from ``lattice.json``.
* Check geometry accuracy, oracle correctness and boundary trajectories
  separately. Use ``verify_oracle_basis`` for bounded exhaustive checks.
  ``verify_oracle_statevector`` provides a superposition regression check.
* If transpiling reusable components yourself, set
  ``qubits_initially_zero=False``. Populated inputs must not be treated as clean
  temporary qubits.
* ``QuadtreeModel(exact=True)`` enforces observed labels, not unseen truth.
  Its default penalised mode may trade label accuracy for circuit cost.
* Moving boundaries, collisions and mixed boundary interfaces are not supported.

Additional samples
------------------

``suggest_boundary_samples`` in ``models/active.py`` proposes coordinates
worth labelling. It does not obtain labels or retrain the model. Keep these
candidates separate from the held-out test set.

References
----------

* `SIREN <https://arxiv.org/abs/2006.09661>`_
* `Instant NGP <https://nvlabs.github.io/instant-ngp/>`_
* `SAND <https://arxiv.org/abs/2604.25936>`_