"""Deterministic active acquisition of unlabeled boundary coordinates."""

import numpy as np

from ._validation import integer_option


def suggest_boundary_samples(
    model, candidates: np.ndarray, budget: int, *, observed: np.ndarray | None = None
) -> np.ndarray:
    """Rank unobserved candidates by periodic stencil disagreement and margin.

    If the model implements ``acquisition_scores(coords)``, its finite [0, 1]
    scores receive equal weight with 8 neighbor membership disagreement.
    Otherwise only disagreement is used. Duplicate candidates and previously
    observed coordinates are removed. ``observed`` overrides a model's recorded
    training coordinates. Ties preserve the first candidate order. This function
    proposes queries. The function does not obtain labels, retrain or touch 
    evaluation data. Scores express a heuristic acquisition preference.
    """
    budget = integer_option("budget", budget, 0, 2**31 - 1)
    oracle = model.compile()
    candidates = oracle.validate_coordinates(candidates)
    if len(oracle.grid_bits) != 2:
        raise ValueError("Boundary acquisition currently requires 2 dimensions.")
    if observed is None:
        observed = getattr(model, "training_coords_", np.empty((0, 2), dtype=np.int64))
    observed = oracle.validate_coordinates(observed)
    seen = {tuple(row) for row in observed}
    selected = []
    for row in candidates:
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            selected.append(row)
    coords = np.asarray(selected, dtype=np.int64).reshape(-1, 2)
    if not len(coords) or budget == 0:
        return coords[:0].copy()
    center = model.predict(coords)
    disagreement = np.zeros(len(coords), dtype=float)
    shape = np.array([2**n for n in oracle.grid_bits])
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                disagreement += model.predict((coords + (dx, dy)) % shape) != center
    score = disagreement / 8
    acquisition = getattr(model, "acquisition_scores", None)
    if callable(acquisition):
        uncertainty = np.asarray(acquisition(coords), dtype=float)
        if (
            uncertainty.shape != score.shape
            or not np.isfinite(uncertainty).all()
            or np.any((uncertainty < 0) | (uncertainty > 1))
        ):
            raise ValueError(
                "acquisition_scores must return finite [0, 1] values per candidate."
            )
        score = (score + uncertainty) / 2
    order = np.argsort(-score, kind="stable")
    return coords[order[:budget]].copy()
