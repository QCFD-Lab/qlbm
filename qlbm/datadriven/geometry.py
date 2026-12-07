r"""Synthetic and data defined solid geometries, and datasets for learning them.

All geometries live on a periodic :math:`2^{n_x} \times 2^{n_y}` grid, which is
the grid encoded by the :class:`.ABLattice` grid registers. A geometry is a
boolean array ``mask`` indexed as ``mask[x, y]`` that is ``True`` inside the
solid domain :math:`\Omega`.

Besides generators for canonical and irregular shapes, this module provides the
*relevance* analysis used throughout :mod:`qlbm.datadriven`: for ZA bounce back 
and specular reflection on unit speed stencils, the oracle is only ever queried 
at fluid points and at solid points within Chebyshev distance one of the fluid. 
Deep interior solid points are *don't-cares* for the quantum algorithm, which 
learning and logic synthesis can exploit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

import numpy as np

from .dataset import GeometryDataset
from .dataset import grid_coords as grid_coords

ShapeFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""A function of normalized cell center coordinates in ``[0, 1]^2`` returning ``True`` inside the solid."""


@dataclass
class Geometry:
    """A rasterized solid geometry on a power of 2 periodic grid.

    Attributes
    ----------
    name : str
        Human readable identifier.
    mask : np.ndarray
        Boolean array of shape ``(2**nx, 2**ny)``; ``mask[x, y]`` is ``True`` inside the solid.
    shape_fn : ShapeFunction | None
        The continuous shape used to rasterize the mask, if any. Allows re-rasterization at other resolutions.
    meta : Dict
        Parameters of the generator.
    """

    name: str
    mask: np.ndarray
    shape_fn: ShapeFunction | None = None
    meta: Dict = field(default_factory=dict)

    @property
    def grid_bits(self) -> Tuple[int, int]:
        """Number of grid qubits per dimension."""
        return tuple(int(np.log2(s)) for s in self.mask.shape)  # type: ignore[return-value]

    @property
    def shape(self) -> Tuple[int, int]:
        """Number of grid points per dimension."""
        return self.mask.shape  # type: ignore[return-value]

    def at_resolution(self, nx: int, ny: int | None = None) -> "Geometry":
        """Re-rasterize the continuous shape on a ``2**nx x 2**ny`` grid.

        Parameters
        ----------
        nx : int
            Number of grid qubits in x.
        ny : int | None
            Number of grid qubits in y, defaults to ``nx``.

        Returns
        -------
        Geometry
            The geometry at the requested resolution.
        """
        if self.shape_fn is None:
            raise ValueError(f"Geometry {self.name} has no continuous definition.")
        ny = nx if ny is None else ny
        return Geometry(
            self.name, rasterize(self.shape_fn, nx, ny), self.shape_fn, dict(self.meta)
        )


# ──────────────────────────────────────────────────────────────────────────────
# Rasterization and continuous shape primitives
# ──────────────────────────────────────────────────────────────────────────────


def cell_centers(nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalized cell center coordinates of a ``2**nx x 2**ny`` grid, indexed ``[x, y]``."""
    xs = (np.arange(2**nx) + 0.5) / 2**nx
    ys = (np.arange(2**ny) + 0.5) / 2**ny
    return np.meshgrid(xs, ys, indexing="ij")


def rasterize(shape_fn: ShapeFunction, nx: int, ny: int) -> np.ndarray:
    """Evaluate a continuous shape at the cell centers of a ``2**nx x 2**ny`` grid."""
    u, v = cell_centers(nx, ny)
    return np.asarray(shape_fn(u, v), dtype=bool)


def rectangle_fn(x0: float, x1: float, y0: float, y1: float) -> ShapeFunction:
    """Axis aligned rectangle ``[x0, x1] x [y0, y1]`` in normalized coordinates."""
    return lambda u, v: (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)


def ellipse_fn(
    cx: float, cy: float, a: float, b: float, theta: float = 0.0
) -> ShapeFunction:
    """Rotated ellipse with semi axes ``a``, ``b`` and rotation ``theta`` (radians)."""
    c, s = np.cos(theta), np.sin(theta)

    def fn(u, v):
        du, dv = u - cx, v - cy
        p = c * du + s * dv
        q = -s * du + c * dv
        return (p / a) ** 2 + (q / b) ** 2 <= 1.0

    return fn


def circle_fn(cx: float, cy: float, r: float) -> ShapeFunction:
    """Disc of radius ``r`` centered at ``(cx, cy)``."""
    return ellipse_fn(cx, cy, r, r)


def naca_airfoil_fn(
    code: str = "2412",
    chord: float = 0.6,
    x_le: float = 0.2,
    y_c: float = 0.5,
    angle_deg: float = -8.0,
    thickness_scale: float = 1.0,
) -> ShapeFunction:
    """NACA 4-digit airfoil with angle of attack ``angle_deg`` (degrees).

    Parameters
    ----------
    code : str
        The 4-digit NACA code, e.g. ``"2412"``.
    chord : float
        Chord length in normalized units.
    x_le : float
        x position of the leading edge.
    y_c : float
        y position of the chord line at the leading edge.
    angle_deg : float
        Angle of attack in degrees (rotation about the leading edge).
    thickness_scale : float
        Multiplier for the thickness distribution (for coarse grids).
    """
    m = int(code[0]) / 100
    p = int(code[1]) / 10
    t = int(code[2:]) / 100 * thickness_scale
    alpha = np.deg2rad(angle_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)

    def fn(u, v):
        du, dv = u - x_le, v - y_c
        # Rotate points into the airfoil frame (inverse rotation).
        xs = (ca * du + sa * dv) / chord
        ys = (-sa * du + ca * dv) / chord
        inside_chord = (xs >= 0) & (xs <= 1)
        xc = np.clip(xs, 0, 1)
        yt = (
            5
            * t
            * (
                0.2969 * np.sqrt(xc)
                - 0.1260 * xc
                - 0.3516 * xc**2
                + 0.2843 * xc**3
                - 0.1036 * xc**4
            )
        )
        if m > 0 and p > 0:
            yc = np.where(
                xc < p,
                m / p**2 * (2 * p * xc - xc**2),
                m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc - xc**2),
            )
        else:
            yc = np.zeros_like(xc)
        return inside_chord & (np.abs(ys - yc) <= yt)

    return fn


def star_blob_fn(
    cx: float = 0.5,
    cy: float = 0.5,
    r0: float = 0.25,
    amplitudes: Tuple[float, ...] = (0.0, 0.0, 0.12, 0.08, 0.05),
    phases: Tuple[float, ...] | None = None,
) -> ShapeFunction:
    r"""Star-shaped blob :math:`r(\theta) = r_0 (1 + \sum_k a_k \cos(k\theta + \phi_k))`."""
    phases = phases if phases is not None else tuple(0.0 for _ in amplitudes)

    def fn(u, v):
        du, dv = u - cx, v - cy
        theta = np.arctan2(dv, du)
        radius = r0 * (
            1
            + sum(
                a * np.cos((k + 1) * theta + ph)
                for k, (a, ph) in enumerate(zip(amplitudes, phases))
            )
        )
        return np.hypot(du, dv) <= radius

    return fn


def random_blob_fn(
    seed: int = 0, r0: float = 0.22, roughness: float = 0.18
) -> ShapeFunction:
    """A random smooth star shaped obstacle, reproducible from ``seed``."""
    rng = np.random.default_rng(seed)
    amplitudes = tuple(
        float(roughness * rng.uniform(0.2, 1.0) / (k + 1) ** 0.5) for k in range(1, 6)
    )
    phases = tuple(float(p) for p in rng.uniform(0, 2 * np.pi, size=5))
    cx, cy = rng.uniform(0.42, 0.58, size=2)
    return star_blob_fn(float(cx), float(cy), r0, (0.0,) + amplitudes, (0.0,) + phases)


def union_fn(*fns: ShapeFunction) -> ShapeFunction:
    """Union of shapes."""

    def fn(u, v):
        out = np.zeros(np.shape(u), dtype=bool)
        for f in fns:
            out |= f(u, v)
        return out

    return fn


def porous_fn(
    num_discs: int = 6,
    r_min: float = 0.06,
    r_max: float = 0.11,
    seed: int = 0,
    margin: float = 0.08,
    gap: float = 0.08,
) -> ShapeFunction:
    """A porous medium made of non overlapping discs separated by at least ``gap``."""
    rng = np.random.default_rng(seed)
    discs: list[np.ndarray] = []
    attempts = 0
    while len(discs) < num_discs and attempts < 10_000:
        attempts += 1
        r = rng.uniform(r_min, r_max)
        c = rng.uniform(margin + r, 1 - margin - r, size=2)
        if all(np.hypot(*(c - d[:2])) > r + d[2] + gap for d in discs):
            discs.append(np.array([c[0], c[1], r]))
    return union_fn(*[circle_fn(float(d[0]), float(d[1]), float(d[2])) for d in discs])


def ymonomial_mask(nx: int, ny: int, comparator: str = "<") -> np.ndarray:
    r"""The qlbm :class:`.YMonomial` geometry :math:`\{(x, y) : y \;\text{op}\; x^2\}` on integer coordinates."""
    import operator

    op = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}[
        comparator
    ]
    x, y = np.meshgrid(np.arange(2**nx), np.arange(2**ny), indexing="ij")
    return op(y, x**2)


# ──────────────────────────────────────────────────────────────────────────────
# Geometry zoo
# ──────────────────────────────────────────────────────────────────────────────


def make_geometry(name: str, nx: int = 5, ny: int | None = None, **kwargs) -> Geometry:
    """Create one of the named benchmark geometries.

    Available names: ``rectangle``, ``circle``, ``ellipse``, ``airfoil``, ``star``,
    ``blob``, ``porous``, ``two_obstacles``, ``cylinder_pair``.

    Parameters
    ----------
    name : str
        Geometry identifier.
    nx : int
        Number of grid qubits in x.
    ny : int | None
        Number of grid qubits in y, defaults to ``nx``.
    **kwargs
        Forwarded to the corresponding shape function.

    Returns
    -------
    Geometry
        The rasterized geometry.
    """
    ny = nx if ny is None else ny
    factories: Dict[str, Callable[..., ShapeFunction]] = {
        "rectangle": lambda **kw: rectangle_fn(
            kw.get("x0", 0.3), kw.get("x1", 0.62), kw.get("y0", 0.34), kw.get("y1", 0.7)
        ),
        "circle": lambda **kw: circle_fn(
            kw.get("cx", 0.5), kw.get("cy", 0.5), kw.get("r", 0.26)
        ),
        "ellipse": lambda **kw: ellipse_fn(
            kw.get("cx", 0.5),
            kw.get("cy", 0.5),
            kw.get("a", 0.32),
            kw.get("b", 0.17),
            kw.get("theta", float(np.deg2rad(30.0))),
        ),
        "airfoil": lambda **kw: naca_airfoil_fn(
            kw.get("code", "2412"),
            kw.get("chord", 0.66),
            kw.get("x_le", 0.17),
            kw.get("y_c", 0.56),
            kw.get("angle_deg", -10.0),
            kw.get("thickness_scale", 1.6),
        ),
        "star": lambda **kw: star_blob_fn(
            kw.get("cx", 0.5),
            kw.get("cy", 0.5),
            kw.get("r0", 0.26),
            kw.get("amplitudes", (0.0, 0.0, 0.0, 0.0, 0.22)),
        ),
        "blob": lambda **kw: random_blob_fn(kw.get("seed", 3), kw.get("r0", 0.25)),
        "porous": lambda **kw: porous_fn(
            kw.get("num_discs", 5), seed=kw.get("seed", 1), gap=kw.get("gap", 0.1)
        ),
        "two_obstacles": lambda **kw: union_fn(
            rectangle_fn(0.14, 0.38, 0.2, 0.46), circle_fn(0.68, 0.64, 0.17)
        ),
        "cylinder_pair": lambda **kw: union_fn(
            circle_fn(0.3, 0.5, 0.15), circle_fn(0.72, 0.5, 0.15)
        ),
    }
    if name not in factories:
        raise ValueError(f"Unknown geometry {name}. Choose from {sorted(factories)}.")
    fn = factories[name](**kwargs)
    return Geometry(name, rasterize(fn, nx, ny), fn, dict(kwargs))


# ──────────────────────────────────────────────────────────────────────────────
# Relevance analysis for ZA boundary conditions
# ──────────────────────────────────────────────────────────────────────────────


def chebyshev_dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Periodic binary dilation of ``mask`` with a ``(2r+1) x (2r+1)`` square structuring element."""
    out = np.zeros_like(mask, dtype=bool)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            out |= np.roll(np.roll(mask, dx, axis=0), dy, axis=1)
    return out


def relevance_mask(solid: np.ndarray) -> np.ndarray:
    r"""Grid points at which a ZA oracle is ever queried on a unit speed stencil.

    These are all fluid points and all solid points within Chebyshev distance one of the fluid.
    The oracle value at the complement, i.e., deep solid interior, never influences
    ZA bounce back or ZA specular reflection, provided no population starts inside :math:`\Omega`.
    """
    return chebyshev_dilate(~solid, 1)


def solid_shell(solid: np.ndarray) -> np.ndarray:
    """Solid points adjacent (Chebyshev distance one) to the fluid."""
    return solid & chebyshev_dilate(~solid, 1)


def boundary_distance_weights(
    solid: np.ndarray, width: int = 2, boost: float = 4.0
) -> np.ndarray:
    """Per point weights emphasizing points within ``width`` cells of the fluid/solid interface."""
    if boost == 1.0:
        return np.ones(solid.shape, dtype=float)
    near = chebyshev_dilate(solid, width) & chebyshev_dilate(~solid, width)
    return np.where(near, boost, 1.0)


# ──────────────────────────────────────────────────────────────────────────────
# Datasets
# ──────────────────────────────────────────────────────────────────────────────


def make_dataset(
    geometry: Geometry,
    sampling: str = "full",
    fraction: float = 1.0,
    dont_care: bool = True,
    boundary_boost: float = 1.0,
    label_noise: float = 0.0,
    noise_width: int = 1,
    seed: int = 0,
) -> GeometryDataset:
    """Create a training dataset from a geometry, emulating simulated or measured data.

    Parameters
    ----------
    geometry : Geometry
        The ground truth geometry.
    sampling : str
        ``"full"`` uses every grid point, ``"random"`` samples uniformly without replacement,
        ``"boundary"`` samples with probability proportional to boundary proximity.
    fraction : float
        Fraction of grid points to sample for ``"random"`` and ``"boundary"``.
    dont_care : bool
        If ``True``, points irrelevant for ZA boundary conditions receive zero weight.
    boundary_boost : float
        Weight multiplier for points close to the interface.
    label_noise : float
        Probability of flipping labels of points within ``noise_width`` cells of the interface
        (models measurement error of the boundary location).
    noise_width : int
        Width of the noisy band.
    seed : int
        Random seed.

    Returns
    -------
    GeometryDataset
        The dataset.
    """
    if not 0 < fraction <= 1 or not 0 <= label_noise <= 1 or boundary_boost <= 0:
        raise ValueError("Invalid fraction, label noise or boundary weight.")
    rng = np.random.default_rng(seed)
    solid = geometry.mask
    nx, ny = geometry.grid_bits
    labels = solid.ravel()
    weights = boundary_distance_weights(solid, 2, boundary_boost).ravel()
    excluded = ~relevance_mask(solid) if dont_care else None
    if excluded is not None:
        weights[excluded.ravel()] = 0.0

    if label_noise > 0:
        band = (
            chebyshev_dilate(solid, noise_width) & chebyshev_dilate(~solid, noise_width)
        ).ravel()
        flips = band & (rng.random(labels.shape) < label_noise)
        labels = labels ^ flips

    if sampling == "full":
        idx = np.arange(len(labels))
    elif sampling == "random":
        idx = rng.choice(
            len(labels), size=max(1, int(fraction * len(labels))), replace=False
        )
    elif sampling == "boundary":
        p = boundary_distance_weights(solid, 2, 8.0).ravel()
        p = p / p.sum()
        idx = rng.choice(
            len(labels), size=max(1, int(fraction * len(labels))), replace=False, p=p
        )
    else:
        raise ValueError(f"Unknown sampling {sampling}")

    idx = idx[weights[idx] > 0] if dont_care else idx
    return GeometryDataset(
        (nx, ny),
        np.column_stack(np.unravel_index(idx, solid.shape)),
        labels[idx],
        weights[idx].astype(float),
        f"{geometry.name}: sampling={sampling}, fraction={fraction}, dont_care={dont_care}, noise={label_noise}",
        excluded,
    )


def signed_raster_distance(mask):
    """Privileged periodic raster surrogate, used only in the labelled distance group."""
    from scipy.ndimage import distance_transform_edt

    if not mask.any() or mask.all():
        raise ValueError("Signed distances require both phases.")
    n, m = mask.shape
    tile = np.tile(mask, (3, 3))
    signed = distance_transform_edt(tile) - distance_transform_edt(~tile)
    return signed[n : 2 * n, m : 2 * m]


GEOMETRIES = ("rectangle", "circle", "ymonomial")


def comparison_geometry(name: str, grid_bits: int = 3) -> tuple[np.ndarray, dict]:
    """Return a physical Boolean mask and the equivalent native shape dictionary.

    Bounds are inclusive integers. The circle uses Euclidean disk membership,
    and ymonomial means unscaled integer y < x**2, including periodic seams.
    """
    if not isinstance(grid_bits, int) or not 3 <= grid_bits <= 5:
        raise ValueError("This bounded comparison accepts grid_bits in [3, 5].")
    n = 2**grid_bits
    x, y = np.indices((n, n))
    shape: dict
    if name == "rectangle":
        bounds = ((n // 2 - 1, 3 * n // 4 - 1), (n // 4, 3 * n // 4 - 1))
        (xl, xh), (yl, yh) = bounds
        solid = (x >= xl) & (x <= xh) & (y >= yl) & (y <= yh)
        shape = dict(shape="cuboid", x=[xl, xh], y=[yl, yh])
    elif name == "circle":
        center, radius = n // 2, n // 4
        solid = (x - center) ** 2 + (y - center) ** 2 <= radius**2
        # qLBM's JSON name for a circle is sphere (in two dimensions).
        shape = dict(shape="sphere", center=[center, center], radius=radius)
    elif name == "ymonomial":
        solid = ymonomial_mask(grid_bits, grid_bits, "<")
        shape = dict(shape="ymonomial", exponent=2, comparator="<")
    else:
        raise ValueError(f"Choose one of {GEOMETRIES}.")
    return solid, shape
