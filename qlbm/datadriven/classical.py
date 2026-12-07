r"""Classical references for validating data-driven ZA boundary conditions.

Two independent classical models are provided.

:class:`ZAEmulator`
    A bit exact emulation of the gate sequence of :class:`.DataDrivenZAReflectionOperator`
    on computational basis states, including the object and specular ancillas. Because the
    collisionless ABQLBM maps basis states to basis states, the emulator predicts the full
    quantum state, amplitudes and ancilla values, for any indicator function. The truth
    table of a learned oracle is an example. It is used to validate gate level circuits and 
    to detect violations of the ZA assumptions/dirty ancillas.

:class:`ClassicalLBM`
    A textbook link wise collisionless D2Q9 lattice Boltzmann update with *exact* halfway
    bounce back and staircase specular reflection on the true geometry. This is the
    ground truth against which learned boundaries are assessed.

Both operate on periodic ``2**nx x 2**ny`` grids and the D2Q9 velocity ordering of qlbm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

#: D2Q9 displacements in qlbm ordering.
D2Q9 = np.array(
    [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)],
    dtype=np.int64,
)
#: Bounce-back velocity map.
BB_MAP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
#: Specular reflection of the x component.
RX_MAP = np.array([0, 3, 2, 1, 4, 6, 5, 8, 7])
#: Specular reflection of the y component.
RY_MAP = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5])
DIAGONAL = np.array([False, False, False, False, False, True, True, True, True])

assert np.array_equal(D2Q9[BB_MAP], -D2Q9)
assert np.array_equal(D2Q9[RX_MAP], D2Q9 * [-1, 1])
assert np.array_equal(D2Q9[RY_MAP], D2Q9 * [1, -1])


@dataclass
class BasisStates:
    """A batch of computational basis states of the data-driven ABQLBM layout."""

    x: np.ndarray
    y: np.ndarray
    v: np.ndarray
    a_o: np.ndarray
    a_x: np.ndarray
    a_y: np.ndarray
    a_xy: np.ndarray

    @classmethod
    def clean(cls, x, y, v) -> "BasisStates":
        """States with all ancillas in ``|0>``."""
        z = np.zeros(len(x), dtype=bool)
        return cls(
            np.asarray(x, np.int64),
            np.asarray(y, np.int64),
            np.asarray(v, np.int64),
            z.copy(),
            z.copy(),
            z.copy(),
            z.copy(),
        )

    def copy(self) -> "BasisStates":
        """Deep copy."""
        return BasisStates(
            *(
                np.array(a)
                for a in (
                    self.x,
                    self.y,
                    self.v,
                    self.a_o,
                    self.a_x,
                    self.a_y,
                    self.a_xy,
                )
            )
        )

    @property
    def ancilla_clean(self) -> np.ndarray:
        """Whether all ancillas are ``|0>``."""
        return ~(self.a_o | self.a_x | self.a_y | self.a_xy)


class ZAEmulator:
    """Bit exact classical emulation of :class:`.DataDrivenABQLBM` on basis states.

    Parameters
    ----------
    indicators : Dict[str, np.ndarray]
        Solid indicator masks ``mask[x, y]`` per boundary condition (``"bounceback"``, ``"specular"``),
        typically the truth tables of the learned oracles.
    """

    def __init__(self, indicators: Dict[str, np.ndarray]):
        self.indicators = {k: np.asarray(v, dtype=bool) for k, v in indicators.items()}
        shapes = {m.shape for m in self.indicators.values()}
        if len(shapes) != 1:
            raise ValueError("All indicators must share the grid shape.")
        self.shape = shapes.pop()

    # ── primitives ────────────────────────────────────────────────────────────
    def _shift(self, s: BasisStates, dx, dy) -> None:
        s.x = (s.x + dx) % self.shape[0]
        s.y = (s.y + dy) % self.shape[1]

    def stream(
        self, s: BasisStates, sign: int = 1, mask: np.ndarray | None = None
    ) -> None:
        """(Controlled) streaming by ``sign * Delta(v)``."""
        d = D2Q9[s.v] * sign
        if mask is not None:
            d = d * mask[:, None]
        self._shift(s, d[:, 0], d[:, 1])

    # ── bounce-back ───────────────────────────────────────────────────────────
    def bounceback(self, s: BasisStates) -> None:
        """Steps 2-7 of ZA bounce-back."""
        ind = self.indicators["bounceback"]
        s.a_o ^= ind[s.x, s.y]
        s.v = np.where(s.a_o, BB_MAP[s.v], s.v)
        self.stream(s, 1, s.a_o)
        self.stream(s, -1)
        s.a_o ^= ind[s.x, s.y]
        self.stream(s, 1)

    # ── specular reflection ───────────────────────────────────────────────────
    def _sr_check(self, s: BasisStates, negative: bool) -> None:
        ind = self.indicators["specular"]
        if not negative:
            s.a_xy ^= s.a_o & ~s.a_x & ~s.a_y
        for dim, flag in ((0, "a_x"), (1, "a_y")):
            step = D2Q9[s.v, dim] * (-1 if negative else 1)
            if dim == 0:
                self._shift(s, step, 0)
            else:
                self._shift(s, 0, step)
            setattr(s, flag, getattr(s, flag) ^ (s.a_o & ind[s.x, s.y]))
            setattr(s, flag, ~getattr(s, flag))
            if dim == 0:
                self._shift(s, -step, 0)
            else:
                self._shift(s, 0, -step)
        if negative:
            s.a_xy ^= s.a_o & ~s.a_x & ~s.a_y

    def _sr_permute(self, s: BasisStates) -> None:
        rx = s.a_o & s.a_x & ~s.a_y & ~s.a_xy
        ry = s.a_o & ~s.a_x & s.a_y & ~s.a_xy
        rxy = s.a_o & s.a_x & s.a_y & ~s.a_xy
        bb = s.a_o & ~s.a_x & ~s.a_y & s.a_xy
        v = s.v.copy()
        v = np.where(rx, RX_MAP[s.v], v)
        v = np.where(ry, RY_MAP[s.v], v)
        v = np.where(rxy, RY_MAP[RX_MAP[s.v]], v)
        v = np.where(bb, BB_MAP[s.v], v)
        s.v = v

    def _sr_dim_selective(self, s: BasisStates) -> None:
        d = D2Q9[s.v]
        cx = s.a_o & s.a_x & ~s.a_xy
        cy = s.a_o & s.a_y & ~s.a_xy
        corner = s.a_o & ~s.a_x & ~s.a_y & s.a_xy & DIAGONAL[s.v]
        self._shift(s, d[:, 0] * (cx | corner), d[:, 1] * (cy | corner))

    def specular(self, s: BasisStates) -> None:
        """Steps 2-9 of ZA specular reflection."""
        ind = self.indicators["specular"]
        s.a_o ^= ind[s.x, s.y]
        self._sr_check(s, negative=True)
        self._sr_permute(s)
        self._sr_dim_selective(s)
        self.stream(s, -1)
        self._sr_check(s, negative=False)
        s.a_o ^= ind[s.x, s.y]
        self.stream(s, 1)

    def step(self, s: BasisStates) -> BasisStates:
        """One full time step (streaming, bounce-back, specular)."""
        out = s.copy()
        self.stream(out, 1)
        if "bounceback" in self.indicators:
            self.bounceback(out)
        if "specular" in self.indicators:
            self.specular(out)
        return out


class ClassicalLBM:
    """Collisionless D2Q9 LBM with exact link wise boundary conditions on the true geometry.

    Parameters
    ----------
    solids : Dict[str, np.ndarray]
        True solid masks per boundary condition (``"bounceback"``, ``"specular"``). Regions must be disjoint.
    """

    def __init__(self, solids: Dict[str, np.ndarray]):
        self.solids = {k: np.asarray(v, dtype=bool) for k, v in solids.items()}
        self.shape = next(iter(self.solids.values())).shape
        self.solid = np.zeros(self.shape, dtype=bool)
        for m in self.solids.values():
            self.solid |= m

    def link_map(
        self, x0: np.ndarray, y0: np.ndarray, v: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Destination ``(x, y, v)`` of every fluid link and whether the rule is admissible."""
        nx, ny = self.shape
        d = D2Q9[v]
        x1, y1 = (x0 + d[:, 0]) % nx, (y0 + d[:, 1]) % ny
        xo, yo, vo = x1.copy(), y1.copy(), v.copy()
        if "bounceback" in self.solids:
            hit = self.solids["bounceback"][x1, y1]
            xo, yo, vo = (
                np.where(hit, x0, xo),
                np.where(hit, y0, yo),
                np.where(hit, BB_MAP[v], vo),
            )
        if "specular" in self.solids:
            sr = self.solids["specular"]
            hit = sr[x1, y1]
            fx = (d[:, 0] != 0) & ~sr[(x1 - d[:, 0]) % nx, y1]
            fy = (d[:, 1] != 0) & ~sr[x1, (y1 - d[:, 1]) % ny]
            only_x = hit & fx & ~fy
            only_y = hit & fy & ~fx
            both = hit & ~only_x & ~only_y
            xo = np.where(
                only_x,
                (x1 - d[:, 0]) % nx,
                np.where(only_y, x1, np.where(both, x0, xo)),
            )
            yo = np.where(
                only_x,
                y1,
                np.where(only_y, (y1 - d[:, 1]) % ny, np.where(both, y0, yo)),
            )
            vo = np.where(
                only_x,
                RX_MAP[v],
                np.where(only_y, RY_MAP[v], np.where(both, BB_MAP[v], vo)),
            )
        admissible = ~self.solid[xo, yo]
        return xo, yo, vo, admissible

    def fluid_links(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All ``(x, y, v)`` with ``(x, y)`` in the fluid."""
        fx, fy = np.nonzero(~self.solid)
        x = np.repeat(fx, 9)
        y = np.repeat(fy, 9)
        v = np.tile(np.arange(9), len(fx))
        return x, y, v

    def step(self, f: np.ndarray) -> np.ndarray:
        """Advance populations ``f[x, y, v]`` by one time step, works for amplitudes and probabilities."""
        x, y, v = self.fluid_links()
        xo, yo, vo, _ = self.link_map(x, y, v)
        out = np.zeros_like(f)
        np.add.at(out, (xo, yo, vo), f[x, y, v])
        return out

    def run(self, f0: np.ndarray, num_steps: int) -> np.ndarray:
        """Trajectory of shape ``(num_steps + 1, nx, ny, 9)``."""
        traj = [f0]
        for _ in range(num_steps):
            traj.append(self.step(traj[-1]))
        return np.stack(traj)


def emulate_trajectory(
    emulator: ZAEmulator, psi0: np.ndarray, num_steps: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Evolve amplitudes ``psi0[x, y, v]`` with the emulator.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Physical amplitudes on the clean ancilla subspace ``(T+1, nx, ny, 9)`` and the
        probability of dirty ancillas per step ``(T+1,)``.
    """
    nx, ny, q = psi0.shape
    x, y, v = np.nonzero(np.abs(psi0) > 0)
    amp = psi0[x, y, v]
    states = BasisStates.clean(x, y, v)
    traj = [psi0.copy()]
    leak = [0.0]
    for _ in range(num_steps):
        states = emulator.step(states)
        clean = states.ancilla_clean
        frame = np.zeros_like(psi0)
        np.add.at(
            frame, (states.x[clean], states.y[clean], states.v[clean]), amp[clean]
        )
        traj.append(frame)
        leak.append(float(np.sum(np.abs(amp[~clean]) ** 2)))
    return np.stack(traj), np.array(leak)


def uniform_initial_state(
    fluid: np.ndarray,
    region: np.ndarray | None = None,
    velocities=(1, 2, 3, 4, 5, 6, 7, 8),
    random_phase: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Normalized amplitudes ``psi[x, y, v]`` uniform over ``region & fluid`` and the given velocities."""
    nx, ny = fluid.shape
    support = fluid if region is None else (fluid & region)
    psi = np.zeros((nx, ny, 9), dtype=complex)
    for vel in velocities:
        psi[:, :, vel] = support
    if random_phase:
        rng = np.random.default_rng(seed)
        psi = psi * np.exp(2j * np.pi * rng.random(psi.shape))
    norm = np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi / norm
