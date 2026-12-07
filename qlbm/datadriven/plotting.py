"""Matplotlib figures for data-driven boundary conditions.

Colors follow a fixed, colorblind validated categorical order assigned to model families
(never cycled), markers provide a secondary encoding on scatter plots.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .geometry import relevance_mask

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

FAMILY_COLORS: Dict[str, str] = {
    "Decision tree": "#2a78d6",
    "Random forest": "#eb6834",
    "Quadtree (MCQ)": "#1baf7a",
    "Polynomial threshold (LR)": "#eda100",
    "Threshold neural network": "#e87ba4",
    "Kernel SVM (distilled)": "#008300",
    "Look-up table": "#4a3aa7",
    "Analytic (qlbm)": INK_2,
    "Exact classical": INK,
}
FAMILY_MARKERS: Dict[str, str] = {
    "Decision tree": "s",
    "Random forest": "D",
    "Quadtree (MCQ)": "o",
    "Polynomial threshold (LR)": "^",
    "Threshold neural network": "v",
    "Kernel SVM (distilled)": "P",
    "Look-up table": "X",
    "Analytic (qlbm)": "*",
    "Exact classical": "h",
}
SHORT_NAMES: Dict[str, str] = {
    "Decision tree": "DT",
    "Random forest": "RF",
    "Quadtree (MCQ)": "MCQ",
    "Polynomial threshold (LR)": "PTF",
    "Threshold neural network": "TNN",
    "Kernel SVM (distilled)": "SVM→MCQ",
    "Look-up table": "LUT",
    "Analytic (qlbm)": "Analytic",
    "Exact classical": "Exact",
}


def apply_style() -> None:
    """Recessive chrome: hairline solid grid, muted axes, system sans."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 7,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def geometry_error_image(
    true: np.ndarray, pred: np.ndarray | None = None
) -> np.ndarray:
    """RGB image: solid (dark), fluid (surface), don't-care interior (light gray), false solid (orange), false fluid (blue)."""
    rgb = np.zeros(true.shape + (3,))

    def hex2rgb(h):
        return np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])

    rel = relevance_mask(true)
    rgb[:] = hex2rgb(SURFACE)
    rgb[true & rel] = hex2rgb("#52514e")
    rgb[true & ~rel] = hex2rgb("#c3c2b7")
    if pred is not None:
        rgb[pred & ~true] = hex2rgb("#eb6834")
        rgb[~pred & true & rel] = hex2rgb("#2a78d6")
        rgb[~pred & true & ~rel] = hex2rgb("#e1e0d9")
    return rgb.transpose(1, 0, 2)


def plot_geometry(
    ax,
    true: np.ndarray,
    pred: np.ndarray | None = None,
    title: str = "",
    show_grid: bool = True,
) -> None:
    """Show a geometry (x right, y up) with classification errors highlighted."""
    ax.imshow(geometry_error_image(true, pred), origin="lower", interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if show_grid and true.shape[0] <= 64:
        n = true.shape[0]
        for k in range(n + 1):
            ax.axhline(k - 0.5, color=GRID, lw=0.3)
            ax.axvline(k - 0.5, color=GRID, lw=0.3)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(AXIS)


def geometry_legend_handles():
    """Legend handles for :func:`plot_geometry`."""
    from matplotlib.patches import Patch

    return [
        Patch(color="#52514e", label="solid (queried)"),
        Patch(color="#c3c2b7", label="solid interior (don't-care)"),
        Patch(color="#eb6834", label="false solid"),
        Patch(color="#2a78d6", label="false fluid (queried)"),
    ]


def draw_pipeline(ax) -> None:
    """Schematic of the data-driven ZA boundary-condition workflow."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    ax.set_xlim(0, 100)
    ax.set_ylim(1, 35)
    ax.axis("off")
    boxes = [
        (1, 20, "Geometry data\n(simulation / measurement)\nlabels on grid points"),
        (
            21,
            20,
            "Relevance analysis\nfluid + solid shell queried,\ninterior = don't-care",
        ),
        (41, 20, "Supervised model\nDT · RF · MCQ · PTF\nTNN · SVM→MCQ"),
        (
            61,
            20,
            "Reversible synthesis\nESOP · rectangles ·\nFourier threshold arithmetic",
        ),
        (
            81,
            20,
            "Oracle $U_{\\hat\\Omega}$\n$|x\\rangle|b\\rangle\\to|x\\rangle|b\\oplus f(x)\\rangle$\nclean work qubits",
        ),
        (41, 2, "ZA bounce-back / specular\n(qlbm streaming, permutations)"),
        (61, 2, "Validation\nemulator · statevector ·\nclassical LBM (exact BCs)"),
        (81, 2, "Cost\ndepth · CX · CZ\n(Aer / Heron)"),
    ]
    for x, y, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                17.5,
                12,
                boxstyle="round,pad=0.4,rounding_size=1.5",
                fc="#f0efec",
                ec=AXIS,
                lw=0.8,
            )
        )
        ax.text(
            x + 8.75, y + 6, text, ha="center", va="center", fontsize=8.2, color=INK
        )
    arrows = [
        ((18.9, 26), (20.6, 26)),
        ((38.9, 26), (40.6, 26)),
        ((58.9, 26), (60.6, 26)),
        ((78.9, 26), (80.6, 26)),
        ((89.75, 19.6), (52, 14.6)),
        ((58.9, 8), (60.6, 8)),
        ((78.9, 8), (80.6, 8)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=10, color=INK_2, lw=1.0
            )
        )


def plot_pareto(
    ax,
    df,
    x: str = "cx_count",
    y: str = "link_error_rate",
    family_col: str = "family",
    label_col: str | None = None,
    logx: bool = True,
) -> None:
    """Scatter of accuracy vs cost per model family with the Pareto front of all models."""
    for fam, sub in df.groupby(family_col):
        ax.scatter(
            sub[x],
            sub[y],
            s=42,
            color=FAMILY_COLORS.get(fam, MUTED),
            marker=FAMILY_MARKERS.get(fam, "o"),
            edgecolor=SURFACE,
            linewidth=1.2,
            label=SHORT_NAMES.get(fam, fam),
            zorder=3,
        )
    pts = df[[x, y]].to_numpy()
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    front, best = [], np.inf
    for i in order:
        if pts[i, 1] < best - 1e-15:
            front.append(pts[i])
            best = pts[i, 1]
    if front:
        f = np.array(front)
        ax.step(f[:, 0], f[:, 1], where="post", color=MUTED, lw=1.0, zorder=2)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(y.replace("_", " "))


def plot_density(
    ax, rho: np.ndarray, solid: np.ndarray, vmax: float | None = None, title: str = ""
) -> None:
    """Density field with the solid overlaid."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    )
    img = np.ma.masked_where(solid.T, rho.T)
    cmap.set_bad("#52514e")
    ax.imshow(
        img, origin="lower", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=9)


def family_legend(ax, families: Sequence[str], **kwargs) -> None:
    """Legend with family colors and markers."""
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=FAMILY_COLORS.get(f, MUTED),
            marker=FAMILY_MARKERS.get(f, "o"),
            lw=0,
            markersize=7,
            label=SHORT_NAMES.get(f, f),
        )
        for f in families
    ]
    ax.legend(handles=handles, **kwargs)


def plot_benchmark_comparison(
    run, frame, name, x="model", y="test_balanced_error", group="geometry"
):
    """Plot grouped benchmark measurements with mean and standard deviation."""
    import matplotlib.pyplot as plt

    resolutions = sorted(frame.bits.unique()) if "bits" in frame else [None]
    fig, axes = plt.subplots(
        1, len(resolutions), figsize=(7 * len(resolutions), 4), squeeze=False
    )
    for ax, bits in zip(axes.flat, resolutions):
        subset = frame if bits is None else frame[frame.bits == bits]
        for key, sub in subset.dropna(subset=[y]).groupby(group, sort=False):
            stat = sub.groupby(x, sort=False)[y].agg(["mean", "std"])
            ax.errorbar(
                stat.index.astype(str),
                stat["mean"],
                yerr=stat["std"].fillna(0),
                marker="o",
                ms=4,
                capsize=2,
                label=key,
            )
        ax.set(
            ylabel=y.replace("_", " "),
            xlabel=x.replace("_", " "),
            title="Mean ± seed SD"
            if bits is None
            else f"{2**bits} × {2**bits}: mean ± seed SD",
        )
        ax.tick_params(axis="x", labelrotation=55)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(run.path / "figures" / f"{name}.{ext}", dpi=170)
    return fig


def plot_boundary_encoding(oracle, boundary="bounceback"):
    """Register/block schematic accompanying the executable native circuit.

    Wires are register groups, not individual gates. The boundary container
    includes repeated oracle calls and cleanup, it is not a new BC input register.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    from .simulation import make_learned_lattice

    lattice = make_learned_lattice(oracle, boundary)
    position = len(lattice.grid_index(0)) + len(lattice.grid_index(1))
    velocity = len(lattice.velocity_index())
    flags = len(lattice.ancillae_obstacle_index())
    workspace = len(lattice.ancillae_oracle_index())
    fig, ax = plt.subplots(figsize=(12, 5))
    ys = [3.2, 2.35, 1.5, 0.65]
    labels = [
        f"Position |x,y⟩  ({position} qubits)",
        f"Velocity |v⟩  ({velocity} qubits)",
        f"Boundary flags |0…0⟩  ({flags} qubits)",
        f"Oracle workspace |0…0⟩  ({workspace} qubits)",
    ]
    for y, label in zip(ys, labels):
        ax.plot([0, 10], [y, y], color="#9A9A9A", lw=1, zorder=0)
        ax.text(-0.15, y, label, ha="right", va="center", fontsize=10)

    def box(x, y, w, h, label, color):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.035,rounding_size=0.07",
            facecolor=color,
            edgecolor="#465366",
            linewidth=1,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10)

    box(0.2, 2.03, 1.65, 1.49, "Initial state\nposition + velocity", "#EAF1F8")
    box(2.25, 2.03, 1.1, 1.49, "Streaming\nS", "#E8F1E9")
    # A container, not a claim of a single membership query per boundary step.
    box(3.8, 0.3, 5.35, 3.32, "", "#F9F6EF")
    box(
        4.05,
        0.5,
        1.5,
        2.9,
        "Geometry\noracle U_f\n\nquery position;\ntoggle a flag",
        "#E0EAF5",
    )
    body = (
        "BB reflection\nreverse velocity\n\nconditional shifts + cleanup"
        if boundary == "bounceback"
        else "SR reflection\ndirectional geometry queries\nselect reflected components\n\nconditional shifts + cleanup"
    )
    ax.text(7.2, 2.05, body, ha="center", va="center", fontsize=10)
    ax.text(
        6.48,
        3.76,
        "Bounce-back boundary operator"
        if boundary == "bounceback"
        else "Specular boundary operator",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )
    ax.text(10, 3.2, "  |x′,y′⟩", va="center", fontsize=10)
    ax.text(10, 2.35, "  |v′⟩", va="center", fontsize=10)
    ax.text(10, 1.5, "  clean*", va="center", fontsize=10)
    ax.text(10, 0.65, "  clean", va="center", fontsize=10)
    caption = (
        "BB/SR is selected when building the circuit, it is not another encoded quantum input.\n"
        "*Boundary flags return clean on valid physical inputs for a faithful predicate. "
        "An approximate geometry can violate this.\n"
        "The oracle also uses clean workspace, extra layout ancillas, if present, are omitted "
        "from this schematic."
    )
    ax.text(-3.2, -0.25, caption, fontsize=9, va="top", linespacing=1.5)
    ax.set(xlim=(-3.4, 11.3), ylim=(-1.15, 4.35))
    ax.set_title(
        "Geometry-to-circuit encoding: " + ("BB" if boundary == "bounceback" else "SR"),
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


def _draw_raster_boundary(ax, solid, color="white"):
    """Draw exact cell edges, without contour interpolation at raster corners."""
    from matplotlib.collections import LineCollection

    nx, ny = solid.shape
    edges = []
    for x, y in zip(*np.nonzero(solid)):
        if not solid[(x - 1) % nx, y]:
            edges.append([(x - 0.5, y - 0.5), (x - 0.5, y + 0.5)])
        if not solid[(x + 1) % nx, y]:
            edges.append([(x + 0.5, y - 0.5), (x + 0.5, y + 0.5)])
        if not solid[x, (y - 1) % ny]:
            edges.append([(x - 0.5, y - 0.5), (x + 0.5, y - 0.5)])
        if not solid[x, (y + 1) % ny]:
            edges.append([(x - 0.5, y + 0.5), (x + 0.5, y + 0.5)])
    ax.add_collection(LineCollection(edges, colors=color, linewidths=0.9))


def plot_boundary_training(cases):
    """Compare physical solids, required labels and both learned predicates."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    geometries = list(dict.fromkeys(c.geometry for c in cases))
    fig, axes = plt.subplots(
        len(geometries),
        4,
        figsize=(12, 2.7 * len(geometries) + 0.5),
        layout="constrained",
        squeeze=False,
    )
    cmap = ListedColormap(["#ffffff", "#334155", "#d6a44c"])
    titles = [
        "Physical solid",
        "Training: interior excluded",
        "Learned: full grid",
        "Learned: don't-care",
    ]
    for row, geometry in enumerate(geometries):
        selected = {
            c.method: c
            for c in cases
            if c.geometry == geometry and c.boundary == "bounceback"
        }
        full, dc = selected["learned"], selected["learned_dc"]
        labels = full.solid.astype(int)
        labels[~full.relevant] = 2
        images = [
            full.solid,
            labels,
            full.model.predict_mask() if full.model is not None else None,
            dc.model.predict_mask() if dc.model is not None else None,
        ]
        for col, data in enumerate(images):
            ax = axes[row, col]
            if data is None:
                ax.text(
                    0.5,
                    0.5,
                    "No fitted prediction",
                    ha="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(titles[col], fontsize=10)
                continue
            ax.imshow(
                data.T,
                origin="lower",
                cmap=cmap,
                vmin=0,
                vmax=2,
                interpolation="nearest",
            )
            _draw_raster_boundary(ax, full.solid, color="#d14a30")
            ax.set(xlabel="x", ylabel=f"{geometry}\ny" if col == 0 else "y")
            ax.grid(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
            if col >= 2:
                record = (full if col == 2 else dc).record
                ax.set_xlabel(
                    f"x — {record['model_name']}; {record['status']}", fontsize=8
                )
    fig.legend(
        handles=[
            Patch(color="#334155", label="Solid label"),
            Patch(facecolor="white", edgecolor="gray", label="Fluid label"),
            Patch(color="#d6a44c", label="No training constraint"),
            Patch(
                facecolor="none",
                edgecolor="#d14a30",
                label="Physical interface (unchanged)",
            ),
        ],
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    return fig


def plot_boundary_results(cases, geometry):
    """Show final position probabilities for BB/SR with a shared scale per geometry."""
    import matplotlib.pyplot as plt

    from .comparison import BOUNDARIES, METHOD_LABELS, METHODS

    selected = {(c.boundary, c.method): c for c in cases if c.geometry == geometry}
    available = [c for c in selected.values() if c.probability is not None]
    if not available:
        raise ValueError("Run at least one case before plotting.")
    vmax = max(max(c.probability[-1].max(), c.reference[-1].max()) for c in available)
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.5), layout="constrained")
    image = None
    for row, bc in enumerate(BOUNDARIES):
        ref_case = next((c for c in available if c.boundary == bc), None)
        for col, method in enumerate(("reference", *METHODS)):
            ax = axes[row, col]
            case = ref_case if method == "reference" else selected[(bc, method)]
            data = (
                None
                if case is None
                else case.reference
                if method == "reference"
                else case.probability
            )
            title = (
                "Classical reference"
                if method == "reference"
                else METHOD_LABELS[method]
            )
            if data is None:
                status = (
                    "not run"
                    if case is None
                    else case.record["status"].replace("_", " ")
                )
                ax.text(
                    0.5,
                    0.5,
                    status,
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#666666",
                )
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                # Do not mask solids: leaked probability must remain visible.
                image = ax.imshow(
                    data[-1].T,
                    origin="lower",
                    cmap="viridis",
                    vmin=0,
                    vmax=vmax,
                    interpolation="nearest",
                )
                _draw_raster_boundary(ax, case.solid)
                if method != "reference" and case.record["status"] != "passed":
                    ax.text(
                        0.5,
                        1.02,
                        "VALIDATION FAILED",
                        ha="center",
                        transform=ax.transAxes,
                        color="#b42318",
                        fontsize=8,
                        weight="bold",
                    )
            ax.grid(False)
            ax.set_xlabel("x")
            ax.set_ylabel(
                ("BB" if bc == "bounceback" else "SR") + "\ny" if col == 0 else "y"
            )
            if row == 0:
                ax.set_title(title, fontsize=10, pad=22)
    fig.colorbar(
        image, ax=axes.ravel().tolist(), label="Position probability", shrink=0.85
    )
    fig.suptitle(
        f"{geometry}: final state (white line = physical interface)", fontsize=13
    )
    return fig


def plot_boundary_evolution(cases, geometry="rectangle", method="learned_dc"):
    """Show a validated method at four times for the two boundary laws."""
    import matplotlib.pyplot as plt

    from .comparison import BOUNDARIES, METHOD_LABELS

    selected = [
        next(
            c
            for c in cases
            if c.geometry == geometry and c.method == method and c.boundary == bc
        )
        for bc in BOUNDARIES
    ]
    if any(c.record["status"] != "passed" for c in selected):
        raise ValueError("Evolution display requires validated BB and SR cases.")
    times = np.unique(np.linspace(0, len(selected[0].probability) - 1, 4, dtype=int))
    vmax = max(c.probability.max() for c in selected)
    fig, axes = plt.subplots(
        2, len(times), figsize=(11, 5.5), squeeze=False, layout="constrained"
    )
    for row, case in enumerate(selected):
        for col, t in enumerate(times):
            ax = axes[row, col]
            image = ax.imshow(
                case.probability[t].T, origin="lower", cmap="viridis", vmin=0, vmax=vmax
            )
            _draw_raster_boundary(ax, case.solid)
            ax.set(
                title=f"t = {t}",
                xlabel="x",
                ylabel=("BB" if row == 0 else "SR") + "\ny" if col == 0 else "y",
            )
            ax.grid(False)
    fig.colorbar(
        image, ax=axes.ravel().tolist(), label="Position probability", shrink=0.85
    )
    fig.suptitle(f"{geometry} — {METHOD_LABELS[method]}")
    return fig


def plot_boundary_costs(frame):
    """Whole-step CX counts and simulator time; failed baselines are hatched."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from .comparison import BOUNDARIES, METHOD_LABELS, METHODS

    geometries = list(frame.geometry.unique())

    colors = ["#64748b", "#3572b0", "#12816a", "#d59630"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, bc in enumerate(BOUNDARIES):
        for col, (metric, label) in enumerate(
            (
                ("cx", "CX gates per complete step"),
                ("simulation_seconds", "Execution + snapshots (s)"),
            )
        ):
            ax = axes[row, col]
            for j, method in enumerate(METHODS):
                for i, geometry in enumerate(geometries):
                    record = frame[
                        (frame.geometry == geometry)
                        & (frame.boundary == bc)
                        & (frame.method == method)
                    ].iloc[0]
                    value = record[metric]
                    if np.isfinite(value):
                        ax.bar(
                            i + (j - 1.5) * 0.19,
                            value,
                            width=0.18,
                            color=colors[j],
                            hatch="///" if record.status != "passed" else None,
                            edgecolor="#333333",
                            linewidth=0.3,
                        )
                    if (
                        col == 1
                        and np.isfinite(value)
                        and record.get("backend") == "matrix_product_state"
                    ):
                        ax.annotate(
                            "MPS",
                            (i + (j - 1.5) * 0.19, value),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center",
                            fontsize=8,
                        )
            ax.set_xticks(range(len(geometries)), geometries)
            ax.set(ylabel=label, title=("BB" if bc == "bounceback" else "SR"))
            ax.grid(axis="x", visible=False)
    fig.legend(
        handles=[
            Patch(facecolor=c, label=METHOD_LABELS[m]) for c, m in zip(colors, METHODS)
        ]
        + [Patch(facecolor="white", hatch="///", label="Failed validation")],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        "Same compilation settings; missing bars mean unavailable/skipped, not zero cost"
    )
    return fig


def plot_geometry_trials(trials):
    """Show actual predictions, error locations and observed points for a few trials."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    if not trials:
        raise ValueError("Choose at least one trial to display.")
    columns = min(len(trials), 3)
    rows = (len(trials) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(3.5 * columns, 3.3 * rows + 0.5),
        layout="constrained",
    )
    colors = ["#ffffff", "#64748b", "#cf4d36", "#43a6b5"]
    for ax, trial in zip(axes.flat, trials):
        r = trial.record
        ax.set_title(
            f"{r['model']} — {len(trial.train)}/{trial.truth.size} points\nseed {r['data_seed']}",
            fontsize=10,
        )
        if trial.prediction is None:
            ax.text(0.5, 0.5, r["status"], ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        pred, truth = trial.prediction, trial.truth
        image = np.zeros(truth.shape, dtype=int)
        image[pred & truth] = 1
        image[pred & ~truth] = 2
        image[~pred & truth] = 3
        ax.imshow(
            image.T,
            origin="lower",
            cmap=ListedColormap(colors),
            vmin=0,
            vmax=3,
            interpolation="nearest",
        )
        x, y = np.unravel_index(trial.train, truth.shape)
        ax.scatter(x, y, s=5, c="black", alpha=0.5, linewidths=0)
        _draw_raster_boundary(ax, truth, color="#222222")
        ax.set(xlabel="x", ylabel="y")
        ax.grid(False)
    for ax in list(axes.flat)[len(trials) :]:
        ax.set_axis_off()
    fig.legend(
        handles=[
            Patch(facecolor=c, edgecolor="gray", label=label)
            for c, label in zip(
                colors,
                ["Correct fluid", "Correct solid", "False solid", "Missed solid"],
            )
        ]
        + [
            plt.Line2D(
                [],
                [],
                color="black",
                marker=".",
                linestyle="none",
                label="Training point",
            )
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    return fig


def plot_geometry_study(frame, *, sampling=False):
    """Plot seed-level measurements and means; missing values are never zero-filled.

    Sampling curves show each seed faintly, plus the mean; model comparisons
    show individual datasets and mean bars. These are not confidence intervals.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    metrics = [
        ("full_error", "Full-grid error"),
        ("heldout_error", "Unseen-point error"),
        ("bb_link_error", "BB link error"),
        ("sr_link_error", "SR link error"),
        ("fit_seconds", "Training time (s)"),
        ("cx", "Controlled-oracle CX gates"),
    ]
    models = list(frame.model.unique())
    for ax, (metric, title) in zip(axes.flat, metrics):
        if sampling:
            for _, group in frame.groupby("data_seed", sort=False):
                group = group.sort_values("sample_count")
                ax.plot(
                    group.sample_count,
                    group[metric],
                    "o-",
                    color="#3572b0",
                    alpha=0.2,
                    markersize=3,
                    linewidth=0.8,
                )
            means = frame.groupby("sample_count")[metric].mean()
            ax.plot(
                means.index,
                means.values,
                "o-",
                color="#174b75",
                linewidth=2,
                markersize=4,
            )
            ax.set_xlabel("Observed grid points")
        else:
            for i, name in enumerate(models):
                values = frame.loc[frame.model == name, metric].dropna().to_numpy()
                if len(values):
                    ax.bar(i, values.mean(), color="#8fb9c8", width=0.65)
                    offsets = (
                        np.linspace(-0.14, 0.14, len(values))
                        if len(values) > 1
                        else [0]
                    )
                    ax.scatter(
                        i + np.asarray(offsets), values, s=20, color="#174b75", zorder=3
                    )
                else:
                    ax.text(
                        i,
                        0.5,
                        "unavailable",
                        rotation=90,
                        ha="center",
                        transform=ax.get_xaxis_transform(),
                        fontsize=8,
                    )
            ax.set_xticks(range(len(models)), models, rotation=20)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
        if not frame[metric].notna().any():
            ax.text(0.5, 0.5, "No measurements", ha="center", transform=ax.transAxes)
    fig.suptitle(
        "Lines: individual datasets + mean"
        if sampling
        else "Dots: individual datasets; bars: mean"
    )
    return fig
