"""Recreate the archived plots associated with Figures 2–4.

These are historical plotting choices, not validated feature definitions.
See README.md before interpreting the labels.
"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA = BASE / "Windowed"
OUT = BASE / "Reproduced"
CLASSES = ["316L-50Cu", "316L-60Cu"]
COLORS = cm.rainbow([0.0, 1.0])


def distributions(labels):
    """Figures 2 and 3. Preserve the first N observations per mixture."""
    features = np.load(DATA / "Featurespace_5000.npy")
    groups = [np.flatnonzero(labels == i) for i in range(2)]
    count = min(map(len, groups))
    rows = np.concatenate([g[:count] for g in groups])
    with sns.axes_style("ticks"), sns.plotting_context("notebook"):
        fig, ax = plt.subplots(figsize=(5, 3.5), dpi=800)
        for i, group in enumerate(groups):
            # Original column 3 is max + abs(min), not RMS (column 4).
            sns.kdeplot(x=features[group[:count], 3], fill=True, alpha=0.9,
                        color=COLORS[i], label=CLASSES[i], ax=ax)
        ax.set_title("RMS", fontsize=11)
        ax.set_xlabel("RMS Feature", fontsize=10)
        ax.set_ylabel("Probability Density", fontsize=10)
        ax.legend(title="Microstructural State", fontsize=8, title_fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / "RMS kdeplot Distribution.png", bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.5), dpi=800)
        # Original column 6 is sample variance, not skewness (column 7).
        names = np.array(CLASSES)[labels[rows]]
        sns.violinplot(x=names, y=features[rows, 6], hue=names,
                       palette=list(COLORS), legend=False, ax=ax)
        ax.set_title("Skewness distribution", fontsize=11)
        ax.set_xlabel("Powder composition", fontsize=10)
        ax.set_ylabel("Data spread", fontsize=10)
        ax.tick_params(labelsize=9)
        fig.tight_layout()
        fig.savefig(OUT / "Skewness violinplot.png", bbox_inches="tight")
        plt.close(fig)


def dumbbell_with_delta(agg, class_a, class_b, band_order, title, save_path,
                        style_map, xscale="linear", grid_alpha=0.15,
                        line_color="0.55", delta_label="Δ (B − A)"):
    """
    Two-panel plot:
      - Left: dumbbell A vs B
      - Right: delta-only barh (B-A)
    """

    piv = (agg.pivot(index="Band", columns="Categorical", values="Energy")
              .reindex(band_order))

    if class_a not in piv.columns or class_b not in piv.columns:
        raise ValueError(f"Classes not found. Available: {list(piv.columns)}")

    a = piv[class_a].to_numpy()
    b = piv[class_b].to_numpy()
    d = b - a

    y_pos = np.arange(len(band_order))[::-1]  # first label at top

    fig, (ax, axd) = plt.subplots(
        ncols=2, sharey=True, figsize=(12.5, 6), dpi=300,
        gridspec_kw={"width_ratios": [3.8, 1.2], "wspace": 0.05}
    )

    # ---------------- LEFT: Dumbbell ----------------
    for i, band in enumerate(band_order):
        ax.plot([a[i], b[i]], [y_pos[i], y_pos[i]],
                color=line_color, linewidth=3, alpha=0.9, zorder=1)

        ax.scatter(a[i], y_pos[i], s=220,
                   marker=style_map[class_a]["marker"],
                   color=style_map[class_a]["color"],
                   edgecolor="white", linewidth=1.2, zorder=3)

        ax.scatter(b[i], y_pos[i], s=200,
                   marker=style_map[class_b]["marker"],
                   color=style_map[class_b]["color"],
                   edgecolor="white", linewidth=1.2, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(band_order, fontsize=18)
    ax.set_title(title, fontsize=18, pad=18)
    ax.set_xlabel("Spectral energy (a.u.)", fontsize=18)
    ax.set_ylabel("Frequency band", fontsize=18)

    ax.set_xscale(xscale)
    if xscale == "linear":
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_scientific(True)
        fmt.set_powerlimits((0, 0))
        ax.xaxis.set_major_formatter(fmt)

    ax.grid(True, axis="x", alpha=grid_alpha)
    ax.grid(False, axis="y")

    ax.tick_params(axis="both", which="major",
                   labelsize=14, length=8, width=1.5)
    ax.tick_params(axis="both", which="minor",
                   labelsize=12, length=5,  width=1.0)
    ax.minorticks_on()

    # marker legend handles
    h1 = ax.scatter([], [], s=220,
                    marker=style_map[class_a]["marker"],
                    color=style_map[class_a]["color"],
                    edgecolor="white", linewidth=1.2, label=class_a)
    h2 = ax.scatter([], [], s=200,
                    marker=style_map[class_b]["marker"],
                    color=style_map[class_b]["color"],
                    edgecolor="white", linewidth=1.2, label=class_b)

    # ---------------- RIGHT: Delta-only bars ----------------
    dmax = np.nanmax(np.abs(d))
    if not np.isfinite(dmax) or dmax == 0:
        dmax = 1.0
    axd.set_xlim(-1.15 * dmax, 1.15 * dmax)

    axd.barh(y_pos, d, height=0.22, color="0.25", alpha=0.9)
    axd.axvline(0, color="0.6", linewidth=1.5)

    if xscale == "linear":
        fmtd = ScalarFormatter(useMathText=True)
        fmtd.set_scientific(True)
        fmtd.set_powerlimits((0, 0))
        axd.xaxis.set_major_formatter(fmtd)

    axd.grid(True, axis="x", alpha=0.15)
    axd.grid(False, axis="y")


    axd.tick_params(axis="x", which="major", labelsize=14, length=8, width=2)
    axd.tick_params(axis="x", which="minor", labelsize=14, length=5, width=1.5)
    axd.minorticks_on()

    axd.tick_params(axis="y", left=False, labelleft=False)
    axd.set_xlabel(delta_label, fontsize=14)

    from matplotlib.patches import Patch
    delta_patch = Patch(facecolor="0.25", edgecolor="none", label=delta_label)
    ax.legend(handles=[h1, h2, delta_patch], frameon=False,
              loc="lower right", fontsize=16)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def energy(labels):
    """Figure 4 uses a separate, seeded subsample for each mixture."""
    values = np.load(DATA / "Feature_FFT_5000.npy")[:, :5]
    bands = [f"{i}-{i+150} kHz" for i in range(0, 750, 150)]
    count = np.bincount(labels).min()
    records = []
    for i, name in enumerate(CLASSES):
        subset = pd.DataFrame(values[labels == i]).sample(count, random_state=0)
        medians = np.median(np.log10(subset.to_numpy() + 1e-6), axis=0)
        records.extend((name, band, v) for band, v in zip(bands, medians))
    summary = pd.DataFrame(records, columns=["Categorical", "Band", "Energy"])
    styles = {name: {"color": color, "marker": marker}
              for name, color, marker in zip(CLASSES, COLORS, ["*", "D"])}
    title = r"AE Spectral Energy per band (median, $\log_{10}$): 316L-50Cu → 316L-60Cu"
    dumbbell_with_delta(summary, *CLASSES, bands, title,
                        OUT / "Dumbbell_LOG10_delta.png", styles,
                        delta_label=r"$\Delta=\log_{10}(E_B/E_A)$")


if __name__ == "__main__":
    warnings.warn("Historical labels differ from extracted features. See README.md.")
    OUT.mkdir(exist_ok=True)
    labels = np.load(DATA / "classspace_5000.npy").reshape(-1)
    distributions(labels)
    energy(labels)
