# -*- coding: utf-8 -*-
"""
Dumbbell plot per AE frequency band (2 classes) + right-side DELTA panel only.

Left panel:
- class A point (star) + class B point (diamond) connected by a grey line

Right panel:
- Δ = (B - A) per band as horizontal bars
  NOTE: if you plot LOG10 energy, Δ = log10(E_B/E_A) (log-ratio)

Outputs:
- Dumbbell_RAW_delta.png
- Dumbbell_LOG10_delta.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import ScalarFormatter



# -------------------- Paths --------------------
base_dir = os.path.dirname(
    __file__) if "__file__" in globals() else os.getcwd()
dataset_path = os.path.join(base_dir, "Windowed")
out_dir = os.path.join(base_dir, "Visualization_Plots")
os.makedirs(out_dir, exist_ok=True)



# -------------------- Load data --------------------
X = np.load(os.path.join(dataset_path, "Feature_FFT_5000.npy"))
y = np.load(os.path.join(dataset_path, "classspace_5000.npy")).reshape(-1)

label_map = {0: "316L-50Cu", 1: "316L-60Cu"}
y = pd.Series(y).replace(label_map).astype(str).to_numpy()

feature_labels = ["0-150 kHz", "150-300 kHz",
                  "300-450 kHz", "450-600 kHz", "600-750 kHz"]
X = X[:, :len(feature_labels)]

# Plot only selected bands if you want (e.g., [0,2,4])
cols_to_plot = list(range(len(feature_labels)))
band_labels = [feature_labels[i] for i in cols_to_plot]
X_sel = X[:, cols_to_plot]


# -------------------- Helpers --------------------
def balance_min_count(X_in, y_in, random_state=0):
    """Downsample each class to the minimum class count (deterministic)."""
    df = pd.DataFrame(X_in)
    df["Categorical"] = y_in
    raw_counts = df["Categorical"].value_counts()
    m = raw_counts.min()
    df_bal = (df.groupby("Categorical", group_keys=False)
                .apply(lambda g: g.sample(m, random_state=random_state))
                .reset_index(drop=True))
    bal_counts = df_bal["Categorical"].value_counts()
    yb = df_bal["Categorical"].to_numpy()
    Xb = df_bal.drop(columns=["Categorical"]).to_numpy()
    return Xb, yb, raw_counts, bal_counts


def summarize_per_band(X_in, y_in, band_labels_in, stat="median"):
    """Return DataFrame with columns: Categorical, Band, Energy (summary per class per band)."""
    df = pd.DataFrame(X_in, columns=band_labels_in)
    df["Categorical"] = y_in
    long = df.melt(id_vars="Categorical", var_name="Band", value_name="Energy")

    if stat == "median":
        return long.groupby(["Categorical", "Band"])["Energy"].median().reset_index()
    if stat == "mean":
        return long.groupby(["Categorical", "Band"])["Energy"].mean().reset_index()

    raise ValueError("stat must be 'median' or 'mean'")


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



# -------------------- Balance + classes --------------------
BALANCE = True
STAT = "median"
EPS = 1e-6

if BALANCE:
    Xb, yb, raw_counts, bal_counts = balance_min_count(
        X_sel, y, random_state=0)
    print("[INFO] Raw counts:\n", raw_counts)
    print("[INFO] Balanced counts:\n", bal_counts)
else:
    Xb, yb = X_sel, y

classes = list(pd.unique(yb))
if len(classes) != 2:
    raise ValueError(f"Need exactly 2 classes. Found: {classes}")

class_a, class_b = classes[0], classes[1]

# -------------------- Stable colors + markers --------------------
# Stable mapping: class -> color (rainbow or pick your own)
rainbow_colors = cm.rainbow(np.linspace(0, 1, len(classes)))
class_color_map = dict(zip(classes, rainbow_colors))

# Stable mapping: class -> marker (star + diamond)
class_marker_map = {class_a: "*", class_b: "D"}

STYLE_MAP = {
    cls: {"color": class_color_map[cls], "marker": class_marker_map[cls]}
    for cls in classes
}

# -------------------- RAW plot --------------------
agg_raw = summarize_per_band(Xb, yb, band_labels, stat=STAT)
title_raw = f"AE Spectral Energy per band ({STAT}, RAW): {class_a} → {class_b}"
dumbbell_with_delta(
    agg=agg_raw,
    class_a=class_a, class_b=class_b,
    band_order=band_labels,
    title=title_raw,
    save_path=os.path.join(out_dir, "Dumbbell_RAW_delta.png"),
    style_map=STYLE_MAP,
    xscale="linear",
    delta_label="Δ (B − A)"
)

# -------------------- LOG10 plot --------------------
if np.any(Xb < 0):
    print("[WARN] Negative values exist; skipping LOG10 plot.")
else:
    Xlog = np.log10(Xb + EPS)
    agg_log = summarize_per_band(Xlog, yb, band_labels, stat=STAT)

    # Note: Δ here is log10(E_B/E_A)
    title_log = rf"AE Spectral Energy per band ({STAT}, $\log_{{10}}$): {
        class_a} → {class_b}"
    dumbbell_with_delta(
        agg=agg_log,
        class_a=class_a, class_b=class_b,
        band_order=band_labels,
        title=title_log,
        save_path=os.path.join(out_dir, "Dumbbell_LOG10_delta.png"),
        style_map=STYLE_MAP,
        xscale="linear",
        delta_label=r"$\Delta=\log_{10}(E_B/E_A)$"
    )

print("[DONE] Saved to:", out_dir)
