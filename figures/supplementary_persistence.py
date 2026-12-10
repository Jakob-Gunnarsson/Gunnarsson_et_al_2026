"""Normalized historical and piControl DCOM comparisons from saved tables."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import linregress


NORMALIZED = Path("outputs/global/normalized")
parser = argparse.ArgumentParser()
parser.add_argument("--picontrol", type=Path, default=Path("outputs/supplementary/picontrol_24_model_means_reference.csv"))
PICONTROL = parser.parse_args().picontrol
OUTPUT = Path("outputs/final_figures")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Latin Modern Sans", "CMU Sans Serif", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
})

groups = pd.read_csv(NORMALIZED / "model_groups_1992-2014.csv").set_index("model")
factors = pd.read_csv(NORMALIZED / "normalization_factors_1992-2014.csv").set_index("model")["factor"]
historical = pd.read_csv(
    NORMALIZED / "diagnostics_global_1850-2014.csv", header=[0, 1], index_col=0,
    parse_dates=True,
)["com"]
control = pd.read_csv(PICONTROL).set_index("model")
models = groups.sort_values("figure1_number").index

early = historical.loc["1850":"1872", models]
recent = historical.loc["1992":"2014", models]
for period, start in [(early, "1850-01-01"), (recent, "1992-01-01")]:
    assert period.index.equals(pd.date_range(start, periods=276, freq="MS"))
    assert period.notna().all().all()

# Tables are in metres; the piControl means use all valid available months.
values = groups[["figure1_number", "group"]].copy()
values["factor"] = factors.reindex(values.index)
values["historical_1850_1872_cm"] = early.mean() * 100
values["historical_1992_2014_cm"] = recent.mean() * 100
values["picontrol_cm"] = control["normalized_dcom_m"].mul(100).reindex(values.index)
values["picontrol_months"] = control["months"].reindex(values.index).fillna(0).astype(int)
values = values.sort_values("figure1_number")
assert len(values) == 26 and values["factor"].notna().all()
assert values["picontrol_cm"].notna().sum() == len(control) == 24

OUTPUT.mkdir(parents=True, exist_ok=True)
table = Path("outputs/supplementary/persistence_values.csv")
table.parent.mkdir(parents=True, exist_ok=True)
values.to_csv(table)

blue, red = plt.cm.Blues(0.5), plt.cm.Reds(0.5)
for column, filename, xlabel in [
    ("picontrol_cm", "supplementary_picontrol.pdf", r"$D_{COM}$ piControl [cm]"),
    ("historical_1850_1872_cm", "supplementary_historical_persistence.pdf", r"$D_{COM}$ 1850–1872 [cm]"),
]:
    data = values.dropna(subset=[column, "historical_1992_2014_cm"])
    x, y = data[column], data["historical_1992_2014_cm"]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for subset, color, alpha in [(data, "0.7", 0.18),
                                  (data[data.group == "low"], blue, 0.16),
                                  (data[data.group == "high"], red, 0.16)]:
        x25, x75 = np.percentile(subset[column], [25, 75])
        y25, y75 = np.percentile(subset["historical_1992_2014_cm"], [25, 75])
        ax.add_patch(Rectangle((x25, y25), x75-x25, y75-y25,
                               facecolor=color, edgecolor="none", alpha=alpha, zorder=0))
    for _, row in data.iterrows():
        color = blue if row.group == "low" else red
        ax.scatter(row[column], row.historical_1992_2014_cm, s=55, facecolor=color,
                   edgecolor="white", linewidth=0.7, alpha=0.35, zorder=2)
        ax.text(row[column], row.historical_1992_2014_cm, str(row.figure1_number),
                ha="center", va="center", fontsize=8, fontweight="bold", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor=color, linewidth=1.1))
    for subset, label, color in [(data[data.group == "low"], "L", blue),
                                 (data, "A", "black"), (data[data.group == "high"], "H", red)]:
        mx, my = subset[column].mean(), subset["historical_1992_2014_cm"].mean()
        ax.scatter(mx, my, s=190, color=color, edgecolor="white", linewidth=1.5,
                   alpha=0.75 if label == "A" else 1, zorder=6)
        ax.text(mx, my, label, ha="center", va="center", color="white", fontsize=10,
                fontweight="bold", zorder=7)
    result = linregress(x, y)
    fit = np.linspace(x.min(), x.max(), 100)
    ax.plot(fit, result.slope * fit + result.intercept, "--", color="grey", lw=2, alpha=0.6, zorder=3)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], ":", color="0.35", lw=1.2, alpha=0.6, zorder=1)
    pad = 0.06 * (hi - lo)
    ax.set_xlim(lo-pad, hi+pad)
    ax.set_ylim(lo-pad, hi+pad)
    ax.text(0.05, 0.95, f"r = {result.rvalue:.2f}\nSlope = {result.slope:.2f}",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8), zorder=20)
    ax.set_title(r"$D_{COM}$ 1992–2014 vs " + ("piControl" if column == "picontrol_cm" else "1850–1872"), loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$D_{COM}$ 1992–2014 [cm]")
    ax.grid(True, zorder=-1)
    ax.set_box_aspect(1)
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=300)
    plt.close(fig)
    print(f"{filename}: n={len(data)}, r={result.rvalue:.8f}, slope={result.slope:.8f}")
