"""Figure 4.

Run from the project root; see README.md before running.
"""

# Figure 1 set these shared notebook plotting defaults before this cell.
import matplotlib as mpl
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Latin Modern Sans", "CMU Sans Serif", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.spines.top": True,
    "axes.spines.right": True,
})

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import pearsonr, linregress

CONSERVATIVE_PATH = Path('outputs/global/normalized/diagnostics_depth_decomposition.csv')
compare_start = '1992-01-01'
compare_end = '2014-12-31'

ref_products = [
    "EN4",
    "IAP",
    "ECCO",
]
# Model-group colors from Figure 1
model_blue = plt.cm.Blues(0.5)
model_red = plt.cm.Reds(0.5)


# Temperature/salinity colors from Figure 2
SALINITY_COLOR = "#00A6A6"
THETA_COLOR = "#8E3B8F"

RESIDUAL_COLOR = "0.75"
def read_diag(path):

    return pd.read_csv(
        path,
        header=[0, 1],
        index_col=0,
        parse_dates=True,
    )


def get_metric(
    df,
    candidates,
):

    available = list(
        df.columns
        .get_level_values(0)
        .unique()
    )

    for name in candidates:

        if name in available:
            return df[name]

    raise KeyError(
        f"None of {candidates} found.\n"
        f"Available metrics: {available}"
    )




def anomaly(s):

    return (
        s
        - s.mean()
    )




# FIGURE-1 GROUPING

def fig1_order_and_groups(fallback_full, available_models):
    from analysis.model_groups import model_groups

    ranking = Path('outputs/global/normalized/diagnostics_global_1992-2014.csv')
    means, lower, upper = model_groups(1992, 2014, ranking)
    if set(available_models) != set(means.index):
        raise ValueError('Decomposition models do not match historical DCOM groups')
    numbers = {model: i for i, model in enumerate(means.index, start=1)}
    return means.index.tolist(), lower, upper, numbers, True

df_cons = read_diag(CONSERVATIVE_PATH).loc[compare_start:compare_end]
if df_cons.empty:
    raise RuntimeError("No diagnostics in the requested period.")

if not df_cons.index.equals(pd.date_range('1992-01-01', '2014-12-01', freq='MS')):
    raise ValueError("The extended decomposition must contain all 276 monthly timestamps")

required = [
    "DCOM", "DCOM_T", "DCOM_S",
    "DCOM_upper_T", "DCOM_upper_S",
    "DCOM_deep_T", "DCOM_deep_S",
    "DCOM_residual_TS", "DCOM_residual",
]
missing = [name for name in required
           if name not in df_cons.columns.get_level_values(0)]
if missing:
    raise KeyError(f"Missing metrics: {missing}")

# The CSV has two-level (metric, model) columns.
# Convert meters to centimeters consistently for all metrics.
def metric_cm(name):
    return 100.0 * df_cons[name].mean(axis=0)

D_full_all = metric_cm("DCOM")
D_upper_T_all = metric_cm("DCOM_upper_T")
D_upper_S_all = metric_cm("DCOM_upper_S")
D_deep_T_all = metric_cm("DCOM_deep_T")
D_deep_S_all = metric_cm("DCOM_deep_S")
D_residual_all = metric_cm("DCOM_residual")
D_residual_TS_all = metric_cm("DCOM_residual_TS")

# These are sums of separately evaluated contributions, not
# sequential-mixing totals. The nonlinear residual is global.
D_upper_all = D_upper_T_all + D_upper_S_all
D_deep_all = D_deep_T_all + D_deep_S_all

# Verify that the stored residual uses the expected sign/convention.
closure = (D_full_all - D_upper_all - D_deep_all
           - D_residual_all).dropna()
if not np.allclose(closure.to_numpy(), 0.0, atol=1e-5, rtol=1e-6):
    raise ValueError(
        "DCOM != four components + DCOM_residual. "
        f"Max closure error: {closure.abs().max():.6g} cm. "
        "Check the CSV's residual definition."
    )

# MODELS / OBSERVATIONS
all_names = list(D_full_all.index)
obs_names = [name for name in ref_products if name in all_names]
models = [name for name in all_names if name not in ref_products]
required_series = [D_full_all, D_upper_all, D_deep_all,
                   D_upper_T_all, D_upper_S_all,
                   D_deep_T_all, D_deep_S_all, D_residual_all]
models = [m for m in models
          if all(np.isfinite(series.get(m, np.nan))
                 for series in required_series)]

D_upper = D_upper_all.loc[models]
D_deep = D_deep_all.loc[models]
D_full = D_full_all.loc[models]

# MODEL GROUPS
(models_by_com, lower_models, upper_models,
 model_numbers, used_fig1) = fig1_order_and_groups(D_full, models)

palette = {m: model_blue for m in lower_models}
palette.update({m: model_red for m in upper_models})
valid_lower = [m for m in lower_models if m in D_upper.index]
valid_upper = [m for m in upper_models if m in D_upper.index]
valid_all = [m for m in models_by_com if m in D_upper.index]
if not valid_lower or not valid_upper:
    raise RuntimeError("Could not construct upper/lower model groups.")

# PANEL (a): CONTRIBUTION ANOMALIES
U_anom = anomaly(D_upper)
D_anom = anomaly(D_deep)
lower_U_mean = U_anom.loc[valid_lower].mean()
lower_D_mean = D_anom.loc[valid_lower].mean()
upper_U_mean = U_anom.loc[valid_upper].mean()
upper_D_mean = D_anom.loc[valid_upper].mean()
all_U_mean = 0.0
all_D_mean = 0.0

obs_U_anom = {}
obs_D_anom = {}
for obs in obs_names:
    if np.isfinite(D_upper_all.get(obs, np.nan)) and np.isfinite(D_deep_all.get(obs, np.nan)):
        obs_U_anom[obs] = D_upper_all[obs] - D_upper.mean()
        obs_D_anom[obs] = D_deep_all[obs] - D_deep.mean()

reg_df = pd.DataFrame({
    "upper": U_anom.loc[valid_all],
    "deep": D_anom.loc[valid_all],
}).dropna()
if len(reg_df) >= 2 and reg_df["upper"].nunique() > 1 and reg_df["deep"].nunique() > 1:
    r_upper_deep, p_upper_deep = pearsonr(reg_df["upper"], reg_df["deep"])
    reg_slope, reg_intercept, _, _, _ = linregress(reg_df["upper"], reg_df["deep"])
else:
    r_upper_deep = np.nan
    reg_slope = np.nan
    reg_intercept = np.nan

# PANEL E: GROUP-DIFFERENCE ATTRIBUTION
budget_models = models
upper_budget = [m for m in upper_models if m in budget_models]
lower_budget = [m for m in lower_models if m in budget_models]
if not upper_budget or not lower_budget:
    raise RuntimeError("Could not construct groups for panel (e).")

def group_difference(series):
    return series.loc[upper_budget].mean() - series.loc[lower_budget].mean()

DELTA_full = group_difference(D_full_all)
if np.isclose(DELTA_full, 0):
    raise RuntimeError("Upper-lower DCOM group difference is nearly zero.")

DELTA_upper_T = group_difference(D_upper_T_all)
DELTA_upper_S = group_difference(D_upper_S_all)
DELTA_deep_T = group_difference(D_deep_T_all)
DELTA_deep_S = group_difference(D_deep_S_all)
DELTA_residual = group_difference(D_residual_all)
DELTA_upper = DELTA_upper_T + DELTA_upper_S
DELTA_deep = DELTA_deep_T + DELTA_deep_S

pct = lambda x: 100.0 * x / DELTA_full
P_upper_T, P_upper_S = pct(DELTA_upper_T), pct(DELTA_upper_S)
P_deep_T, P_deep_S = pct(DELTA_deep_T), pct(DELTA_deep_S)
P_upper, P_deep = pct(DELTA_upper), pct(DELTA_deep)
P_residual = pct(DELTA_residual)

print("Using Figure-1 grouping:", used_fig1)
print("Models in panels d/e:", len(valid_all))
print("Observational products:", obs_names)
print("Upper - lower group difference [cm]")
print(f"  Full DCOM:       {DELTA_full:9.4f}")
print(f"  Upper T / S:     {DELTA_upper_T:9.4f} / {DELTA_upper_S:9.4f}")
print(f"  Deep T / S:      {DELTA_deep_T:9.4f} / {DELTA_deep_S:9.4f}")
print(f"  Global residual: {DELTA_residual:9.4f}")
print("Percentage attribution:")
print(f"  Upper: {P_upper:.2f}%, Deep: {P_deep:.2f}%, Residual: {P_residual:.2f}%")
print(f"  Total: {P_upper + P_deep + P_residual:.6f}%")
print(f"Panel d: r={r_upper_deep:.3f}, slope={reg_slope:.3f}")




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import pearsonr, linregress


# FIGURE 4
#
# (a) Upper vs deep DCOM anomalies relative to CMIP6 MMM
# (b) High-low CMIP6 group attribution
# (c) CMIP6 MMM - observational mean attribution
#
# Layout:
#   Square scatterplot on left
#   Two horizontal attribution panels in middle
#   Single-column legend on far right


# 1. COMPONENT BUDGET

components = {
    "Upper T": D_upper_T_all,
    "Upper S": D_upper_S_all,
    "Deep T": D_deep_T_all,
    "Deep S": D_deep_S_all,
    "Residual": D_residual_all,
}

component_names = list(components)

budget = pd.DataFrame(components)
budget["Full"] = D_full_all

budget["Upper"] = budget["Upper T"] + budget["Upper S"]
budget["Deep"] = budget["Deep T"] + budget["Deep S"]

required_cols = component_names + ["Full", "Upper", "Deep"]

models = [
    m for m in models_by_com
    if m in budget.index
    and np.isfinite(budget.loc[m, required_cols]).all()
]

low = [m for m in lower_models if m in models]
high = [m for m in upper_models if m in models]

obs = [
    o for o in ["EN4", "IAP", "ECCO"]
    if o in budget.index
    and np.isfinite(budget.loc[o, required_cols]).all()
]

if not low or not high or not obs:
    raise ValueError("Missing models, groups, or observations.")


# 2. ATTRIBUTION DIFFERENCES

delta_HL = (
    budget.loc[high].mean()
    - budget.loc[low].mean()
)

delta_OBS = (
    budget.loc[models].mean()
    - budget.loc[obs].mean()
)

for name, delta in [
    ("High-low", delta_HL),
    ("CMIP6 MMM-OBS", delta_OBS),
]:

    error = delta[component_names].sum() - delta["Full"]

    if not np.isclose(error, 0, atol=1e-5, rtol=1e-6):
        raise ValueError(
            f"{name} closure error: {error:.6g} cm"
        )

    if np.isclose(delta["Full"], 0):
        raise ValueError(
            f"{name}: full difference is too small."
        )


# 3. PRINT RESULTS

for name, delta in [
    ("HIGH - LOW", delta_HL),
    ("CMIP6 MMM - OBS MEAN", delta_OBS),
]:

    table = pd.DataFrame({
        "Difference (cm)": delta[
            component_names + ["Full"]
        ],
        "Contribution (%)": (
            100 * delta[
                component_names + ["Full"]
            ] / delta["Full"]
        ),
    })

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)
    print(table.round(2).to_string())


# 4. COLORS AND STYLE

model_blue = plt.cm.Blues(0.5)
model_red = plt.cm.Reds(0.5)

colors = {
    "Upper T": "#71307E",
    "Upper S": "#168D78",
    "Deep T": "#B68AC4",
    "Deep S": "#78C8B5",
    "Residual": "#B8B8B8",
}

TEXT = "0.20"
MUTED = "0.45"
AXIS = "0.65"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": AXIS,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# 5. HORIZONTAL ATTRIBUTION PANEL
# UNCHANGED



# 6. FIGURE LAYOUT
# UNCHANGED

fig = plt.figure(figsize=(14.0, 7.5))

# Attribution panels in middle
ax_b = fig.add_axes([
    0.42, 0.65, 0.34, 0.23
])

ax_c = fig.add_axes([
    0.42, 0.36, 0.34, 0.23
])


# ATTRIBUTION PANELS
# UNCHANGED

names = ["Upper T", "Upper S", "Deep T", "Deep S"]
labels = ["Upper thermal", "Upper haline", "Deep thermal", "Deep haline"]
individual = budget.loc[models, names] - budget.loc[obs, names].mean()
quartiles = np.percentile(individual.to_numpy(dtype=float), [25, 75], axis=0)
gap = .08
height = (.5413 - gap) / 2
for ax, bottom in [(ax_b, .34 + .5413 - height), (ax_c, .34)]:
    x, _, width, _ = ax.get_position().bounds
    ax.set_position([x + .025, bottom, width - .025, height])

for ax, delta, title in [
    (ax_b, delta_HL, "(a) High–low group attribution"),
    (ax_c, delta_OBS, "(b) MMM–OBS attribution"),
]:
    ax.set_title(title, loc="left", fontsize=11, pad=8, color=TEXT)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.92", linewidth=.5)
    ax.axvline(0, color="0.7", lw=.8, zorder=1)
    for i, name in enumerate(names):
        y = 3 - i
        if ax is ax_c:
            q25, q75 = quartiles[:, i]
            cap_height = 0.10

            ax.hlines(y, q25, q75,
                    color=colors[name], lw=2, zorder=2)

            ax.vlines([q25, q75], y - cap_height, y + cap_height,
                    color=colors[name], lw=2, zorder=2)
        value = float(delta[name])
        ax.plot(value, y, "o", color=colors[name], markersize=7.5, zorder=3)
        ax.annotate(f"{100 * value / float(delta['Full']):.0f}%", (value, y),
                    xytext=(5, 6 if ax is ax_c else 0), textcoords="offset points",
                    fontsize=8, color="0.25", ha="left",
                    va="bottom" if ax is ax_c else "center")
    ax.set_yticks([3, 2, 1, 0], labels, fontsize=8)
    for tick, name in zip(ax.get_yticklabels(), names):
        tick.set_color(np.array(mcolors.to_rgb(colors[name])) * .75)
        tick.set_ha("left")
        tick.set_x(-.19)
    ax.set_ylim(-.6, 3.6)
    ax.set_xlim(-2.5, 6)
    ax.set_xticks(np.arange(-2, 7, 1))
    ax.tick_params(axis="x", labelsize=8, length=3, color="0.65")
    ax.tick_params(axis="y", length=0, pad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("0.65")
ax_b.tick_params(axis="x", bottom=False, labelbottom=False)
ax_b.spines["bottom"].set_visible(False)
ax_c.set_xlabel("Contribution to full difference [cm]", fontsize=9, labelpad=3)


# 8. SAVE

figure_dir = Path('outputs/final_figures')
figure_dir.mkdir(parents=True, exist_ok=True)
output_file = figure_dir / 'figure4.pdf'
fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.04,
)

plt.show()
