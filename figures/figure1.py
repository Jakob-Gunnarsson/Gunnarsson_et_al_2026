"""Figure 1 

Run from the project root; see README.md before running.
"""

from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from scipy.stats import pearsonr, linregress


diagnostics_file = 'outputs/global/normalized/diagnostics_global_1850-2014.csv'
rho_file = 'outputs/profiles/figure1_density_profiles_1992-2014.csv'
compare_start = '1992-01-01'
compare_end = '2014-12-31'
cutoff = compare_start

ref_products = ["EN4", "IAP", "ECCO"]

variables = ["com", "N2"]

ylims = {
    "com": (55, 95),
    "N2":  (5, 10),
}

ylabels = {
    "com": "[cm]",
    "N2":  r"$[10^{-6}\ \mathrm{s}^{-2}]$",
}

titles_ts = {
    "com": r"(a) $D_{COM}$",
    "N2":  r"(b) $\langle N^2 \rangle$",
}
ref_ts_offsets = {"EN4": (3, -7), "IAP": (3, 4), "ECCO": (3, 1)}

ref_scatter_offsets = {
    "EN4":  (6, 2),
    "IAP":  (6, 2),
    "ECCO": (6, 2),
}

output_dir = Path('outputs/final_figures')
output_dir.mkdir(parents=True, exist_ok=True)
output_file = str(output_dir / 'figure1.pdf')


# STYLE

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


# HELPER FUNCTIONS

def annual_smooth(series, window=5):
    """
    Annual mean followed by centered rolling mean.
    """
    return (
        series
        .resample("YE").mean()
        .rolling(window, center=True, min_periods=1)
        .mean()
    )




def maybe_convert_units(df):
    """
    Convert DCOM to cm and N2 to 10^-6 s^-2 if values appear to be SI-like.
    """
    df = df.copy()

    com_median = np.nanmedian(df["com"].to_numpy())
    if com_median < 5:
        df["com"] = df["com"] * 100.0

    n2_median = np.nanmedian(df["N2"].to_numpy())
    if n2_median < 1e-3:
        df["N2"] = df["N2"] * 1e6

    return df


def add_reference_timeseries(ax, df, var, ref_products, cutoff, offsets):
    """
    Plot reference products as white lines with black outline.
    Dashed before cutoff, solid after cutoff.
    """
    for i, ref_product in enumerate(ref_products):

        if ref_product not in df[var].columns:
            continue

        ref_ann = annual_smooth(df[var][ref_product])

        pre_ann = ref_ann[ref_ann.index < cutoff]
        post_ann = ref_ann[ref_ann.index >= cutoff]

        ax.plot(
            pre_ann.index,
            pre_ann.values,
            color="white",
            lw=1.0,
            linestyle=(0, (5, 4)),
            zorder=10 + i,
            path_effects=[
                pe.Stroke(linewidth=3.0, foreground="black"),
                pe.Normal(),
            ],
        )

        ax.plot(
            post_ann.index,
            post_ann.values,
            color="white",
            lw=1.0,
            linestyle="-",
            zorder=10 + i,
            path_effects=[
                pe.Stroke(linewidth=3.0, foreground="black"),
                pe.Normal(),
            ],
        )

        label_series = post_ann.dropna()
        if label_series.empty:
            label_series = ref_ann.dropna()

        if not label_series.empty:
            ax.annotate(
                ref_product,
                xy=(1, label_series.iloc[-1]),
                xycoords=('axes fraction', 'data'),
                xytext=offsets[ref_product],
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="black",
                zorder=20,
                clip_on=False,
            )


# LOAD DATA

df = pd.read_csv(
    diagnostics_file,
    header=[0, 1],
    index_col=0,
    parse_dates=True,
)

df.columns.names = ["variable", "model"]

df = maybe_convert_units(df)
unnormalized = pd.read_csv(
    'outputs/global/diagnostics_global_1850-2014.csv',
    header=[0, 1], index_col=0, parse_dates=True,
)
unnormalized.columns.names = ["variable", "model"]
unnormalized = maybe_convert_units(unnormalized)
assert df.index.equals(unnormalized.index)
assert df['N2'].columns.equals(unnormalized['N2'].columns)
df['N2'] = unnormalized['N2']
if any((variable, 'ECCO') not in df for variable in ('com', 'N2')):
    raise ValueError('The extended figure requires project-computed ECCO diagnostics')

df_rho = pd.read_csv(
    rho_file,
    header=[0, 1],
    index_col=0,
)

df_rho.columns.names = ["variable", "model"]
df_rho.index = pd.to_numeric(df_rho.index, errors="coerce")
df_rho = df_rho.sort_index()

rho_profiles = df_rho["rho"].copy()


# MODEL GROUPING

df_cmp = df.loc[compare_start:compare_end]

N2_means = df_cmp["N2"].mean()
com_means = df_cmp["com"].mean()

all_models = [
    m for m in df["com"].columns
    if m not in ref_products
]

models_by_com = com_means[all_models].sort_values().index.tolist()

n_models = len(models_by_com)
n_lower = n_models // 2
n_upper = n_models - n_lower

lower_models = models_by_com[:n_lower]
upper_models = models_by_com[n_lower:]

model_numbers = {
    model: i
    for i, model in enumerate(models_by_com, start=1)
}


# COLORS

blue = plt.cm.Blues(0.5)
red  = plt.cm.Reds(0.5)

palette = {m: blue for m in lower_models}
palette.update({m: red for m in upper_models})


# MULTIMODEL TIME SERIES AND MEANS

group_mean_ts = {
    "lower": {
        "com": df["com"][lower_models].mean(axis=1),
        "N2":  df["N2"][lower_models].mean(axis=1),
        "color": blue,
    },
    "upper": {
        "com": df["com"][upper_models].mean(axis=1),
        "N2":  df["N2"][upper_models].mean(axis=1),
        "color": red,
    },
}

all_mean_ts = {
    "com": df["com"][all_models].mean(axis=1),
    "N2":  df["N2"][all_models].mean(axis=1),
}

lower_com_mean = com_means[lower_models].mean()
upper_com_mean = com_means[upper_models].mean()
all_com_mean   = com_means[all_models].mean()

lower_N2_mean = N2_means[lower_models].mean()
upper_N2_mean = N2_means[upper_models].mean()
all_N2_mean   = N2_means[all_models].mean()

lower_com_q25 = np.nanpercentile(com_means[lower_models], 25)
lower_com_q75 = np.nanpercentile(com_means[lower_models], 75)
upper_com_q25 = np.nanpercentile(com_means[upper_models], 25)
upper_com_q75 = np.nanpercentile(com_means[upper_models], 75)

lower_N2_q25 = np.nanpercentile(N2_means[lower_models], 25)
lower_N2_q75 = np.nanpercentile(N2_means[lower_models], 75)
upper_N2_q25 = np.nanpercentile(N2_means[upper_models], 25)
upper_N2_q75 = np.nanpercentile(N2_means[upper_models], 75)


# FIGURE LAYOUT

fig, axs = plt.subplots(
    2, 2,
    figsize=(11, 10.8),
    gridspec_kw={
        "wspace": 0.28 * 0.75,
        "hspace": 0.34 * 0.75,
    },
)

ax_com  = axs[0, 0]
ax_N2   = axs[0, 1]
ax_corr = axs[1, 0]
ax_b    = axs[1, 1]

axes_ts = [ax_com, ax_N2]


# PANELS A & B — TIME SERIES

for ax, var in zip(axes_ts, variables):

    # Individual CMIP annual-smoothed time series
    for model in models_by_com:

        model_ann = annual_smooth(df[var][model])

        ax.plot(
            model_ann.index,
            model_ann.values,
            color=palette[model],
            lw=1.15,
            alpha=0.40,
            zorder=2,
        )

    # Lower group mean
    lower_ann = annual_smooth(group_mean_ts["lower"][var])
    ax.plot(
        lower_ann.index,
        lower_ann.values,
        color=blue,
        lw=3.0,
        zorder=8,
    )

    # Upper group mean
    upper_ann = annual_smooth(group_mean_ts["upper"][var])
    ax.plot(
        upper_ann.index,
        upper_ann.values,
        color=red,
        lw=3.0,
        zorder=8,
    )

    # All-model mean
    all_ann = annual_smooth(all_mean_ts[var])
    ax.plot(
        all_ann.index,
        all_ann.values,
        color="k",
        lw=2.4,
        alpha=0.95,
        zorder=9,
    )

    # Reference products
    add_reference_timeseries(
        ax=ax,
        df=df,
        var=var,
        ref_products=ref_products,
        cutoff=cutoff,
        offsets=ref_ts_offsets,
    )

    ax.set_xlim((pd.Timestamp('1850-01-01'), pd.Timestamp('2014-12-31')))
    ax.set_ylim(ylims[var])
    ax.set_ylabel(ylabels[var])
    ax.set_title(titles_ts[var], loc="left")
    ax.set_xlabel("Year")
    ax.grid(True, zorder=-1)


# PANEL C — DCOM VS N2

N2_q25 = np.nanpercentile(N2_means[all_models], 25)
N2_q75 = np.nanpercentile(N2_means[all_models], 75)
com_q25 = np.nanpercentile(com_means[all_models], 25)
com_q75 = np.nanpercentile(com_means[all_models], 75)

# All-model IQR box
ax_corr.add_patch(
    Rectangle(
        (N2_q25, com_q25),
        N2_q75 - N2_q25,
        com_q75 - com_q25,
        facecolor="0.7",
        edgecolor="none",
        alpha=0.18,
        zorder=0,
    )
)

# Lower-group IQR box
ax_corr.add_patch(
    Rectangle(
        (lower_N2_q25, lower_com_q25),
        lower_N2_q75 - lower_N2_q25,
        lower_com_q75 - lower_com_q25,
        facecolor=blue,
        edgecolor="none",
        alpha=0.16,
        zorder=1,
    )
)

# Upper-group IQR box
ax_corr.add_patch(
    Rectangle(
        (upper_N2_q25, upper_com_q25),
        upper_N2_q75 - upper_N2_q25,
        upper_com_q75 - upper_com_q25,
        facecolor=red,
        edgecolor="none",
        alpha=0.16,
        zorder=1,
    )
)

# Individual CMIP models
for model in models_by_com:

    i = model_numbers[model]

    ax_corr.text(
        N2_means[model],
        com_means[model],
        str(i),
        ha="center",
        va="center",
        color="black",
        fontsize=8,
        fontweight="bold",
        zorder=4,
        bbox=dict(
            boxstyle="circle,pad=0.18",
            facecolor="white",
            edgecolor=palette[model],
            linewidth=1.1,
        ),
    )

# Group means
for x, y, label, color in [
    (lower_N2_mean, lower_com_mean, "L", blue),
    (upper_N2_mean, upper_com_mean, "H", red),
    (all_N2_mean,   all_com_mean,   "A", "black"),
]:

    ax_corr.scatter(
        x,
        y,
        s=190,
        color=color,
        edgecolor="white",
        linewidth=1.5,
        alpha=0.75 if label == "A" else 1.0,
        zorder=6,
    )

    ax_corr.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        color="white",
        fontsize=10,
        fontweight="bold",
        zorder=7,
    )

# Reference products
for ref_product in ref_products:

    if ref_product not in N2_means.index or ref_product not in com_means.index:
        continue

    ax_corr.scatter(
        N2_means[ref_product],
        com_means[ref_product],
        s=50,
        facecolor="white",
        edgecolor="black",
        linewidth=0.1,
        path_effects=[
            pe.Stroke(linewidth=2, foreground="black"),
            pe.Normal(),
        ],
        alpha=1,
        zorder=9,
    )

    ax_corr.annotate(
        ref_product,
        xy=(N2_means[ref_product], com_means[ref_product]),
        xytext=ref_scatter_offsets[ref_product],
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="black",
        zorder=10,
    )

# Regression line, safely ignoring NaNs
reg_df = pd.DataFrame({
    "N2": N2_means[all_models],
    "com": com_means[all_models],
}).dropna()

if len(reg_df) >= 2:

    r, p = pearsonr(reg_df["N2"], reg_df["com"])
    slope, intercept, _, _, _ = linregress(reg_df["N2"], reg_df["com"])

    x_fit = np.linspace(reg_df["N2"].min(), reg_df["N2"].max(), 100)
    y_fit = slope * x_fit + intercept

    ax_corr.plot(
        x_fit,
        y_fit,
        "--",
        color="grey",
        lw=2,
        alpha=0.6,
    )

    ax_corr.text(
        0.05,
        0.95,
        f"r = {r:.2f}\nSlope = {slope:.2f} cm s²",
        transform=ax_corr.transAxes,
        fontsize=10,
        va="top",
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8,
        ),
    )

ax_corr.set_xlabel(r"$[10^{-6}\ \mathrm{s}^{-2}]$")
ax_corr.set_ylabel("[cm]")
ax_corr.set_title(r"(c) $D_{COM}$ vs $\langle N^2 \rangle$", loc="left")
ax_corr.set_ylim((56, 94))
ax_corr.set_xlim(ylims['N2'])
ax_corr.grid(True, zorder=-1)


# PANEL D — DENSITY ANOMALY PROFILES

rho_cmip_models = [
    m for m in models_by_com
    if m in rho_profiles.columns
]

rho_ref_products = [
    m for m in ref_products
    if m in rho_profiles.columns
]

cmip_lw = 1.0
cmip_alpha = 0.50
cmip_zorder = 2

# CMIP profiles: same linewidth, alpha, and zorder for both groups
for m in rho_cmip_models:

    prof = rho_profiles[m].dropna()

    ax_b.plot(
        prof.values,
        prof.index.values,
        color=palette[m],
        linewidth=cmip_lw,
        alpha=cmip_alpha,
        zorder=cmip_zorder,
    )

# Observational range on top
if len(rho_ref_products) > 0:

    obs_profiles = rho_profiles[rho_ref_products]

    obs_min = obs_profiles.min(axis=1)
    obs_max = obs_profiles.max(axis=1)

    # Require at least two observational products at a depth
    valid_obs = obs_profiles.notna().sum(axis=1) >= 2

    y_obs = obs_profiles.index.values[valid_obs]
    x1_obs = obs_min.values[valid_obs]
    x2_obs = obs_max.values[valid_obs]

    ax_b.fill_betweenx(
        y_obs,
        x1_obs,
        x2_obs,
        facecolor="white",
        edgecolor="none",
        alpha=0,
        linewidth=0,
        zorder=5,
    )

    ax_b.plot(
        x1_obs,
        y_obs,
        color="black",
        linewidth=0.7,
        alpha=0.95,
        zorder=6,
    )

    ax_b.plot(
        x2_obs,
        y_obs,
        color="black",
        linewidth=0.7,
        alpha=0.95,
        zorder=6,
    )

ax_b.axvline(
    0,
    color="k",
    linewidth=1.0,
    zorder=0,
)

ax_b.set_ylim(4000, 0)
ax_b.set_xlim(-3.45, 0.67)

ax_b.set_xlabel(r"[kg m$^{-3}$]")
ax_b.set_ylabel("[m]")
ax_b.set_title(r"(d) $\delta \rho$", loc="left")
ax_b.grid(True, zorder=-1)

obs_patch = Patch(
    facecolor="white",
    edgecolor="black",
    linewidth=0.8,
    alpha=0.80,
    label="Observational range",
)
group_symbol = r'$D_{COM}$'

panel_d_legend_elements = [
    Line2D(
        [0], [0],
        color=blue,
        lw=cmip_lw,
        alpha=cmip_alpha,
        label=f"Low-stratified {group_symbol} models",
    ),
    Line2D(
        [0], [0],
        color=red,
        lw=cmip_lw,
        alpha=cmip_alpha,
        label=f"High-stratified {group_symbol} models",
    ),
    obs_patch,
]

ax_b.legend(
    handles=panel_d_legend_elements,
    loc="lower left",
    fontsize=8.5,
    frameon=True,
    framealpha=0.9,
    borderpad=0.4,
    handlelength=2.4,
)


# MODEL KEY AND SUMMARY LEGEND

lower_labels = [
    f"{model_numbers[m]:>2}: {m}"
    for m in lower_models
]

upper_labels = [
    f"{model_numbers[m]:>2}: {m}"
    for m in upper_models
]


def split_list_two_cols(lst):
    k = (len(lst) + 1) // 2
    return lst[:k], lst[k:]


lower_col1, lower_col2 = split_list_two_cols(lower_labels)
upper_col1, upper_col2 = split_list_two_cols(upper_labels)

lower_text_1 = "\n".join(lower_col1)
lower_text_2 = "\n".join(lower_col2)
upper_text_1 = "\n".join(upper_col1)
upper_text_2 = "\n".join(upper_col2)


# Move columns very slightly farther apart
xB1, xB2, xR1, xR2 = 0.195, 0.375, 0.535, 0.715

# Move model lists slightly closer to the figure
y_title = -0.005
y_text  = -0.015

fig.text(xB1, y_title, f"Low-stratified {group_symbol} models",
         color=blue, fontsize=15.0, fontweight="bold", ha="left", va="bottom")
fig.text(xR1, y_title, f"High-stratified {group_symbol} models",
         color=red, fontsize=15.0, fontweight="bold", ha="left", va="bottom")

for x, labels, color in zip(
    [xB1, xB2, xR1, xR2],
    [lower_text_1, lower_text_2, upper_text_1, upper_text_2],
    [blue, blue, red, red],
):
    fig.text(x, y_text, labels, color=color,
             fontsize=11.5, ha="left", va="top", family="monospace")

summary_legend_elements = [
    Line2D(
        [0], [0],
        color=blue,
        lw=3,
        label=f"Low strat. {group_symbol} mean",
    ),
    Line2D(
        [0], [0],
        color=red,
        lw=3,
        label=f"High strat. {group_symbol} mean",
    ),
    Line2D(
        [0], [0],
        color="k",
        lw=2.4,
        label="All-model mean",
    ),
    Line2D(
        [0], [0],
        color="white",
        lw=1.0,
        label="Observational products",
        path_effects=[
            pe.Stroke(linewidth=3, foreground="black"),
            pe.Normal(),
        ],
    ),
]

ax_com.legend(
    handles=summary_legend_elements,
    loc="lower left",
    fontsize=9,
    frameon=True,
    framealpha=0.3,
    handlelength=2.0,
    handletextpad=0.6,
    borderpad=0.5,
)


# FINAL FORMATTING

for ax in [ax_com, ax_N2, ax_corr, ax_b]:
    ax.set_box_aspect(1)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0,
    transparent=True,
)

plt.show()
