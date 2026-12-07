"""Figure 3: density-anomaly differences between model groups.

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
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import FormatStrFormatter
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

DENSITY_DIFFERENCE_PATH = Path('outputs/density/composite/model_difference_delta_rho.nc')
split_depth = 2000
max_depth = 4500
ds_difference = xr.open_dataset(
    DENSITY_DIFFERENCE_PATH
)

ds_zonal = ds_difference.mean("x")
# Upper/lower group colors for density-difference panels
upper_color = plt.cm.Reds(0.6)
lower_color = plt.cm.Blues(0.6)

custom_div = mcolors.LinearSegmentedColormap.from_list(
    "blue_white_red",
    [
        upper_color,
        "white",
        lower_color,
    ],
    N=256
)

vars_to_plot = [
    "rho",
    "rho_t",
    "rho_s",
]

density_titles = [
    r"(a) Total density anomaly difference",
    r"(b) Thermal contribution",
    r"(c) Haline contribution",
]
vmax = 0.205
vmin = -0.205

vabs = max(
    abs(vmin),
    abs(vmax)
)

levels = np.linspace(
    -vabs,
    vabs,
    13
)

upper_yticks = [
    0,
    500,
    1000,
    1500,
]

deep_yticks = [
    2000,
    2625,
    3250,
    3875,
]

figure_dir = Path('outputs/final_figures')
figure_dir.mkdir(parents=True, exist_ok=True)
output_file = figure_dir / 'figure3.pdf'

fig = plt.figure(figsize=(6.6, 8.0), constrained_layout=False)
outer = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 0.045, 0.04],
                 wspace=0, left=0.13, right=0.94, bottom=0.065, top=0.955)
left_grid = GridSpecFromSubplotSpec(
    3,
    1,

    subplot_spec=outer[
        0,
        0
    ],

    hspace=0.14,
)


density_axes = []


for j in range(3):

    panel_grid = GridSpecFromSubplotSpec(
        2,
        1,

        subplot_spec=left_grid[
            j,
            0
        ],

        height_ratios=[
            1,
            1,
        ],

        hspace=0.075,
    )


    ax_upper = fig.add_subplot(
        panel_grid[
            0,
            0
        ]
    )


    ax_deep = fig.add_subplot(
        panel_grid[
            1,
            0
        ],

        sharex=ax_upper
    )


    density_axes.append(
        (
            ax_upper,
            ax_deep
        )
    )


# LATITUDE TICKS

xticks = [
    -60,
    -40,
    -20,
    0,
    20,
    40,
    60,
    80,
]

xticklabels = [
    r"60$^\circ$S",
    r"40$^\circ$S",
    r"20$^\circ$S",
    r"0$^\circ$",
    r"20$^\circ$N",
    r"40$^\circ$N",
    r"60$^\circ$N",
    r"80$^\circ$N",
]


# PLOT A-C

cf = None


for j, v in enumerate(
    vars_to_plot
):

    ax_upper, ax_deep = (
        density_axes[j]
    )


    # 0-2000 m

    ax = ax_upper

    ax.set_rasterization_zorder(
        10
    )


    cf = ax.contourf(
        ds_zonal["y"],
        ds_zonal["depth"],
        ds_zonal[v],

        levels=levels,

        extend="both",

        cmap=custom_div,

        zorder=1
    )


    ax.set_ylim(
        split_depth,
        0
    )

    ax.set_xlim(
        -75,
        88
    )


    ax.set_title(
        density_titles[j],

        loc="left",

        fontsize=10,

        pad=3
    )


    ax.set_yticks(
        upper_yticks
    )


    ax.tick_params(
        axis="y",

        labelsize=8.5,

        length=3,

        width=0.7
    )


    ax.tick_params(
        axis="x",

        bottom=False,

        labelbottom=False
    )


    # 2000-4500 m

    ax = ax_deep

    ax.set_rasterization_zorder(
        10
    )


    cf = ax.contourf(
        ds_zonal["y"],
        ds_zonal["depth"],
        ds_zonal[v],

        levels=levels,

        extend="both",

        cmap=custom_div,

        zorder=1
    )


    ax.set_ylim(
        max_depth,
        split_depth
    )

    ax.set_xlim(
        -75,
        88
    )


    ax.set_yticks(
        deep_yticks
    )


    ax.tick_params(
        axis="y",

        labelsize=8.5,

        length=3,

        width=0.7
    )


    ax.set_xticks(
        xticks
    )


    if j == 2:

        ax.set_xticklabels(
            xticklabels,

            fontsize=10.5
        )

        ax.set_xlabel(
            "",

            fontsize=12,

            labelpad=4
        )

    else:

        ax.tick_params(
            axis="x",

            labelbottom=False
        )


cbar_grid = GridSpecFromSubplotSpec(
    3,
    1,

    subplot_spec=outer[
        0,
        2
    ],

    height_ratios=[
        0.06,
        0.88,
        0.06,
    ],

    hspace=0.0
)


cax = fig.add_subplot(
    cbar_grid[
        1,
        0
    ]
)


cbar = fig.colorbar(
    cf,

    cax=cax,

    orientation="vertical",

    format=FormatStrFormatter(
        "%.2f"
    )
)


cbar.set_label(
    r"[kg m$^{-3}$]",

    fontsize=10.0,

    labelpad=5
)


cbar.ax.tick_params(
    labelsize=8.2,

    length=2.4,

    width=0.7
)
for pair in density_axes:
    for ax in pair:
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
fig.canvas.draw()


left_all_axes = [
    ax
    for pair in density_axes
    for ax in pair
]


left_x0 = min(
    ax.get_position().x0
    for ax in left_all_axes
)

left_y0 = min(
    ax.get_position().y0
    for ax in left_all_axes
)

left_y1 = max(
    ax.get_position().y1
    for ax in left_all_axes
)


fig.text(
    left_x0 - 0.1,

    0.5
    * (
        left_y0
        + left_y1
    ),

    "Depth [m]",

    rotation=90,

    ha="center",

    va="center",

    fontsize=10.8
)


plt.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.02)
plt.show()
