"""Reproduce baseline Figure 2 from existing local DCOM fields.

Run from the project root; see README.md before running.
"""
from pathlib import Path

period = '1992-2014'
start_year, end_year = 1992, 2014

# Import modules
import xarray as xr
import numpy as np
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker

import matplotlib.patheffects as pe
from matplotlib.lines import Line2D


with xr.open_dataset('outputs/global/normalized/figure2_composite.nc') as dataset:
    Dcom_composite = dataset.load()
with xr.open_dataset('outputs/global/normalized/figure2_zonal_cm.nc') as dataset:
    zonal_data = dataset.load()

# PROJECTIONS

PROJ_IN = ccrs.PlateCarree()

PROJ_OUT = ccrs.PlateCarree(
    central_longitude=200
)

# COLORS

upper_color = plt.cm.Reds(0.6)
lower_color = plt.cm.Blues(0.6)

haline_color = "#00A6A6"
thermal_color = "#8E3B8F"

residual_color = "0.75"

custom_div = mcolors.LinearSegmentedColormap.from_list(
    "blue_white_red",
    [
        lower_color,
        "white",
        upper_color,
    ],
    N=256
)

# COMMON LATITUDE RANGE

LAT_MIN = -78
LAT_MAX = 90

common_lat_ticks = [
    -60,
    -30,
    0,
    30,
    60,
]

# MAP HELPER

def plot_clim(
    ax,
    clim,
    title,
    *,
    vmin,
    vmax,
    cmap,
    extend="neither",
    projin=PROJ_IN,
    add_land=True,
    left_labels=False,
    bottom_labels=False,
    nlevels=11
):
    """
    Filled contours + thin contour lines.
    NaNs are left white, land is gray.
    """

    ax.set_rasterization_zorder(
        150
    )

    lont = clim.x.data
    latt = clim.y.data

    lon2d, lat2d = np.meshgrid(
        lont,
        latt
    )

    data = np.ma.masked_invalid(
        clim.values
    )

    try:

        cmap = cmap.copy()

    except AttributeError:

        pass

    cmap.set_bad(
        "white"
    )

    levels = np.linspace(
        vmin,
        vmax,
        nlevels
    )

    cntr = ax.contourf(
        lon2d,
        lat2d,
        data,

        levels=levels,

        cmap=cmap,

        vmin=vmin,
        vmax=vmax,

        transform=projin,

        extend=extend,

        zorder=1
    )

    # Thin contour lines

    ax.contour(
        lon2d,
        lat2d,
        data,

        levels=levels,

        colors="0.15",

        linewidths=0.18,

        transform=projin,

        zorder=2
    )

    # Land

    if add_land:

        land = cfeature.NaturalEarthFeature(
            "physical",
            "land",
            "50m",

            facecolor="lightgray",
            edgecolor="face"
        )

        ax.add_feature(
            land,
            zorder=100
        )

        ax.add_feature(
            cfeature.COASTLINE.with_scale(
                "50m"
            ),

            linewidth=0.45,

            edgecolor="black",

            zorder=101
        )

    # Common latitude extent

    ax.set_extent(
        [
            -180,
            180,
            LAT_MIN,
            LAT_MAX,
        ],

        crs=PROJ_IN
    )

    # Grid lines

    gl = ax.gridlines(
        draw_labels=(
            left_labels
            or bottom_labels
        ),

        color="k",

        alpha=0.12,

        linewidth=0.45,

        x_inline=False,
        y_inline=False
    )

    gl.top_labels = False
    gl.right_labels = False

    gl.left_labels = left_labels
    gl.bottom_labels = bottom_labels

    gl.ylocator = mticker.FixedLocator(
        common_lat_ticks
    )

    gl.xlabel_style = {
        "size": 10,
        "color": "k",
    }

    gl.ylabel_style = {
        "size": 10,
        "color": "k",
    }

    # Panel label

    ax.text(
        0.025,
        0.965,

        title,

        transform=ax.transAxes,

        ha="left",
        va="top",

        fontsize=15,

        bbox=dict(
            facecolor="white",
            edgecolor="none",

            alpha=0.75,

            boxstyle="round,pad=0.20"
        ),

        zorder=200
    )

    return cntr

# BASIN MASKS

# FLIPPED ZONAL TRACK

def plot_composite_zonal_track_flipped(
    ax,
    basin_name,
    curves,
    *,
    haline_color,
    thermal_color,
    residual_color,
    xlim,
    xticks,
    xaxis_side="bottom",
    lat_min=None,
    lat_max=None,
):
    """
    x = Delta DCOM
    y = latitude
    """

    lat = (
        curves[
            "Dcom"
        ]
        .y
        .values
    )

    keep = np.isfinite(
        lat
    )

    if lat_min is not None:

        keep = (
            keep
            &
            (
                lat
                >= lat_min
            )
        )

    if lat_max is not None:

        keep = (
            keep
            &
            (
                lat
                <= lat_max
            )
        )

    lat_plot = lat[keep]

    total = (
        curves["Dcom"]
        .values[keep]
    )

    haline = (
        curves["Dcom_s"]
        .values[keep]
    )

    thermal = (
        curves["Dcom_t"]
        .values[keep]
    )

    # RESIDUAL

    residual = (
        total
        - haline
        - thermal
    )

    # ZERO LINE

    ax.axvline(
        0,

        color="k",

        linewidth=0.9,

        alpha=0.70,

        zorder=1
    )

    # Total DCOM: dominant solid black line
    ax.plot(
        total, lat_plot,
        color="black",
        linestyle="-",
        linewidth=2.2,
        alpha=0.95,
        zorder=7,
        solid_capstyle="round",
        label=r"$\Delta D_{COM}$"
    )

    # Salinity: subtle continuous underlay for uninterrupted tracing
    ax.plot(
        haline, lat_plot,
        color=haline_color,
        linestyle="-",
        linewidth=2,
        alpha=0.3,
        zorder=5,
    )

    # Salinity: longer dashes
    ax.plot(
        haline, lat_plot,
        color=haline_color,
        linestyle=(0, (3, 2.5)),
        linewidth=2.2,
        alpha=0.95,
        zorder=6,
        dash_capstyle="round",
        label=r"$\Delta D_{COM,S}$"
    )

    # Temperature: subtle continuous underlay for uninterrupted tracing
    ax.plot(
        thermal, lat_plot,
        color=thermal_color,
        linestyle="-",
        linewidth=1.0,
        alpha=0.30,
        zorder=4,
    )

    # Temperature: shorter dashes
    ax.plot(
        thermal, lat_plot,
        color=thermal_color,
        linestyle=(0, (3, 2.5)),
        linewidth=2.2,
        alpha=0.95,
        zorder=5,
        dash_capstyle="round",
        label=r"$\Delta D_{COM,\Theta}$"
    )

    # Residual: subtle fine dashes
    ax.plot(
        residual, lat_plot,
        color=residual_color,
        linestyle='-',
        linewidth=1.5,
        alpha=0.75,
        zorder=3,
        label=r"Residual"
    )

    # LIMITS

    ax.set_xlim(
        xlim[0],
        xlim[1]
    )

    ax.set_xticks(
        xticks
    )

    ax.set_ylim(
        LAT_MIN,
        LAT_MAX
    )

    # REMOVE ALL Y-AXIS CONTENT FROM INNER TRACKS

    ax.set_yticks([])

    ax.tick_params(
        axis="y",

        left=False,
        right=False,

        labelleft=False,
        labelright=False
    )

    ax.grid(
        False
    )

    # X TICK STYLE

    ax.tick_params(
        axis="x",

        which="both",

        direction="out",

        length=3.0,

        width=0.8,

        labelsize=12
    )

    # ALTERNATING X AXES

    if xaxis_side == "top":

        ax.xaxis.set_label_position(
            "top"
        )

        ax.xaxis.tick_top()

        ax.tick_params(
            axis="x",

            top=True,
            labeltop=True,

            bottom=False,
            labelbottom=False
        )

        ax.spines["top"].set_visible(
            True
        )

        ax.spines["bottom"].set_visible(
            False
        )

    else:

        ax.xaxis.set_label_position(
            "bottom"
        )

        ax.xaxis.tick_bottom()

        ax.tick_params(
            axis="x",

            bottom=True,
            labelbottom=True,

            top=False,
            labeltop=False
        )

        ax.spines["bottom"].set_visible(
            True
        )

        ax.spines["top"].set_visible(
            False
        )

    # BASIN + UNIT LABEL

    ax.set_xlabel(
        f"{basin_name} [cm]",

        fontsize=12,

        fontweight="bold",

        labelpad=5
    )

    # NO INNER VERTICAL BOXES

    ax.spines["left"].set_visible(
        False
    )

    ax.spines["right"].set_visible(
        False
    )

    ax.set_facecolor(
        "none"
    )

    ax.set_xlim(
        xlim[0],
        xlim[1]
    )

# COMPOSITE FIELDS

vars_to_plot = [
    "Dcom",
    "Dcom_s",
    "Dcom_t",
]

diff_fields_cm = {

    var:
        Dcom_composite[
            var
        ]
        * 100.0

    for var
    in vars_to_plot
}

diff_total_cm = (
    diff_fields_cm[
        "Dcom"
    ]
)

basin_order = ['Global', 'Indo-Pacific', 'Atlantic']
zonal_composite_cm = {
    basin: {var: zonal_data[var].sel(basin=basin, drop=True) for var in vars_to_plot}
    for basin in basin_order
}

# MAP COLOR LIMITS

vmax_abs = 12.0
color_centers = np.arange(-11, 12, 2)
map_colors = custom_div((color_centers + 12) / 24)
map_cmap = mcolors.ListedColormap(map_colors)
map_cmap.set_under(custom_div(0.0))
map_cmap.set_over(custom_div(1.0))

# ZONAL DCOM RANGE

zonal_xlim_cm = (
    -4.15,
    11.0
)

zonal_xticks_cm = [
    -4,
    0,
    4,
    8,
]

# COMPONENT LEGEND

component_legend = [
    Line2D(
        [0], [0],
        color="black",
        lw=2.2,
        ls="-",
        alpha=0.95,
        solid_capstyle="round",
        label=r"$D_{COM}$"
    ),

    Line2D(
        [0], [0],
        color=haline_color,
        lw=2.2,
        ls=(0, (3, 2.5)),
        alpha=0.95,
        dash_capstyle="round",
        path_effects=[
            pe.Stroke(
                linewidth=1.0,
                foreground=haline_color,
                alpha=0.30
            ),
            pe.Normal()
        ],
        label=r"$D_{COM,S}$"
    ),

    Line2D(
        [0], [0],
        color=thermal_color,
        lw=2.2,
        ls=(0, (3, 2.5)),
        alpha=0.95,
        dash_capstyle="round",
        path_effects=[
            pe.Stroke(
                linewidth=1.0,
                foreground=thermal_color,
                alpha=0.30
            ),
            pe.Normal()
        ],
        label=r"$D_{COM,\Theta}$"
    ),

    Line2D(
        [0], [0],
        color=residual_color,
        lw=1.5,
        ls='-',
        alpha=0.75,
        label="Residual"
    ),
]

REFERENCE_FIG_W = 14.0
REFERENCE_FIG_H = 5.7

fig = plt.figure(
    figsize=(
        REFERENCE_FIG_W,
        REFERENCE_FIG_H
    )
)

# PANEL A -- ORIGINAL POSITION FIRST

ax_map_abs = fig.add_axes(
    [
        0.055,
        0.17,
        0.545,
        0.72,
    ],

    projection=PROJ_OUT
)

cntr_abs = plot_clim(
    ax_map_abs,

    diff_total_cm,

    "(a)",

    vmin=-vmax_abs,
    vmax=vmax_abs,

    cmap=map_cmap,

    extend="both",

    left_labels=True,
    bottom_labels=True,

    nlevels=int(2 * vmax_abs / 2) + 1
)

ax_map_abs.set_title(
    r"High $-$ low stratified model group difference",

    fontsize=16,

    pad=8
)

# MEASURE ORIGINAL PANEL-B PHYSICAL SHAPE

fig.canvas.draw()

reference_map_pos = (
    ax_map_abs
    .get_position()
)

# original right-hand panel b.
reference_panel_gap = 0.040

reference_b_x0 = (
    reference_map_pos.x1
    + reference_panel_gap
)

reference_b_x1 = 0.982

reference_b_width = (
    reference_b_x1
    - reference_b_x0
)

reference_b_height = (
    reference_map_pos.height
)

# CRITICAL:
#
# Convert figure coordinates into actual inches
# before calculating the aspect ratio.
#
# This preserves the TRUE visible shape.

reference_b_width_inches = (
    reference_b_width
    * REFERENCE_FIG_W
)

reference_b_height_inches = (
    reference_b_height
    * REFERENCE_FIG_H
)

reference_b_physical_aspect = (
    reference_b_width_inches
    /
    reference_b_height_inches
)

# NOW RESIZE FIGURE FOR VERTICAL LAYOUT

NEW_FIG_W = 11.0
NEW_FIG_H = 13.5

fig.set_size_inches(
    NEW_FIG_W,
    NEW_FIG_H,
    forward=True
)

# MOVE PANEL A TO TOP

ax_map_abs.set_position(
    [
        0.10,
        0.645,
        0.80,
        0.285,
    ]
)

# Cartopy may slightly modify the actual position because of
# map aspect, therefore draw again and retrieve the REAL bbox.
fig.canvas.draw()

map_pos = (
    ax_map_abs
    .get_position()
)

# PANEL B NEW POSITION
#
# Same physical shape as old panel b.
#
# Width = actual map width.
#
# Height is then calculated from the ORIGINAL PHYSICAL
# aspect ratio.

b_x0 = (
    map_pos.x0
)

b_width = (
    map_pos.width
)

# Convert the new desired width into physical inches.

new_b_width_inches = (
    b_width
    * NEW_FIG_W
)

# Maintain EXACT original physical aspect.

new_b_height_inches = (
    new_b_width_inches
    /
    reference_b_physical_aspect
)

# Convert back into normalized coordinates of NEW figure.

b_height = (
    new_b_height_inches
    /
    NEW_FIG_H
) *0.85

# VERTICAL POSITION

panel_gap_vertical = 0.15

b_y0 = (
    map_pos.y0
    - panel_gap_vertical
    - b_height
)

# PANEL B OUTER BOX

ax_zonal_box_cm = fig.add_axes(
    [
        b_x0,
        b_y0,
        b_width,
        b_height,
    ]
)

ax_zonal_box_cm.set_xticks([])
ax_zonal_box_cm.set_yticks([])

ax_zonal_box_cm.set_facecolor(
    "none"
)

for spine in (
    ax_zonal_box_cm
    .spines
    .values()
):

    spine.set_visible(
        True
    )

    spine.set_linewidth(
        0.9
    )

# PANEL LABEL

ax_zonal_box_cm.text(
    0.012,
    0.97,

    "(b)",

    transform=ax_zonal_box_cm.transAxes,

    ha="left",
    va="top",

    fontsize=15,

    bbox=dict(
        facecolor="white",
        edgecolor="none",

        alpha=1.0,

        boxstyle="round,pad=0.20"
    ),

    zorder=100
)

# CONTINUOUS LATITUDE GUIDES

for lat_tick in common_lat_ticks:

    lat_fraction = (
        (
            lat_tick
            - LAT_MIN
        )
        /
        (
            LAT_MAX
            - LAT_MIN
        )
    )

    ax_zonal_box_cm.plot(
        [
            0,
            1
        ],

        [
            lat_fraction,
            lat_fraction
        ],

        transform=ax_zonal_box_cm.transAxes,

        color="k",

        alpha=0.08,

        linewidth=0.45,

        zorder=0,

        clip_on=True
    )

# LATITUDE LABELS
#
# Same locations / appearance as panel a.

for lat_tick in common_lat_ticks:

    lat_fraction = (
        (
            lat_tick
            - LAT_MIN
        )
        /
        (
            LAT_MAX
            - LAT_MIN
        )
    )

    if lat_tick < 0:

        lat_label = (
            rf"{abs(lat_tick)}$^\circ$S"
        )

    elif lat_tick > 0:

        lat_label = (
            rf"{lat_tick}$^\circ$N"
        )

    else:

        lat_label = (
            r"0$^\circ$"
        )

    ax_zonal_box_cm.text(
        -0.012,
        lat_fraction,

        lat_label,

        transform=ax_zonal_box_cm.transAxes,

        ha="right",
        va="center",

        fontsize=10,

        color="k",

        clip_on=False,

        zorder=20
    )

# INNER TRACK GEOMETRY
#

inner_left = 0.035
inner_right = 0.020

gap_global_ip = 0.020
gap_ip_atl = 0.032

usable_width = (
    1.0
    - inner_left
    - inner_right
    - gap_global_ip
    - gap_ip_atl
)

track_width = (
    usable_width
    / 3.0
)

x_global = (
    inner_left
)

x_ip = (
    x_global
    + track_width
    + gap_global_ip
)

x_atl = (
    x_ip
    + track_width
    + gap_ip_atl
)

track_x_positions = [
    x_global,
    x_ip,
    x_atl,
]

track_axes = []

for x_frac in track_x_positions:

    ax_track = fig.add_axes(
        [
            b_x0
            + x_frac
            * b_width,

            b_y0,

            track_width
            * b_width,

            b_height,
        ]
    )

    ax_track.set_zorder(
        3
    )

    track_axes.append(
        ax_track
    )

ax_global_cm, ax_ip_cm, ax_atl_cm = (
    track_axes
)

# GLOBAL

plot_composite_zonal_track_flipped(
    ax_global_cm,

    "Global",

    zonal_composite_cm[
        "Global"
    ],

    haline_color=haline_color,
    thermal_color=thermal_color,
    residual_color=residual_color,

    xlim=zonal_xlim_cm,
    xticks=zonal_xticks_cm,

    xaxis_side="bottom",

    lat_min=None,
    lat_max=None
)

# INDO-PACIFIC

plot_composite_zonal_track_flipped(
    ax_ip_cm,

    "Indo-Pacific",

    zonal_composite_cm[
        "Indo-Pacific"
    ],

    haline_color=haline_color,
    thermal_color=thermal_color,
    residual_color=residual_color,

    xlim=zonal_xlim_cm,
    xticks=zonal_xticks_cm,

    xaxis_side="top",

    lat_min=-30,
    lat_max=70
)

# ATLANTIC

plot_composite_zonal_track_flipped(
    ax_atl_cm,

    "Atlantic",

    zonal_composite_cm[
        "Atlantic"
    ],

    haline_color=haline_color,
    thermal_color=thermal_color,
    residual_color=residual_color,

    xlim=zonal_xlim_cm,
    xticks=zonal_xticks_cm,

    xaxis_side="bottom",

    lat_min=-30,
    lat_max=70
)

# X LIMITS
#

ax_global_cm.set_xlim(
    -5.5,
    11.0
)

ax_ip_cm.set_xlim(
    -4.15,
    11.0
)

ax_atl_cm.set_xlim(
    -4.15,
    11.0
)

# LEGEND
#

leg_components = ax_zonal_box_cm.legend(
    handles=component_legend,

    loc="lower center",

    bbox_to_anchor=(
        0.89,
        0.005
    ),

    fontsize=14,

    frameon=False,

    ncol=1,

    borderpad=0.3,

    handlelength=1.8,

    handletextpad=0.45,

    labelspacing=0.55,
)

ax_zonal_box_cm.add_artist(
    leg_components
)

# MAP COLORBAR
#
# SAME STYLE AS BEFORE

cbar_height = 0.013
cbar_pad = 0.04

cax_abs = fig.add_axes(
    [
        map_pos.x0,

        map_pos.y0
        - cbar_pad,

        map_pos.width,

        cbar_height,
    ]
)

cbar_abs = fig.colorbar(
    cntr_abs,

    cax=cax_abs,

    orientation="horizontal",
    extendrect=True,

    format="%.0f"
)

cbar_abs.set_label(
    "[cm]",

    fontsize=12
)

cbar_abs.set_ticks([-12, -8, -4, 0, 4, 8, 12])

# DRAWING ORDER

ax_zonal_box_cm.set_zorder(
    1
)

for ax in track_axes:

    ax.patch.set_alpha(
        0
    )

# SAVE / SHOW

figure_dir = Path('outputs/final_figures')
figure_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(figure_dir / 'figure2.pdf', dpi=300, bbox_inches="tight")

plt.show()
