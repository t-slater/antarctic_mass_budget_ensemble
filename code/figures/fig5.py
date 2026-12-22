#!/usr/bin/env python3
"""Figure 5: ensemble-mean mass budget components for Antarctica, 2005–2023.

Panels: (a) specific mass balance, (b) SMB and (c) discharge per glacier basin,
and the difference from IMBIE (d) altimetry and (e) gravimetry per subregion.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, Normalize
from matplotlib.patches import Polygon as MplPolygon

from amb import constants as C
from amb import imbie as amb_imbie
from amb import paths
from amb import style as tc_style
from amb.ensemble import Data, build_member
from amb.util import normalize_basin_name as _norm_name

SMB_SOURCES = list(C.SMB_SOURCES)
BEDS = list(C.ENSEMBLE_THICKNESS_SOURCES) + ["rignot"]
Y0, Y1 = C.Y0, C.Y1

COAST_SHP = str(paths.COAST_SHP)
GL_SHP = str(paths.GL_SHP)
GLACIER_SHP = str(paths.GLACIER_SHP)
REGIONAL_SHP = str(paths.REGIONAL_SHP)

comma_fmt = tc_style.int_fmt


def _name_col(gdf) -> str:
    for c in ("name", "NAME", "basin_name"):
        if c in gdf.columns:
            return c
    raise ValueError("No name column in shapefile")


def _polygon_parts(geom, drop_small_for: str | None = None):
    if geom is None or geom.is_empty:
        return []
    parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    if drop_small_for == "Hp-I" and len(parts) > 1:
        polys = [p for p in parts if hasattr(p, "exterior")]
        if polys:
            parts = [max(polys, key=lambda p: float(p.area))]
    return [p for p in parts if hasattr(p, "exterior")]


def _draw_base(ax, coast_xy, gl_geoms, *, coast_lw=0.5, gl_lw=0.2):
    ax.fill(
        coast_xy[:, 0],
        coast_xy[:, 1],
        color="lightgray",
        alpha=0.5,
        linewidth=coast_lw,
        rasterized=True,
        zorder=0,
    )
    for geom in gl_geoms:
        for g in _polygon_parts(geom):
            gx, gy = g.exterior.xy
            ax.fill(
                gx,
                gy,
                color="darkgray",
                alpha=0.5,
                linewidth=gl_lw,
                rasterized=True,
                zorder=1,
            )


def _choropleth(
    ax,
    gdf,
    name_col,
    value_by_name: dict[str, float],
    cmap,
    norm,
    *,
    edge_lw=0.05,
    regional_gdf=None,
    regional_name_col=None,
    regional_lw=0.45,
    label_subs: dict[str, tuple[float, float]] | None = None,
    label_fs=7.0,
):
    """Colour polygons by value_by_name (keys match shapefile names or IMBIE subs)."""
    patches, vals, plotted = [], [], []
    value_norm = {_norm_name(k): float(v) for k, v in value_by_name.items() if np.isfinite(v)}
    for _, row in gdf.iterrows():
        nm = str(row.get(name_col, "")).strip()
        if not nm:
            continue
        v = value_by_name.get(nm)
        if v is None or not np.isfinite(v):
            v = value_norm.get(_norm_name(nm))
        if v is None or not np.isfinite(v):
            continue
        geom = row.geometry
        parts = _polygon_parts(geom, drop_small_for=nm)
        if not parts:
            continue
        plotted.append((nm, geom))
        for g in parts:
            xy = np.asarray(list(g.exterior.coords), dtype=float)
            if xy.ndim != 2 or xy.shape[0] < 3:
                continue
            patches.append(MplPolygon(xy, closed=True))
            vals.append(float(v))
    if not patches:
        return None
    pc = PatchCollection(
        patches,
        cmap=cmap,
        norm=norm,
        edgecolor="none",
        linewidths=0.2,
        zorder=2,
        rasterized=True,
    )
    pc.set_array(np.asarray(vals, dtype=float))
    ax.add_collection(pc)
    for nm, geom in plotted:
        for g in _polygon_parts(geom, drop_small_for=nm):
            bx, by = g.exterior.xy
            ax.plot(bx, by, color="k", linewidth=edge_lw, rasterized=True, zorder=3)
    if regional_gdf is not None and regional_name_col is not None:
        # Thick IMBIE regional outlines (all regions with ensemble MB).
        for _, row in regional_gdf.iterrows():
            nm = str(row.get(regional_name_col, "")).strip()
            if label_subs is not None and nm not in label_subs:
                continue
            for g in _polygon_parts(row.geometry, drop_small_for=nm):
                ux, uy = g.exterior.xy
                ax.plot(ux, uy, color="k", linewidth=regional_lw, rasterized=True, zorder=4)
    if label_subs:
        for sub, (sx, sy) in label_subs.items():
            ax.text(
                float(sx),
                float(sy),
                sub,
                fontsize=label_fs,
                ha="center",
                va="center",
                color="k",
                zorder=20,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.75,
                    boxstyle="round,pad=0.10",
                ),
            )
    return pc


# Horizontal colorbars centred under each map.
_CB_W_FRAC = 0.62  # of parent axes width
_CB_H_AX = 0.030  # axes-fraction height
_CB_GAP_AX = 0.012  # axes-fraction gap below axes (map hugs box via adjustable=box)
_CB_LABEL_FS, _CB_TICK_FS = 11, 10


def _add_cbar(
    fig, ax, mappable, label, *, extend="max", fmt=comma_fmt, y0=None, ticks=None
):
    """Horizontal colorbar centred just below the map.

    y0 is the colorbar bottom in axes fraction. Default sits just outside the
    axes; pass a small positive y0 to park it in empty padding under the map
    (needed for the tall left panel's square data limits).
    """
    x0 = (1.0 - _CB_W_FRAC) / 2.0
    if y0 is None:
        y0 = -_CB_GAP_AX - _CB_H_AX
    cax = ax.inset_axes([x0, y0, _CB_W_FRAC, _CB_H_AX])
    clb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend)
    if ticks is not None:
        clb.set_ticks(ticks)
    if fmt is not None:
        clb.ax.xaxis.set_major_formatter(fmt)
    clb.set_label(label, fontsize=_CB_LABEL_FS, labelpad=4)
    clb.ax.tick_params(labelsize=_CB_TICK_FS)
    return clb


def _panel_letter(ax, letter: str):
    ax.text(
        0.02,
        0.98,
        tc_style.panel_label(letter),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        zorder=30,
    )


# Ensemble means per glacier basin and IMBIE subregion.
print(f"Loading structured ensemble ({Y0}–{Y1})...")
data = Data(paths.REPO_ROOT, SMB_SOURCES)
members = [build_member(data, bed, smb) for smb in SMB_SOURCES for bed in BEDS]
print(f"  {len(members)} members")

# Period-mean Gt/yr per basin per member → ensemble mean
glacier_period = {v: {} for v in ("mb", "d", "smb")}  # var -> basin -> list
for m in members:
    for v in ("mb", "d", "smb"):
        for b, series in m["basins"][v].items():
            x = np.asarray(series, dtype=float)
            mu = float(np.nanmean(x))
            if not np.isfinite(mu):
                continue
            glacier_period[v].setdefault(b, []).append(mu)

mean_gt = {
    v: {b: float(np.mean(vals)) for b, vals in glacier_period[v].items() if vals}
    for v in ("mb", "d", "smb")
}

# IMBIE subregion MB (Gt/yr): per-member sum of glaciers, then ensemble mean
sub_period: dict[str, list[float]] = {}
for m in members:
    sums: dict[str, float] = {}
    for b, series in m["basins"]["mb"].items():
        sub = data.subregion.get(b)
        if not sub:
            continue
        mu = float(np.nanmean(series))
        if not np.isfinite(mu):
            continue
        sums[sub] = sums.get(sub, 0.0) + mu
    for sub, s in sums.items():
        sub_period.setdefault(sub, []).append(s)
mean_mb_sub = {s: float(np.mean(v)) for s, v in sub_period.items() if v}

# IMBIE RA / GMB references
imbie_by_tech = amb_imbie.load_subregion_period_means(f"{Y0}-{Y1}", repo=paths.REPO_ROOT)
diff_ra: dict[str, float] = {}
diff_gmb: dict[str, float] = {}
for sub, mu in mean_mb_sub.items():
    col = f"IMBIE_{sub}"
    ra = imbie_by_tech.get("RA", {}).get(col)
    gmb = imbie_by_tech.get("GMB", {}).get(col)
    if ra is not None and np.isfinite(ra[0]):
        diff_ra[sub] = mu - float(ra[0])
    if gmb is not None and np.isfinite(gmb[0]):
        diff_gmb[sub] = mu - float(gmb[0])
print(
    f"  glaciers with MB/SMB/D: "
    f"{len(mean_gt['mb'])}/{len(mean_gt['smb'])}/{len(mean_gt['d'])}; "
    f"subs RA/GMB diffs: {len(diff_ra)}/{len(diff_gmb)}"
)

# Outlines.
coast_gdf = gpd.read_file(COAST_SHP)
gl_gdf = gpd.read_file(GL_SHP)
glacier_gdf = gpd.read_file(GLACIER_SHP)
regional_gdf = gpd.read_file(REGIONAL_SHP)
g_name = _name_col(glacier_gdf)
r_name = _name_col(regional_gdf)
coast_geom = coast_gdf.iloc[0].geometry
coast_xy = np.asarray(list(coast_geom.exterior.coords), dtype=float)

# Specific fluxes (kg/m²/yr) from glacier polygon areas
mean_gt_norm = {
    v: {_norm_name(b): float(val) for b, val in mean_gt[v].items()}
    for v in ("mb", "d", "smb")
}
spec = {v: {} for v in ("mb", "d", "smb")}
for _, row in glacier_gdf.iterrows():
    nm = str(row.get(g_name, "")).strip()
    if not nm:
        continue
    area = float(row.geometry.area) if row.geometry is not None else np.nan
    if not np.isfinite(area) or area <= 0:
        continue
    for v in ("mb", "d", "smb"):
        gt = mean_gt[v].get(nm, mean_gt_norm[v].get(_norm_name(nm)))
        if gt is None or not np.isfinite(gt):
            continue
        spec[v][nm] = float(gt) * 1e12 / area

# Regional centroids for labels (MB panel)
label_subs: dict[str, tuple[float, float]] = {}
for _, row in regional_gdf.iterrows():
    nm = str(row.get(r_name, "")).strip()
    if nm not in mean_mb_sub:
        continue
    geom = row.geometry
    parts = _polygon_parts(geom, drop_small_for=nm)
    if not parts:
        continue
    # centroid of largest part
    g = max(parts, key=lambda p: float(p.area))
    c = g.centroid
    label_subs[nm] = (float(c.x), float(c.y))

# Shared map extent from coast
xmin, xmax = float(np.min(coast_xy[:, 0])), float(np.max(coast_xy[:, 0]))
ymin, ymax = float(np.min(coast_xy[:, 1])), float(np.max(coast_xy[:, 1]))
cx = 0.5 * (xmin + xmax)
cy = 0.5 * (ymin + ymax)
half = 0.5 * max(xmax - xmin, ymax - ymin) * 1.05


def _finish_ax(ax, *, box_aspect: float | None = None, anchor: str | None = None):
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    # Tall left column: force a square axes box so the colorbar sits under the
    # map, not under unused vertical space in the 2-row gridspec cell.
    if box_aspect is not None:
        ax.set_box_aspect(box_aspect)
    if anchor is not None:
        ax.set_anchor(anchor)
    ax.axis("off")


# Draw the maps.
fig = plt.figure(figsize=(11.2, 6.4))
# Room under each row for colorbars; keep inter-panel gaps tight.
gs = fig.add_gridspec(
    2,
    3,
    width_ratios=[2.0, 1.0, 1.0],
    left=0.01,
    right=0.99,
    top=0.995,
    bottom=0.08,
    wspace=0.02,
    hspace=0.22,
)
ax_mb = fig.add_subplot(gs[:, 0])
ax_smb = fig.add_subplot(gs[0, 1])
ax_ra = fig.add_subplot(gs[0, 2])
ax_d = fig.add_subplot(gs[1, 1])
ax_gmb = fig.add_subplot(gs[1, 2])

gl_geoms = list(gl_gdf.geometry)

# --- (a) specific mass balance ---
_draw_base(ax_mb, coast_xy, gl_geoms)
norm_mb = Normalize(-500, 500)
pc_mb = _choropleth(
    ax_mb,
    glacier_gdf,
    g_name,
    spec["mb"],
    plt.cm.RdBu,
    norm_mb,
    edge_lw=0.05,
    regional_gdf=regional_gdf,
    regional_name_col=r_name,
    label_subs=label_subs,
    label_fs=6.5,
)
_finish_ax(ax_mb, box_aspect=1.0, anchor="N")
if pc_mb is not None:
    # Sit in the ~10% empty pad below the coast inside the square axes.
    _add_cbar(
        fig,
        ax_mb,
        pc_mb,
        r"Specific mass balance (kg m$^{-2}$ yr$^{-1}$)",
        extend="both",
        y0=0.018,
        ticks=np.arange(-500, 501, 250, dtype=float),
    )
_panel_letter(ax_mb, "a")

# --- (b) specific SMB ---
_draw_base(ax_smb, coast_xy, gl_geoms, coast_lw=0.3, gl_lw=0.12)
norm_smb = Normalize(0, 1000)
pc_smb = _choropleth(
    ax_smb,
    glacier_gdf,
    g_name,
    spec["smb"],
    plt.cm.GnBu,
    norm_smb,
    edge_lw=0.02,
    regional_gdf=regional_gdf,
    regional_name_col=r_name,
    regional_lw=0.25,
    label_subs=None,
)
_finish_ax(ax_smb)
if pc_smb is not None:
    _add_cbar(
        fig,
        ax_smb,
        pc_smb,
        "Specific surface mass balance\n(kg m$^{-2}$ yr$^{-1}$)",
        extend="max",
    )
_panel_letter(ax_smb, "b")

# --- (d) mass budget minus altimetry (top right) ---
_draw_base(ax_ra, coast_xy, gl_geoms, coast_lw=0.3, gl_lw=0.12)
# Shared discrete PuOr: ±50 Gt/yr in 5 Gt/yr bins (same norm/cmap for d and e).
diff_bounds = np.arange(-50, 55, 5, dtype=float)
n_diff = len(diff_bounds) - 1
cmap_diff = plt.colormaps["PuOr"].resampled(n_diff)
norm_diff = BoundaryNorm(diff_bounds, ncolors=n_diff, clip=False)
diff_cbar_ticks = np.arange(-50, 55, 25, dtype=float)
pc_ra = _choropleth(
    ax_ra,
    regional_gdf,
    r_name,
    diff_ra,
    cmap_diff,
    norm_diff,
    edge_lw=0.25,
    label_subs=None,
)
_finish_ax(ax_ra)
if pc_ra is not None:
    _add_cbar(
        fig,
        ax_ra,
        pc_ra,
        "Mass budget − altimetry\n(Gt yr$^{-1}$)",
        extend="both",
        ticks=diff_cbar_ticks,
    )
_panel_letter(ax_ra, "d")

# --- (c) specific discharge (bottom left of the 2 × 2 block) ---
_draw_base(ax_d, coast_xy, gl_geoms, coast_lw=0.3, gl_lw=0.12)
norm_d = Normalize(0, 1000)
pc_d = _choropleth(
    ax_d,
    glacier_gdf,
    g_name,
    spec["d"],
    plt.cm.OrRd,
    norm_d,
    edge_lw=0.02,
    regional_gdf=regional_gdf,
    regional_name_col=r_name,
    regional_lw=0.25,
    label_subs=None,
)
_finish_ax(ax_d)
if pc_d is not None:
    _add_cbar(
        fig,
        ax_d,
        pc_d,
        "Specific discharge\n(kg m$^{-2}$ yr$^{-1}$)",
        extend="max",
    )
_panel_letter(ax_d, "c")

# --- (e) mass budget minus gravimetry ---
_draw_base(ax_gmb, coast_xy, gl_geoms, coast_lw=0.3, gl_lw=0.12)
pc_gmb = _choropleth(
    ax_gmb,
    regional_gdf,
    r_name,
    diff_gmb,
    cmap_diff,
    norm_diff,
    edge_lw=0.25,
    label_subs=None,
)
_finish_ax(ax_gmb)
if pc_gmb is not None:
    _add_cbar(
        fig,
        ax_gmb,
        pc_gmb,
        "Mass budget − gravimetry\n(Gt yr$^{-1}$)",
        extend="both",
        ticks=diff_cbar_ticks,
    )
_panel_letter(ax_gmb, "e")

out_dir = paths.OUTPUTS
(out_dir / "png").mkdir(parents=True, exist_ok=True)
fig.savefig(
    out_dir / "png" / "fig5.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.08,
)
print(f"Wrote {out_dir}/png/fig5.png")
plt.close(fig)
