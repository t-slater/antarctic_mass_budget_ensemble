"""E-Ep SMB spread map drawn as Fig. 6 panel g.

Standard deviation of 2005–2017 mean SMB across RACMO2.4p1, RACMO2.3p2, MARv3.14
and HIRHAM5, masked to E-Ep. The four fields were regridded onto the RACMO2.4p1
grid and stored in ``data/caches/rcm_smb_2005_2017.npz``.
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from . import paths
from . import style as tc_style
from .proj import ps2ll

COLOR_FLOATING = "lightgray"
COLOR_GROUNDED = "darkgray"
SMB_CACHE = paths.CACHES / "rcm_smb_2005_2017.npz"
RCM_KEYS = ("racmo24", "racmo23", "mar", "hirham")
CMAP_SD = plt.cm.viridis
NORM_SD = Normalize(vmin=0.0, vmax=150.0)
INSET_SIZE_IN = 0.65
REGION = "E-Ep"


def _fill_geom(ax, geom, **kw) -> None:
    for part in getattr(geom, "geoms", [geom]):
        if hasattr(part, "exterior"):
            ax.fill(*part.exterior.xy, **kw)


def _outline_geom(ax, geom, **kw) -> None:
    for part in getattr(geom, "geoms", [geom]):
        if hasattr(part, "exterior"):
            ax.plot(*part.exterior.xy, **kw)


def _style_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linewidth(0.7)


def _view_box_map_coords(ax, a: float | None) -> np.ndarray:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    if a is None:
        return corners
    c, s = np.cos(-a), np.sin(-a)
    mx = corners[:, 0] * c - corners[:, 1] * s
    my = corners[:, 0] * s + corners[:, 1] * c
    return np.column_stack([mx, my])


def _add_locator(ax, coast, a: float | None = None, size_in: float = INSET_SIZE_IN) -> None:
    loc = inset_axes(
        ax, width=size_in, height=size_in, loc="upper left", borderpad=0.30,
        axes_kwargs=dict(facecolor="none"),
    )
    loc.set_axis_off()
    loc.patch.set_visible(False)
    for spine in loc.spines.values():
        spine.set_visible(False)
    _fill_geom(loc, coast, color="k", lw=0, zorder=0)
    extent_xy = _view_box_map_coords(ax, a)
    poly = np.vstack([extent_xy, extent_xy[0]])
    loc.plot(poly[:, 0], poly[:, 1], color="#c0392b", lw=0.9, zorder=1, solid_capstyle="butt")
    R = 2.7e6
    loc.set_xlim(-R, R)
    loc.set_ylim(-R, R)
    loc.set_aspect("equal", adjustable="box")


def _region_geom(name: str):
    reg = gpd.read_file(paths.REGIONAL_SHP)
    return reg.loc[reg["name"] == name, "geometry"].unary_union


def _true_cell_areas_m2(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    gx0 = np.gradient(xx, axis=0)
    gy0 = np.gradient(yy, axis=0)
    gx1 = np.gradient(xx, axis=1)
    gy1 = np.gradient(yy, axis=1)
    map_area = np.abs(gx0 * gy1 - gy0 * gx1)
    lat, _lon = ps2ll(xx, yy)
    phi = np.radians(np.abs(lat))
    phi_c = np.radians(71.0)
    k = (1.0 + np.sin(phi_c)) / (1.0 + np.sin(phi))
    k = np.where(np.isfinite(k) & (k > 0), k, np.nan)
    return map_area / np.square(k)


def _points_in_geom(xx: np.ndarray, yy: np.ndarray, geom) -> np.ndarray:
    parts = list(getattr(geom, "geoms", [geom]))
    mask = np.zeros(xx.shape, dtype=bool)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    for part in parts:
        if not hasattr(part, "exterior"):
            continue
        path = MplPath(np.asarray(part.exterior.coords))
        mask |= path.contains_points(pts).reshape(xx.shape)
    return mask


def _basin_integrals_gt(xx, yy, stack, basin) -> np.ndarray:
    inside = _points_in_geom(xx, yy, basin)
    ok = inside & np.isfinite(stack).all(axis=0)
    area = _true_cell_areas_m2(xx, yy)
    return np.array([np.nansum(f[ok] * area[ok]) * 1e-12 for f in stack])


def draw_eep_smb_sd(ax, inset_size_in: float = INSET_SIZE_IN) -> plt.cm.ScalarMappable:
    """Draw the E-Ep RCM SMB standard deviation map into ``ax`` (axes position must be final)."""
    if not SMB_CACHE.is_file():
        raise FileNotFoundError(SMB_CACHE)

    coast = gpd.read_file(paths.COAST_SHP).geometry.iloc[0]
    grounded = gpd.read_file(paths.GL_SHP).geometry.iloc[0]
    eep = _region_geom(REGION)

    smb = np.load(SMB_CACHE)
    xx, yy = smb["x"], smb["y"]
    stack = np.stack([smb[k] for k in RCM_KEYS])
    sd = np.std(stack, axis=0, ddof=1)
    totals = _basin_integrals_gt(xx, yy, stack, eep)
    print("E-Ep integrated SMB (Gt/yr): "
          + ", ".join(f"{k} {v:.1f}" for k, v in zip(RCM_KEYS, totals))
          + f"; SD {np.std(totals, ddof=1):.1f}")

    fig = ax.figure
    rx0, ry0, rx1, ry1 = eep.bounds
    cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    pad = 0.06
    rw, rh = (rx1 - rx0) * (1.0 + 2 * pad), (ry1 - ry0) * (1.0 + 2 * pad)
    fig.canvas.draw()
    fw, fh = fig.get_size_inches()
    pa = ax.get_position()
    aspect = (pa.width * fw) / (pa.height * fh)
    if rw / rh < aspect:
        rw = rh * aspect
    else:
        rh = rw / aspect
    x0, y0 = cx - 0.5 * rw, cy - 0.5 * rh
    x1, y1 = cx + 0.5 * rw, cy + 0.5 * rh

    ax.set_facecolor("white")
    _fill_geom(ax, coast, color=COLOR_FLOATING, lw=0, zorder=0)
    _fill_geom(ax, grounded, color=COLOR_GROUNDED, lw=0, zorder=0.5)
    inside = _points_in_geom(xx, yy, eep)
    sd_masked = np.where(inside, sd, np.nan)
    print(f"E-Ep SD percentiles 50/90/99: {np.nanpercentile(sd_masked, [50, 90, 99]).round(0)}")
    ax.pcolormesh(
        xx, yy, sd_masked, cmap=CMAP_SD, norm=NORM_SD,
        shading="auto", rasterized=True, zorder=1,
    )
    _outline_geom(ax, eep, color="0.15", lw=0.9, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="datalim")
    _style_axes(ax)
    ax.apply_aspect()
    _add_locator(ax, coast, size_in=inset_size_in)
    return plt.cm.ScalarMappable(norm=NORM_SD, cmap=CMAP_SD)


SD_LABEL = f"SMB standard deviation across RCMs ({tc_style.KG_M2_YR})"
