#!/usr/bin/env python3
"""Figure A2: specific mass balance of each of the 16 ensemble members, 2005–2023."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

from amb import constants as C
from amb import paths
from amb import style as tc_style
from amb.ensemble import Data, build_member
from amb.util import normalize_basin_name

comma_fmt = tc_style.int_fmt

SMB_SOURCES = list(C.SMB_SOURCES)
BEDS = list(C.ENSEMBLE_THICKNESS_SOURCES) + ["rignot"]
COL_HEADERS = ["RACMO2.3p2", "RACMO2.4p1", "MARv3.14", "HIRHAM5"]
ROW_HEADERS = {
    "bedmap3": "Bedmap3",
    "bedmachine_v4": "BedMachine v4",
    "frankenbed": "BM+HF14",
    "rignot": "Rignot et al.",
}

# Coast, grounding line and glacier basins.
coast_gdf = gpd.read_file(paths.COAST_SHP)
cx, cy = coast_gdf.iloc[0].geometry.exterior.xy

gl_coords = gpd.read_file(paths.GL_SHP).geometry.iloc[0]

basins_gdf = gpd.read_file(paths.GLACIER_SHP)
name_col = next(c for c in ("name", "NAME", "basin_name") if c in basins_gdf.columns)
geom_by_name = {
    normalize_basin_name(str(row[name_col])): row.geometry
    for _, row in basins_gdf.iterrows()
    if row.geometry is not None and not row.geometry.is_empty
}

# Ensemble members with each basin on its chosen flux gate.
print("Loading structured-flux-gate ensemble members...")
data = Data(paths.REPO_ROOT, SMB_SOURCES)
members = {
    (bed, smb): build_member(data, bed, smb, gate_mode="optimal")
    for bed in BEDS
    for smb in SMB_SOURCES
}
print(f"Built {len(members)} members (beds={BEDS}, smbs={SMB_SOURCES})")

# One map per thickness product (rows) and SMB product (columns).
fig = plt.figure(figsize=(12, 12), tight_layout=True)
gs = plt.GridSpec(len(BEDS), len(SMB_SOURCES), figure=fig, hspace=0, wspace=0)
cmap_mb = plt.cm.RdBu
norm = plt.Normalize(-500, 500)

for i_bed, bed in enumerate(BEDS):
    for i_smb, smb in enumerate(SMB_SOURCES):
        m = members[(bed, smb)]
        # Period-mean MB per basin (Gt/yr) over available years.
        basins_mb_mean: dict[str, float] = {}
        for b, series in m["basins"]["mb"].items():
            val = float(np.nanmean(series))
            if np.isfinite(val):
                basins_mb_mean[b] = val
        ais_mb_mean = float(np.nanmean(m["mb"]["AIS"]))
        ais_mb_unc = float(m["mb_u"]["AIS"])

        ax = fig.add_subplot(gs[i_bed, i_smb])
        ax.fill(cx, cy, color="lightgray", linewidth=0.5, rasterized=True)
        if gl_coords is not None:
            for geom in gl_coords.geoms if hasattr(gl_coords, "geoms") else [gl_coords]:
                if geom is None or geom.is_empty or not hasattr(geom, "exterior"):
                    continue
                gx, gy = geom.exterior.xy
                ax.fill(gx, gy, color="darkgray", linewidth=0.5, rasterized=True)
        ax.set_aspect("equal")

        patches = []
        outlines = []
        for b, mb_gt in basins_mb_mean.items():
            geom = geom_by_name.get(normalize_basin_name(b))
            if geom is None:
                continue
            basin_area = float(geom.area)
            if not np.isfinite(basin_area) or basin_area <= 0:
                continue
            color = cmap_mb(norm(mb_gt * 1e12 / basin_area))
            geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for g in geoms:
                if not hasattr(g, "exterior"):
                    continue
                xy = np.asarray(g.exterior.coords, dtype=float)
                if xy.ndim != 2 or xy.shape[0] < 3:
                    continue
                patches.append(Polygon(xy, color=color))
                outlines.append(xy)

        ax.add_collection(
            PatchCollection(
                patches,
                match_original=True,
                edgecolor="none",
                linewidths=1.0,
                zorder=2,
                rasterized=True,
            )
        )
        for xy in outlines:
            ax.plot(xy[:, 0], xy[:, 1], color="k", linewidth=0.01, rasterized=True)

        sm = plt.cm.ScalarMappable(cmap=cmap_mb, norm=norm)
        sm.set_array(np.array(list(basins_mb_mean.values()), dtype=float))
        ax.axis("off")

        if i_bed == 0 and i_smb == 0:
            cax = ax.inset_axes([0.1, -0.025, 0.35, 0.05])
            clb = plt.colorbar(
                sm,
                cax=cax,
                orientation="horizontal",
                extend="both",
                format=comma_fmt,
            )
            clb.ax.set_title(
                "Specific mass balance\n(kg m$^{-2}$ yr$^{-1}$)",
                position=(0.5, -5),
                fontsize=10,
            )

        if i_bed == 0:
            ax.set_title(COL_HEADERS[i_smb], pad=10, fontsize=10, fontweight="bold")

        if i_smb == 0:
            ax.text(
                0,
                0.5,
                ROW_HEADERS[bed],
                horizontalalignment="center",
                verticalalignment="center",
                transform=ax.transAxes,
                rotation=90,
                fontsize=10,
                fontweight="bold",
            )

        ax.text(
            0,
            2.55e6,
            f"Total = {tc_style.fmt_int(ais_mb_mean)} ± {tc_style.fmt_int(ais_mb_unc)} Gt yr$^{{-1}}$",
            ha="center",
            va="center",
            fontsize=8,
        )
        print(
            f"  {ROW_HEADERS[bed]} / {COL_HEADERS[i_smb]}: "
            f"{ais_mb_mean:.0f} ± {ais_mb_unc:.0f} Gt/yr "
            f"({len(basins_mb_mean)} basins)"
        )

out_dir = paths.OUTPUTS
(out_dir / "png").mkdir(parents=True, exist_ok=True)
plt.savefig(
    out_dir / "png" / "figA2.png",
    dpi=300,
    bbox_inches="tight",
)
print(f"Wrote {out_dir}/png/figA2.png")
fig.clf()
plt.close(fig)
