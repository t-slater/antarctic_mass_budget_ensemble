#!/usr/bin/env python3
"""Figure 2: sensitivity of regional mass balance to flux gate, ice thickness and climate model."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from amb import dotplot
from amb import paths
from amb import style as tc_style
from amb.dotplot import BEDS, BLOCK_HEIGHT, FIG_Y0, FIG_Y1, REGIONS, SMB_SOURCES
from amb.ensemble import Data, build_member

COL_REGIONS = ["WAIS", "EAIS", "APIS"]
# (row label, gate mode): two fixed gates, then the structured ensemble.
ROWS = [("FG1", "FG1"), ("GL", "GL"), ("Structured ensemble", "optimal")]
ROW_C_GAP = 0.09


def row_members(data: Data, gate_mode: str) -> tuple[list[dict], list[dict]]:
    members, meta = [], []
    for smb in SMB_SOURCES:
        for bed in BEDS:
            m = build_member(data, bed, smb, gate_mode=gate_mode)
            members.append(dotplot.clip_member_years(m, FIG_Y0, FIG_Y1))
            meta.append({"bed": bed, "smb": smb})
    return members, meta


def make_fig2() -> None:
    dotplot.IMBIE = dotplot.load_imbie_sheets(paths.REPO_ROOT)
    data = Data(paths.REPO_ROOT, list(SMB_SOURCES))

    fig, axes = plt.subplots(3, 3, figsize=(21.0 / 2.54, 14.5 / 2.54), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.14, right=0.86, top=0.94, bottom=0.08, wspace=0.30, hspace=0.05)
    # Extra space above the structured-ensemble row.
    for ax in axes[2]:
        p = ax.get_position()
        ax.set_position([p.x0, p.y0 - ROW_C_GAP, p.width, p.height])

    for i, (row_label, gate_mode) in enumerate(ROWS):
        members, meta = row_members(data, gate_mode)
        stats = {r: dotplot.period_stats(members, r) for r in REGIONS}

        for j, region in enumerate(COL_REGIONS):
            ax = axes[i, j]
            dotplot.setup_panel_ax(ax, y_min=-BLOCK_HEIGHT, y_max=0.02, xlabel=(i >= 1))
            if i == 1:
                ax.tick_params(axis="x", labelbottom=True)
            dotplot.draw_region_block(
                ax,
                region=region,
                y_top=0.0,
                member_vals=stats[region]["member_means"],
                member_formals=np.asarray([m["mb_u"][region] for m in members], dtype=float),
                member_beds=[m["bed"] for m in meta],
                member_smbs=[m["smb"] for m in meta],
                stats=stats[region],
                show_thickness_labels=(j == 0),
            )
            if i == 0:
                ax.set_title(dotplot.REGION_LABEL[region], fontsize=8, pad=6)

        pos = axes[i, 0].get_position()
        fig.text(
            0.025,
            pos.y1 + (0.01 if gate_mode == "optimal" else -0.015),
            f"{tc_style.panel_label('abc'[i])} {row_label}",
            fontsize=8,
            fontweight="bold" if gate_mode == "optimal" else "normal",
            ha="left",
            va="top",
            color="0.2",
        )

    dotplot.add_legend(axes[0, 2], loc="upper left", bbox_to_anchor=(1.04, 1.0), fontsize=7.0)

    path = paths.OUTPUTS / "png" / "fig2.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    make_fig2()
