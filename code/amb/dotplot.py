"""Dot-plot building blocks for Fig. 2: one lane per ice thickness product, one dot per member."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

from . import constants as C
from . import imbie as amb_imbie

SMB_SOURCES = list(C.SMB_SOURCES)
BEDS = list(C.ENSEMBLE_THICKNESS_SOURCES) + ["rignot"]
REGIONS = ["WAIS", "APIS", "EAIS"]
# Common overlap of the four SMB products (HIRHAM5 ends in 2017).
FIG_Y0, FIG_Y1 = 2005, 2017
REGION_LABEL = {
    "WAIS": "West Antarctica",
    "APIS": "Antarctic Peninsula",
    "EAIS": "East Antarctica",
}
BED_LABEL = {
    "bedmap3": "Bedmap3",
    "bedmachine_v4": "BedMachine v4",
    "frankenbed": "BM+HF14",
    "rignot": "Rignot et al., 2019",
}

# Okabe–Ito colourblind-friendly palette.
COLOR_ENSEMBLE = "#999999"
COLOR_RA = "#0072B2"
COLOR_GMB = "#E69F00"
SMB_COLOR = {
    "racmo2.3p2": "#56B4E9",
    "racmo2.4p1": "#CC79A7",
    "mar3.14": "#009E73",
    "hirham5": "#D55E00",
}
SMB_LABEL = {
    "racmo2.3p2": "RACMO2.3p2",
    "racmo2.4p1": "RACMO2.4p1",
    "mar3.14": "MARv3.14",
    "hirham5": "HIRHAM5",
}

# IMBIE altimetry (RA) and gravimetry (GMB) means per ice sheet; set by the caller.
IMBIE: dict[str, dict[str, tuple[float, float]]] = {}

XLIM = (-300.0, 300.0)
# Lane offsets below the top of a region block.
LANE_DY = {
    "header": -0.12,
    "gmb": -0.30,
    "ra": -0.42,
    "ensemble": -0.54,
    "bedmap3": -0.88,
    "bedmachine_v4": -1.32,
    "frankenbed": -1.76,
    "rignot": -2.20,
}
BLOCK_HEIGHT = 2.44
# Vertical offset between the four SMB members inside a thickness lane.
SMB_STAGGER = 0.085
MEMBER_MS = 3.2


def yearly_stats(series: list[np.ndarray], uncs: list[float]) -> dict:
    X = np.vstack(series)
    ens = np.nanmean(X, axis=0)
    mean = float(np.nanmean(ens))
    offsets = np.nanmean(X - ens[None, :], axis=1)
    member_means = mean + offsets
    spread = float(np.std(member_means, ddof=1))
    formal = float(np.sqrt(np.mean(np.square(uncs))))
    return {
        "mean": mean,
        "spread": spread,
        "formal": formal,
        "total": float(np.hypot(spread, formal)),
        "member_means": member_means,
        "annual": ens,
    }


def period_stats(members: list[dict], region: str) -> dict:
    return yearly_stats(
        [m["mb"][region] for m in members],
        [m["mb_u"][region] for m in members],
    )


def clip_member_years(member: dict, y0: int, y1: int) -> dict:
    """Slice a member's annual arrays (on the C.Y0–C.Y1 grid) down to y0–y1."""
    i0 = int(y0) - C.Y0
    i1 = int(y1) - C.Y0 + 1
    out = {k: v for k, v in member.items() if k not in {"mb", "d", "smb", "basins", "gl_d"}}
    out["basins"] = {}
    for v in ("mb", "d", "smb"):
        out[v] = {s: np.asarray(x)[i0:i1] for s, x in member[v].items()}
        out["basins"][v] = {
            b: np.asarray(x)[i0:i1] for b, x in member["basins"][v].items()
        }
    if "gl_d" in member:
        out["gl_d"] = np.asarray(member["gl_d"])[i0:i1]
    return out


def load_imbie_sheets(repo: Path, y0: int = FIG_Y0, y1: int = FIG_Y1):
    """IMBIE RA and GMB period means per ice sheet."""
    period = f"{y0}-{y1}"
    sheets = amb_imbie.load_sheet_period_means(period=period, repo=repo)
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for sheet in REGIONS:
        if sheet not in sheets:
            raise SystemExit(f"No IMBIE aggregates for {sheet} period {period}")
        out[sheet] = dict(sheets[sheet])
    return out


def _member_point(ax, *, mean: float, half: float, y: float, color) -> None:
    """Filled circle at the mean with thin whiskers spanning ±half."""
    ax.errorbar(
        mean, y, xerr=half, fmt="none", ecolor=color, elinewidth=0.65,
        capsize=0, zorder=4, clip_on=False,
    )
    ax.plot(
        mean, y, "o", markersize=MEMBER_MS, color=color, markeredgewidth=0,
        zorder=5, clip_on=False,
    )


def draw_region_block(
    ax,
    *,
    region: str,
    y_top: float,
    member_vals: np.ndarray,
    member_formals: np.ndarray,
    member_beds: list[str],
    member_smbs: list[str],
    stats: dict,
    show_thickness_labels: bool = True,
) -> None:
    """IMBIE GMB and RA, the ensemble mean, then one lane per thickness product."""
    mean = float(stats["mean"])
    total = float(stats["total"])
    y_ens = y_top + LANE_DY["ensemble"]
    y_ra = y_top + LANE_DY["ra"]
    y_gmb = y_top + LANE_DY["gmb"]
    bed_ys = [y_top + LANE_DY[b] for b in BEDS]
    y_band_lo = min(bed_ys) - 0.18
    y_band_hi = y_gmb + 0.08

    # Shaded band: ensemble mean ± total uncertainty.
    ax.add_patch(
        Rectangle(
            (mean - total, y_band_lo), 2.0 * total, y_band_hi - y_band_lo,
            facecolor=COLOR_ENSEMBLE, edgecolor="none", alpha=0.18, zorder=0, clip_on=True,
        )
    )

    gmb_m, gmb_u = IMBIE[region]["GMB"]
    ra_m, ra_u = IMBIE[region]["RA"]
    _member_point(ax, mean=gmb_m, half=gmb_u, y=y_gmb, color=COLOR_GMB)
    _member_point(ax, mean=ra_m, half=ra_u, y=y_ra, color=COLOR_RA)
    _member_point(ax, mean=mean, half=total, y=y_ens, color=COLOR_ENSEMBLE)

    ax.axhline(0.5 * (y_ens + bed_ys[0]), color="0.80", lw=0.5, zorder=1)
    for y_a, y_b in zip(bed_ys[:-1], bed_ys[1:]):
        ax.axhline(0.5 * (y_a + y_b), color="0.80", lw=0.5, zorder=1)

    smb_rank = {s: i for i, s in enumerate(SMB_SOURCES)}
    for bed, y_lane in zip(BEDS, bed_ys):
        for val, u_mem, m_bed, smb in zip(member_vals, member_formals, member_beds, member_smbs):
            if m_bed != bed:
                continue
            y = y_lane + (smb_rank[smb] - 1.5) * SMB_STAGGER
            _member_point(ax, mean=float(val), half=float(u_mem), y=y, color=SMB_COLOR[smb])
        if show_thickness_labels:
            ax.text(
                -0.015, y_lane, BED_LABEL[bed],
                transform=blended_transform_factory(ax.transAxes, ax.transData),
                fontsize=5.5, ha="right", va="center", color="0.30", zorder=6, clip_on=False,
            )


def add_legend(ax, *, loc: str, bbox_to_anchor: tuple[float, float], fontsize: float) -> None:
    """Text-only legend with each label drawn in its series colour."""
    items = [(SMB_LABEL[s], SMB_COLOR[s]) for s in SMB_SOURCES]
    items += [("Ensemble", COLOR_ENSEMBLE), ("Altimetry", COLOR_RA), ("Gravimetry", COLOR_GMB)]
    handles = [Line2D([], [], linestyle="none", marker="", label=lab) for lab, _ in items]
    leg = ax.legend(
        handles=handles, loc=loc, bbox_to_anchor=bbox_to_anchor, fontsize=fontsize,
        frameon=True, fancybox=False, edgecolor="none", framealpha=0.90, facecolor="white",
        handlelength=0.0, handletextpad=0.0, borderpad=0.5, labelspacing=0.35,
    )
    for text, (_, color) in zip(leg.get_texts(), items):
        text.set_color(color)
    leg.set_zorder(10)


def setup_panel_ax(ax, *, y_min: float, y_max: float, xlabel: bool) -> None:
    ax.axvline(0.0, color="0.55", ls="--", lw=0.8, zorder=1)
    ax.set_xlim(XLIM)
    ax.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("0.35")
    ax.spines["bottom"].set_linewidth(0.8)
    if xlabel:
        ax.set_xlabel("Mass balance (Gt yr$^{-1}$)", fontsize=8)
