#!/usr/bin/env python3
"""Figure 4: subregion mass balance compared with IMBIE altimetry and gravimetry, 2005–2017."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

from amb import style as tc_style
from amb import constants as C
from amb import imbie
from amb import paths
from amb.ensemble import Data, build_member

SMB_SOURCES = list(C.SMB_SOURCES)
BEDS_FIXED = list(C.ENSEMBLE_THICKNESS_SOURCES)
BEDS_OPT = BEDS_FIXED + ["rignot"]
OUT_ROOT = paths.OUTPUTS
YEARS = np.arange(C.Y0, C.Y1 + 1)

COLOR_FG1 = C.COLOR_MUTED_FG1
COLOR_GL = C.COLOR_MUTED_GL
COLOR_OPT = C.COLOR_MUTED_GRAY_DARK
COLOR_TECH = "k"
_RHS_TEXT_BBOX = dict(
    boxstyle="round,pad=0.15",
    facecolor="white",
    edgecolor="none",
    alpha=0.75,
)

def _subregion_member_means(
    data: Data,
    members: list[dict],
    common_years: np.ndarray,
) -> dict[str, list[float]]:
    """IMBIE_* column -> list of period-mean subregion MB (Gt/yr) per member."""
    year_idx = np.isin(YEARS, common_years)
    subs = sorted({sr for sr in data.subregion.values() if sr and sr != "nan"})
    out = {f"IMBIE_{sr}": [] for sr in subs}
    for m in members:
        for sr in subs:
            tot = np.zeros(YEARS.size)
            n = np.zeros(YEARS.size, int)
            for b, x in m["basins"]["mb"].items():
                if data.subregion.get(b) != sr:
                    continue
                ok = np.isfinite(x) & year_idx
                tot[ok] += x[ok]
                n[ok] += 1
            series = np.where(n > 0, tot, np.nan)
            sub = series[year_idx]
            if np.isfinite(sub).any():
                out[f"IMBIE_{sr}"].append(float(np.nanmean(sub)))
    return out


def _ensemble_mean_by_col(vals_by_col: dict[str, list[float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for col, vals in vals_by_col.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            out[col] = float(np.mean(arr))
    return out


def _residuals_by_col(
    model_by_col: dict[str, float],
    imbie_refs: dict[str, tuple[float, float]],
    col_names: list[str],
) -> list[tuple[str, float]]:
    """(IMBIE sector code, model − IMBIE) pairs."""
    out: list[tuple[str, float]] = []
    for col in col_names:
        m = model_by_col.get(col)
        ref = imbie_refs.get(col)
        if m is None or ref is None:
            continue
        imbie_m, _ = ref
        if np.isfinite(m) and np.isfinite(imbie_m):
            out.append((col.replace("IMBIE_", ""), float(m - imbie_m)))
    return out


def _rms(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(d**2)))


def _fmt_rms(diffs: np.ndarray) -> str:
    rms = _rms(diffs)
    if not np.isfinite(rms):
        return "RMSD = —"
    return rf"RMSD = {rms:.1f}"


def _write_figure(fig: plt.Figure, stem: str) -> None:
    path = OUT_ROOT / "png" / f"{stem}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    print(f"Wrote {path}")


def _label_gl_outliers(
    ax,
    gl_pairs: list[tuple[str, float]],
    *,
    bins: np.ndarray,
    threshold: float = -25.0,
) -> None:
    """Place IMBIE sector codes centred on top of strongly negative GL bars."""
    outliers = [(code, d) for code, d in gl_pairs if d <= threshold]
    if not outliers:
        return
    all_gl = np.asarray([d for _, d in gl_pairs], dtype=float)
    counts, edges = np.histogram(all_gl[np.isfinite(all_gl)], bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for code, d in outliers:
        bin_i = int(np.searchsorted(edges, d, side="right") - 1)
        bin_i = int(np.clip(bin_i, 0, len(counts) - 1))
        y_bar = float(counts[bin_i])
        ax.text(
            centers[bin_i],
            y_bar + 0.2,
            code,
            fontsize=4.2,
            color=COLOR_GL,
            ha="center",
            va="bottom",
            zorder=6,
            clip_on=False,
        )


def make_fig4(*, common_years: np.ndarray) -> plt.Figure | None:
    data = Data(paths.REPO_ROOT, SMB_SOURCES)

    # Member-level subregion means (for hist ensemble means).
    vals_by_gate: dict[str, dict[str, list[float]]] = {}
    for gate_mode, key in (("FG1", "FG1"), ("GL", "GL")):
        members = [
            build_member(data, bed, smb, gate_mode=gate_mode)
            for smb in SMB_SOURCES
            for bed in BEDS_FIXED
        ]
        vals_by_gate[key] = _subregion_member_means(data, members, common_years)

    opt_members = [
        build_member(data, bed, smb, gate_mode="optimal")
        for smb in SMB_SOURCES
        for bed in BEDS_OPT
    ]
    vals_by_gate["Structured"] = _subregion_member_means(
        data, opt_members, common_years
    )
    means_by_gate = {
        k: _ensemble_mean_by_col(v) for k, v in vals_by_gate.items()
    }

    period = f"{int(common_years.min())}-{int(common_years.max())}"
    imbie_refs = imbie.load_subregion_period_means(period)
    if not imbie_refs:
        return None

    col_names = [
        f"IMBIE_{s}"
        for s in C.IMBIE_SUBREGIONS
        if any(f"IMBIE_{s}" in means_by_gate[g] for g in means_by_gate)
    ]
    if not col_names:
        return None

    # Residuals for histogram panels (a) and (b).
    panel_pairs: dict[str, dict[str, list[tuple[str, float]]]] = {}
    panel_diffs: dict[str, dict[str, np.ndarray]] = {}
    for tech in ("RA", "GMB"):
        refs = imbie_refs.get(tech, {})
        panel_pairs[tech] = {}
        panel_diffs[tech] = {}
        for name in ("FG1", "GL", "Structured"):
            pairs = _residuals_by_col(means_by_gate[name], refs, col_names)
            panel_pairs[tech][name] = pairs
            panel_diffs[tech][name] = np.asarray([d for _, d in pairs], dtype=float)

    ra_refs = imbie_refs.get("RA", {})
    gmb_refs = imbie_refs.get("GMB", {})
    tech_diffs: list[float] = []
    for col in col_names:
        ra = ra_refs.get(col)
        gmb = gmb_refs.get(col)
        if ra is None or gmb is None:
            continue
        if np.isfinite(ra[0]) and np.isfinite(gmb[0]):
            tech_diffs.append(float(gmb[0] - ra[0]))
    tech_diffs_arr = np.asarray(tech_diffs, dtype=float)

    all_vals = np.concatenate(
        [d for tech in panel_diffs.values() for d in tech.values()]
        + ([tech_diffs_arr] if tech_diffs_arr.size else [])
    )
    all_vals = all_vals[np.isfinite(all_vals)]
    if all_vals.size == 0:
        return None

    bin_w = 10.0
    x_lo, x_hi = -80.0, 80.0
    bins = np.arange(x_lo, x_hi + bin_w, bin_w)

    fig = plt.figure(figsize=(9.2, 3.3))
    gs = fig.add_gridspec(
        1, 3, wspace=0.42, left=0.08, right=0.98, top=0.94, bottom=0.14
    )
    axes_hist = [fig.add_subplot(gs[0, 0])]
    axes_hist += [
        fig.add_subplot(gs[0, i], sharey=axes_hist[0]) for i in (1, 2)
    ]

    def _style_square_box(ax) -> None:
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(0.7)
        ax.set_box_aspect(1)

    centers = 0.5 * (bins[:-1] + bins[1:])
    bar_w = float(bins[1] - bins[0])

    def _filled_bars(ax, values, *, color, alpha, zorder=2):
        """Filled hist bars with no edge stroke."""
        counts, _ = np.histogram(values, bins=bins)
        face = to_rgba(color, alpha=alpha)
        ax.bar(
            centers,
            counts,
            width=bar_w * 0.92,
            align="center",
            facecolor=face,
            edgecolor="none",
            linewidth=0.0,
            zorder=zorder,
        )
        return counts

    def _outline_bars(ax, values, *, color, zorder=3):
        counts, _ = np.histogram(values, bins=bins)
        ax.bar(
            centers,
            counts,
            width=bar_w * 0.92,
            align="center",
            facecolor="none",
            edgecolor=color,
            linewidth=0.7,
            zorder=zorder,
        )
        return counts

    def _draw_mb_panel(
        ax,
        diffs_by_name: dict[str, np.ndarray],
        gl_pairs: list[tuple[str, float]],
        *,
        title: str,
    ) -> None:
        ymax = 0.0
        d_opt = diffs_by_name.get("Structured", np.asarray([]))
        d_opt = d_opt[np.isfinite(d_opt)]
        if d_opt.size:
            counts = _filled_bars(
                ax, d_opt, color=COLOR_OPT, alpha=0.40, zorder=2
            )
            ymax = max(ymax, float(np.max(counts)) if counts.size else 0.0)

        for name, color in (("FG1", COLOR_FG1), ("GL", COLOR_GL)):
            d = diffs_by_name.get(name, np.asarray([]))
            d = d[np.isfinite(d)]
            if d.size == 0:
                continue
            counts = _outline_bars(ax, d, color=color, zorder=3)
            ymax = max(ymax, float(np.max(counts)) if counts.size else 0.0)

        ax.axvline(0.0, color="0.35", linewidth=0.6, linestyle="--", zorder=1)
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel(title, fontsize=8)
        ax.tick_params(labelsize=7)
        _style_square_box(ax)

        y0 = 0.98
        for name, color in (
            ("FG1", COLOR_FG1),
            ("GL", COLOR_GL),
            ("Structured", COLOR_OPT),
        ):
            ax.text(
                0.98,
                y0,
                rf"{name}: {_fmt_rms(diffs_by_name.get(name, np.asarray([])))}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                color=color,
                clip_on=False,
                linespacing=1.0,
                bbox=_RHS_TEXT_BBOX,
            )
            y0 -= 0.065

        if ymax > 0:
            ax.set_ylim(0, ymax * 1.45)
        _label_gl_outliers(ax, gl_pairs, bins=bins)

    # --- Residual histograms ---
    _draw_mb_panel(
        axes_hist[0],
        panel_diffs["RA"],
        panel_pairs["RA"]["GL"],
        title="Mass budget − IMBIE altimetry (Gt yr$^{-1}$)",
    )
    _draw_mb_panel(
        axes_hist[1],
        panel_diffs["GMB"],
        panel_pairs["GMB"]["GL"],
        title="Mass budget − IMBIE gravimetry (Gt yr$^{-1}$)",
    )

    ax = axes_hist[2]
    d = tech_diffs_arr[np.isfinite(tech_diffs_arr)]
    if d.size:
        counts = _filled_bars(ax, d, color=COLOR_TECH, alpha=0.85, zorder=2)
        ax.text(
            0.98,
            0.98,
            _fmt_rms(d),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=COLOR_TECH,
            clip_on=False,
            bbox=_RHS_TEXT_BBOX,
        )
        if counts.size:
            ax.set_ylim(0, float(np.max(counts)) * 1.45)
    ax.axvline(0.0, color="0.35", linewidth=0.6, linestyle="--", zorder=1)
    ax.set_xlim(x_lo, x_hi)
    ax.set_xlabel("IMBIE gravimetry − altimetry (Gt yr$^{-1}$)", fontsize=8)
    ax.tick_params(labelsize=7)
    _style_square_box(ax)
    axes_hist[0].set_ylabel("Number of IMBIE subregions", fontsize=8)

    for ax, lab in zip(axes_hist, ("a", "b", "c")):
        ax.text(
            0.03,
            0.97,
            tc_style.panel_label(lab),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            clip_on=True,
            zorder=7,
        )

    return fig


def main() -> None:
    # 2005–2017 is the overlap of the four SMB products.
    common_years = np.arange(2005, 2018)
    print(
        f"fig4: averaging {int(common_years.min())}–{int(common_years.max())} "
        f"(n={common_years.size} yr)"
    )
    fig = make_fig4(common_years=common_years)
    if fig is None:
        raise SystemExit("fig4: no data to plot")
    _write_figure(fig, "fig4")
    plt.close(fig)


if __name__ == "__main__":
    main()
