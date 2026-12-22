"""Survey minus bed-model ice thickness distributions for Fig. 6 and Fig. A3."""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

from . import eep_smb_map as eep
from . import paths
from . import style as tc_style
from . import surveys

REGIONS = list(gpd.read_file(paths.REGIONAL_SHP)["name"])
FOCUS = ("Ap-B", "E-Ep")
GATE_NEAR_M = 2000.0
MODELS = ("bedmap3", "bedmachine_v4")
MODEL_COLOR = {"bedmap3": "0.1", "bedmachine_v4": "#e7298a"}
HIST_FILL = "0.72"  # Bedmap3 filled histogram
ERA_LABEL = {"pre": "pre-2000", "post": "2000 onwards"}
LOCS = ("basin", "GL", "FG1")
LOC_LABEL = {
    "basin": "Grounded basin",
    "GL": "GL",
    "FG1": "FG1",
}
BINS = np.arange(-300.0, 301.0, 10.0)
END_HATCH_FILL = "//////"  # end bins collect values beyond ±300 m
END_HATCH_STEP = "\\\\\\\\\\\\"
TEXT_COLOR = {"bedmap3": "0.35", "bedmachine_v4": MODEL_COLOR["bedmachine_v4"]}
PANEL_TEXT_PT = 6
FIG_WIDTH_CM = 17.0
COLS = [("Ap-B", "Enderby Land (Ap-B)"), ("E-Ep", "East Ross Ice Shelf (E-Ep)"),
        ("Other", "Other subregions")]
ERAS = [("pre", "Surveys before 2000"), ("post", "Surveys from 2000 onwards")]
STATS_CSV = paths.OUTPUTS / "fig6_survey_model_stats.csv"
COVER_CSV = paths.OUTPUTS / "fig6_gate_survey_coverage.csv"


def _region_data(name: str) -> dict[str, np.ndarray]:
    pts = np.load(surveys.survey_cache_path(name))
    x = np.asarray(pts["x"], float)
    y = np.asarray(pts["y"], float)
    year = np.asarray(pts["year"], float)
    diff = surveys.survey_minus_models(name)
    grounded = shapely.contains_xy(surveys.grounded_geom(), x, y)
    loc = {"basin": grounded}
    cover = {}
    for gate, file in surveys.GATE_FILE.items():
        gx, gy = surveys.gate_xy(file, name)
        d, _ = cKDTree(np.column_stack([gx, gy])).query(
            np.column_stack([x, y]), distance_upper_bound=GATE_NEAR_M)
        loc[gate] = np.isfinite(d) & grounded
        loc["gates"] = loc.get("gates", np.zeros_like(grounded)) | loc[gate]
        # Fraction of gate points with a grounded survey cell (of each era) within GATE_NEAR_M.
        gxy = np.column_stack([gx, gy])
        cover[gate] = {}
        for era, sel in (("all", grounded), ("pre", grounded & (year < 2000)),
                         ("post", grounded & (year >= 2000))):
            if not sel.any():
                cover[gate][era] = 0.0
                continue
            dg, _ = cKDTree(np.column_stack([x[sel], y[sel]])).query(
                gxy, distance_upper_bound=GATE_NEAR_M)
            cover[gate][era] = float(np.isfinite(dg).mean())
    era = {"pre": np.isfinite(year) & (year < 2000), "post": np.isfinite(year) & (year >= 2000),
           "all": np.ones_like(x, bool)}
    return {"diff": diff, "loc": loc, "era": era, "cover": cover}


def _stats(d: np.ndarray) -> dict[str, float]:
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0, "median": np.nan, "mad": np.nan, "frac_gt100": np.nan}
    med = float(np.median(d))
    return {"n": int(d.size), "median": med, "mad": float(np.median(np.abs(d - med))),
            "frac_gt100": float(np.mean(np.abs(d) > 100.0))}


def _pooled(data: dict[str, dict], names: list[str], model: str, loc: str, era: str) -> np.ndarray:
    parts = [data[n]["diff"][model][data[n]["loc"][loc] & data[n]["era"][era]] for n in names]
    return np.concatenate(parts) if parts else np.array([])


def _panel_values(data, names, loc, era) -> dict[str, np.ndarray]:
    out = {}
    for model in MODELS:
        d = _pooled(data, names, model, loc, era)
        out[model] = d[np.isfinite(d)]
    return out


def _end_fracs(d: np.ndarray) -> tuple[float, float]:
    if d.size == 0:
        return np.nan, np.nan
    return float(np.mean(d < BINS[1])), float(np.mean(d >= BINS[-2]))


def _hist_panel(ax, vals: dict[str, np.ndarray], n_cells: int) -> None:
    bw = BINS[1] - BINS[0]
    for model in MODELS:
        d = vals[model]
        if not d.size:
            continue
        filled = model == "bedmap3"
        counts, _, _ = ax.hist(
            np.clip(d, BINS[0], BINS[-1] - 1e-6), bins=BINS, weights=np.full(d.size, 1.0 / d.size),
            histtype="stepfilled" if filled else "step",
            color=HIST_FILL if filled else MODEL_COLOR[model],
            lw=0.0 if filled else 1.0, zorder=1 if filled else 2)
        hatch_kw = (dict(hatch=END_HATCH_FILL, edgecolor="white", zorder=1.5) if filled else
                    dict(hatch=END_HATCH_STEP, edgecolor=MODEL_COLOR[model], zorder=2.5))
        for x0, h in ((BINS[0], counts[0]), (BINS[-2], counts[-1])):
            if h > 0:
                ax.bar(x0, h, width=bw, align="edge", fill=False, lw=0.0, **hatch_kw)
    ax.text(0.97, 0.96, f"n = {tc_style.fmt_int(n_cells)}", transform=ax.transAxes, va="top",
            ha="right", fontsize=PANEL_TEXT_PT)
    for k, model in enumerate(MODELS):
        d = vals[model]
        val = (f"{tc_style.fmt_signed(d.mean())} ± {d.std(ddof=1) if d.size > 1 else 0.0:.0f} m"
               if d.size else "–")
        ax.text(0.97, 0.96 - 0.095 * (k + 1), val, transform=ax.transAxes, va="top", ha="right",
                fontsize=PANEL_TEXT_PT, color=TEXT_COLOR[model])
    ax.axvline(0.0, color="0.3", lw=0.6, zorder=3)
    ax.set_xlim(BINS[0], BINS[-1])
    ax.set_xticks([-200, 0, 200])
    ax.tick_params(labelsize=7)


def _col_names(key: str) -> list[str]:
    return [n for n in REGIONS if n not in FOCUS] if key == "Other" else [key]


def _print_checks(title: str, vals: dict) -> None:
    print(f"\n{title}: n, mean, SD, % in <−300 m bin, % in >300 m bin")
    for (era, key), v in vals.items():
        for model in MODELS:
            d = v[model]
            lo, hi = _end_fracs(d)
            print(f"  {key:6s} {era:4s} {surveys.DIFF_LABEL[model]:14s} n={d.size:6d}  "
                  f"mean={d.mean():+7.1f}  SD={d.std(ddof=1):6.1f}  "
                  f"lo={100 * lo:5.1f}%  hi={100 * hi:5.1f}%")


def make_grid(data, loc: str, with_map: bool) -> tuple[plt.Figure, dict]:
    fig_w = FIG_WIDTH_CM / 2.54
    fig = plt.figure(figsize=(fig_w, 3.5))
    gs = fig.add_gridspec(len(ERAS), len(COLS), left=0.115, right=0.685 if with_map else 0.99,
                          top=0.91, bottom=0.21, hspace=0.12, wspace=0.1)
    axes = np.empty((len(ERAS), len(COLS)), dtype=object)
    vals = {}
    for r, (era, era_label) in enumerate(ERAS):
        for c, (key, col_title) in enumerate(COLS):
            ax = fig.add_subplot(gs[r, c], sharex=axes[0, 0] if (r or c) else None,
                                 sharey=axes[0, 0] if (r or c) else None)
            axes[r, c] = ax
            v = _panel_values(data, _col_names(key), loc, era)
            vals[(era, key)] = v
            _hist_panel(ax, v, v["bedmap3"].size)
            if r == 0:
                ax.set_title(col_title, fontsize=7.5)
            if c:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("Fraction of survey cells", fontsize=7)
                ax.annotate(era_label, xy=(0.0, 0.5), xycoords="axes fraction",
                            xytext=(-40, 0), textcoords="offset points", rotation=90,
                            ha="center", va="center", fontsize=7.5)
            if r < len(ERAS) - 1:
                ax.tick_params(labelbottom=False)
    peak = max(ax.get_ylim()[1] for ax in axes.flat)
    axes[0, 0].set_ylim(0.0, peak * 1.45)
    for ax, lab in zip(axes.flat, "abcdef"):
        ax.text(0.03, 0.96, tc_style.panel_label(lab), transform=ax.transAxes, fontsize=8,
                ha="left", va="top")
    g0, g1 = axes[-1, 0].get_position(), axes[-1, -1].get_position()
    axes[-1, 1].annotate("Survey − model ice thickness (m)", xy=(0.5, 0.0),
                         xycoords="axes fraction", xytext=(0, -18), textcoords="offset points",
                         ha="center", va="top", fontsize=7)

    handles = [Patch(color=HIST_FILL, label=surveys.DIFF_LABEL["bedmap3"]),
               Line2D([], [], color=MODEL_COLOR["bedmachine_v4"], lw=1.2,
                      label=surveys.DIFF_LABEL["bedmachine_v4"])]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5 * (g0.x0 + g1.x1), 0.0), handlelength=1.6,
               columnspacing=1.4)

    if with_map:
        top, bot = axes[0, 0].get_position().y1, axes[-1, 0].get_position().y0 + 0.13
        side_in = min((top - bot) * fig.get_figheight(), (0.985 - 0.715) * fig_w)
        w, h = side_in / fig_w, side_in / fig.get_figheight()
        x0 = 0.5 * (0.715 + 0.985) - 0.5 * w
        map_ax = fig.add_axes([x0, top - h, w, h])
        sm = eep.draw_eep_smb_sd(map_ax, inset_size_in=0.38)
        map_ax.set_title("RCM SMB spread, E-Ep", fontsize=7.5)
        map_ax.text(-0.03, 1.02, tc_style.panel_label("g"), transform=map_ax.transAxes,
                    fontsize=8, ha="right", va="bottom")
        pm = map_ax.get_position()
        cax = fig.add_axes([pm.x0 + 0.05 * pm.width, pm.y0 - 0.055, 0.9 * pm.width, 0.025])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
        cb.set_label(eep.SD_LABEL.replace(" (", "\n(", 1), fontsize=7, labelpad=2)
        cb.ax.tick_params(labelsize=7)
    return fig, vals


def _save(fig: plt.Figure, stem: str) -> None:
    path = paths.OUTPUTS / "png" / f"{stem}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    print(f"Wrote {path}")


def load_survey_data() -> dict[str, dict]:
    data = {n: _region_data(n) for n in REGIONS}

    rows, crow = [], []
    for n in REGIONS:
        for loc in LOCS:
            for model in MODELS:
                for era in ("all", "pre", "post"):
                    d = data[n]["diff"][model][data[n]["loc"][loc] & data[n]["era"][era]]
                    rows.append({"region": n, "location": loc, "model": model, "era": era,
                                 **_stats(d)})
        for gate in ("GL", "FG1"):
            crow.append({"region": n, "gate": gate, **data[n]["cover"][gate]})
    stats = pd.DataFrame(rows)
    cover = pd.DataFrame(crow)
    stats.to_csv(STATS_CSV, index=False, float_format="%.3f")
    cover.to_csv(COVER_CSV, index=False, float_format="%.3f")
    print(f"Wrote {STATS_CSV}\nWrote {COVER_CSV}")
    return data


def write_fig6() -> bool:
    data = load_survey_data()
    fig, gate_vals = make_grid(data, "gates", with_map=True)
    _save(fig, "fig6")
    plt.close(fig)
    _print_checks("fig6 (GL/FG1 cells)", gate_vals)
    print("\nGL/FG1 means (Bedmap3 / BedMachine v4, m):")
    for key, era, label in (("Ap-B", "pre", "Ap-B before 2000"),
                            ("Ap-B", "post", "Ap-B from 2000"),
                            ("Other", "pre", "Other subregions before 2000"),
                            ("Other", "post", "Other subregions from 2000")):
        v = gate_vals[(era, key)]
        print(f"  {label:30s} {v['bedmap3'].mean():+7.1f} / {v['bedmachine_v4'].mean():+7.1f}")
    return True


def write_figA3() -> bool:
    data = load_survey_data()
    fig, basin_vals = make_grid(data, "basin", with_map=False)
    _save(fig, "figA3")
    plt.close(fig)
    _print_checks("figA3 (grounded cells)", basin_vals)
    return True
