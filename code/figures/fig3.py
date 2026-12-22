#!/usr/bin/env python3
"""Figure 3: annual mass budget of the Antarctic Ice Sheet, 2005–2023."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from amb import style as tc_style
from amb import constants as C
from amb import imbie
from amb import paths
from amb.ensemble import Data, build_member

comma_fmt = tc_style.int_fmt

COLOR_ENSEMBLE = "#4a4a4a"
COLOR_RA = "#0072B2"
COLOR_GMB = "#E69F00"
SHEET_LABEL = {
    "AIS": "Antarctica",
    "WAIS": "West Antarctica",
    "EAIS": "East Antarctica",
    "APIS": "Antarctic Peninsula",
}
PLOT_SHEETS = ["WAIS", "EAIS", "APIS", "AIS"]
ROW_LETTER = {"WAIS": "a", "EAIS": "b", "APIS": "c", "AIS": "d"}
VARS = ["smb", "discharge", "mass_balance"]
VAR_TO_EMN = {"smb": "smb", "discharge": "d", "mass_balance": "mb"}
VAR_TITLE = {
    "smb": "Surface mass balance",
    "discharge": "Ice discharge",
    "mass_balance": "Mass balance",
}
SMB_SOURCES = list(C.SMB_SOURCES)
BEDS = list(C.ENSEMBLE_THICKNESS_SOURCES) + ["rignot"]
ALPHA_OUTER = 0.16
ALPHA_SPREAD = 0.40
Y_SMB_DISCHARGE = {
    "AIS": (1700, 2500, 200),
    "WAIS": (500, 900, 100),
    "EAIS": (800, 1450, 100),
    "APIS": (100, 400, 50),
}
Y_MASS_BALANCE = (-500, 500, 250)


def _time_oversampler(t_annual, t_dense, x_annual):
    x_dense = np.full_like(t_dense, np.nan, dtype=float)
    for i, t in enumerate(t_annual):
        in_year = (t_dense >= t) & (t_dense < t + 1.0)
        x_dense[in_year] = x_annual[i]
    return x_dense


def main() -> None:
    df = pd.read_csv(paths.ENSEMBLE_TIMESERIES)
    years = df["year"].to_numpy(dtype=float)
    dense_t = np.arange(float(years[0]), float(years[-1]) + 1.0, 1.0 / 365.0)
    imbie_ts = imbie.load_sheet_timeseries()

    print("Loading structured ensemble for annual spread...")
    data = Data(paths.REPO_ROOT, SMB_SOURCES)
    members = [build_member(data, bed, smb) for smb in SMB_SOURCES for bed in BEDS]
    print(f"  {len(members)} members")
    spread = {v: {} for v in VARS}
    for var in VARS:
        emn_var = VAR_TO_EMN[var]
        for sheet in PLOT_SHEETS:
            stack = np.vstack([m[emn_var][sheet] for m in members])
            sp = np.full(years.shape, np.nan, dtype=float)
            for i, y in enumerate(years.astype(int)):
                if y < C.Y0 or y > C.Y1:
                    continue
                j = int(y - C.Y0)
                col = stack[:, j]
                col = col[np.isfinite(col)]
                if col.size > 1:
                    sp[i] = float(np.std(col, ddof=1))
                elif col.size == 1:
                    sp[i] = 0.0
            spread[var][sheet] = sp

    fig = plt.figure(figsize=(8, 6), constrained_layout=True)
    gs = plt.GridSpec(4, 3, figure=fig, wspace=0.05, hspace=0.05)

    for r, sheet in enumerate(PLOT_SHEETS):
        for c, var in enumerate(VARS):
            ax = fig.add_subplot(gs[r, c])
            y = df[f"{var}_{sheet}_mean"].to_numpy(dtype=float)
            y_tot = df[f"{var}_{sheet}_sigma_total"].to_numpy(dtype=float)
            y_sp = spread[var][sheet]
            y_formal = np.sqrt(np.maximum(0.0, np.square(y_tot) - np.square(y_sp)))
            y_outer = y_sp + y_formal
            y_mu = _time_oversampler(years, dense_t, y)
            y_outer_lo = _time_oversampler(years, dense_t, y - y_outer)
            y_outer_hi = _time_oversampler(years, dense_t, y + y_outer)
            y_sp_lo = _time_oversampler(years, dense_t, y - y_sp)
            y_sp_hi = _time_oversampler(years, dense_t, y + y_sp)

            if var == "mass_balance":
                ax.hlines(0, 2005, 2025, color="k", linestyle="--", linewidth=0.5)

            ens_lw = 1.0
            imbie_lw = 0.75
            ax.fill_between(
                dense_t, y_outer_lo, y_outer_hi,
                alpha=ALPHA_OUTER, edgecolor="none", facecolor=COLOR_ENSEMBLE,
                antialiased=True, rasterized=True, zorder=2,
            )
            ax.fill_between(
                dense_t, y_sp_lo, y_sp_hi,
                alpha=ALPHA_SPREAD, edgecolor="none", facecolor=COLOR_ENSEMBLE,
                antialiased=True, rasterized=True, zorder=2.5,
            )
            ens_label = "This study" if var == "mass_balance" else SHEET_LABEL[sheet]
            ax.plot(dense_t, y_mu, color=COLOR_ENSEMBLE, label=ens_label, linewidth=ens_lw, zorder=3)
            if var == "smb":
                ax.text(
                    0.5, 1.08, SHEET_LABEL[sheet],
                    transform=ax.transAxes, ha="center", va="bottom",
                    color=COLOR_ENSEMBLE, fontsize=10, clip_on=False,
                )

            if var == "mass_balance":
                for tech, color in (("RA", COLOR_RA), ("GMB", COLOR_GMB)):
                    if sheet not in imbie_ts.get(tech, {}):
                        continue
                    t_i, mb_i, u_i = imbie_ts[tech][sheet]
                    ax.fill_between(
                        t_i, mb_i - u_i, mb_i + u_i,
                        alpha=0.2, edgecolor="none", facecolor=color,
                        antialiased=True, rasterized=True, zorder=4,
                    )
                    ax.plot(t_i, mb_i, color=color, linewidth=imbie_lw, zorder=5)
                if r == 0:
                    for x, text, color in (
                        (0.16, "This study", COLOR_ENSEMBLE),
                        (0.50, "Altimetry", COLOR_RA),
                        (0.84, "Gravimetry", COLOR_GMB),
                    ):
                        ax.text(
                            x, 1.08, text, transform=ax.transAxes,
                            ha="center", va="bottom", color=color,
                            fontsize=7.5, clip_on=False,
                        )

            if var == "mass_balance":
                ylo, yhi, ystep = Y_MASS_BALANCE
            else:
                ylo, yhi, ystep = Y_SMB_DISCHARGE[sheet]
            ax.set_ylim(ylo, yhi)
            ax.set_yticks(np.arange(ylo, yhi + ystep, ystep))
            ax.get_yaxis().set_major_formatter(comma_fmt)
            ax.set_xlim(2005, 2025)
            ax.set_xticks([2005, 2010, 2015, 2020, 2025])
            ax.set_xticks(np.arange(2005, 2026, 1), minor=True)
            ax.set_xticklabels(["2005", "2010", "2015", "2020", "2025"])
            ax.tick_params(axis="x", which="minor", length=2)
            ax.grid(True, which="major", axis="both", alpha=0.08)

            if c == 0:
                ax.set_ylabel("(Gt yr$^{-1}$)")
                ax.text(
                    -0.375, 1.1, tc_style.panel_label(ROW_LETTER[sheet]),
                    horizontalalignment="center", verticalalignment="center",
                    transform=ax.transAxes, fontsize=12,
                )
            if r == 0:
                ax.set_title(VAR_TITLE[var], fontsize=10, fontweight="heavy", pad=18)
            if r == len(PLOT_SHEETS) - 1:
                ax.set_xlabel("Year")

    path = paths.OUTPUTS / "png" / "fig3.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
