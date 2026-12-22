"""Load the IMBIE aggregates used by the figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import paths


def load_sheet_period_means(
    period: str = "2005-2017", repo: Path | None = None
) -> dict[str, dict[str, tuple[float, float]]]:
    """sheet -> {RA|GMB -> (mean, unc)} as used by fig2."""
    root = repo or paths.REPO_ROOT
    df = pd.read_csv(root / "data/imbie/sheet_period_means.csv")
    df = df[df["period"] == period]
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for _, row in df.iterrows():
        sheet = str(row["sheet"])
        tech = str(row["technique"])
        out.setdefault(sheet, {})[tech] = (float(row["mb_gt_yr"]), float(row["unc_gt_yr"]))
    return out


def load_subregion_period_means(
    period: str = "2005-2023", repo: Path | None = None
) -> dict[str, dict[str, tuple[float, float]]]:
    """{RA|GMB -> {IMBIE_sub -> (mean, unc)}} as used by fig4 and fig5."""
    root = repo or paths.REPO_ROOT
    df = pd.read_csv(root / "data/imbie/subregion_period_means.csv")
    df = df[df["period"] == period]
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for _, row in df.iterrows():
        tech = str(row["technique"])
        key = f"IMBIE_{row['subregion']}"
        out.setdefault(tech, {})[key] = (float(row["mb_gt_yr"]), float(row["unc_gt_yr"]))
    return out


def load_sheet_timeseries(
    repo: Path | None = None,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """{RA|GMB -> {sheet -> (t, mb, unc)}} as used by fig3."""
    root = repo or paths.REPO_ROOT
    df = pd.read_csv(root / "data/imbie/sheet_timeseries.csv")
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for (tech, sheet), g in df.groupby(["technique", "sheet"]):
        g = g.sort_values("time")
        out.setdefault(str(tech), {})[str(sheet)] = (
            g["time"].to_numpy(dtype=float),
            g["mb_gt_yr"].to_numpy(dtype=float),
            g["unc_gt_yr"].to_numpy(dtype=float),
        )
    return out
