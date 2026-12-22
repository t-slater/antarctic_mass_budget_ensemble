"""Flux-gate choice maps and Rignot thickness codes."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from . import constants as C
from . import paths
from .util import normalize_basin_name


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def load_rignot_codes(repo: Path | None = None) -> dict[str, int]:
    root = repo or paths.REPO_ROOT
    csv_path = root / "data/thickness_source_Rignot/basins_thickness_source_Rignot.csv"
    df = pd.read_csv(csv_path)
    out: dict[str, int] = {}
    for _, row in df.iterrows():
        try:
            out[normalize_basin_name(row["basin_name"])] = int(row["thickness_source_code"])
        except (TypeError, ValueError, KeyError):
            continue
    return out


def rignot_source_for_basin(code: int | None) -> str:
    if code is None:
        return C.RIGNOT_FALLBACK_BED
    if code in C.RIGNOT_BALANCE_FLUX_CODES:
        return "smb_flux"
    return C.RIGNOT_BED_FOR_CODE.get(int(code), C.RIGNOT_FALLBACK_BED)


def load_gates_and_maps(repo: Path | None = None):
    root = repo or paths.REPO_ROOT
    ch = pd.read_csv(
        root / "data/discharge/flux_gate_choice_by_thickness.csv",
        dtype=str,
    )
    age = pd.read_csv(
        root / "data/discharge/bedmap_survey_age_summary.csv", low_memory=False
    )
    pre2000: set[str] = set()
    for _, row in age.iterrows():
        try:
            fp = round(float(row["fraction_pre_2000_0_5_km_band"]), 2)
            fm = round(float(row["fraction_2000_2012_0_5_km_band"]), 2)
            fn = round(float(row["fraction_2013_onwards_0_5_km_band"]), 2)
        except (TypeError, ValueError):
            continue
        if _finite(fp) and fp >= fm and fp >= fn:
            pre2000.add(normalize_basin_name(row["basin_name"]))

    region: dict[str, str] = {}
    subregion: dict[str, str] = {}
    gate: dict[str, dict[str, str]] = {}
    for _, row in ch.iterrows():
        b = normalize_basin_name(row["basin_name"])
        region[b] = str(row["region"]).strip()
        subregion[b] = str(row["subregion"]).strip()
        gate[b] = {}
        for t in C.ENSEMBLE_THICKNESS_SOURCES:
            g = str(row[t]).strip()
            if g == "GL" and b in pre2000:
                g = "FG1"
            gate[b][t] = g
    codes = load_rignot_codes(root)
    return region, subregion, gate, codes, pre2000
