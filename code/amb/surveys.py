"""Airborne survey cells, flux-gate geometry and bed-model sampling for Fig. 6 and Fig. A3.

Survey cells are 500 m bins of Bedmap1–3 ice thickness points, with Bedmap3
and BedMachine v4 thickness sampled at each cell. Both are read from caches in
``data/caches``; the caches were built from the Bedmap CSVs and bed rasters,
which are not redistributed here.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np

from . import paths

SURVEY_BIN_M = 500.0
GATE_FILE = {"GL": "grounding_line", "FG1": "gardner_FG1"}
DIFF_LABEL = {"bedmap3": "Bedmap3", "bedmachine_v4": "BedMachine v4"}

_GROUNDED = []


def _cache(stem: str, subregion: str) -> Path:
    path = paths.CACHES / f"{stem}_{subregion.replace('-', '')}_{SURVEY_BIN_M:.0f}m.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} (download the data archive into data/)")
    return path


def survey_cache_path(subregion: str) -> Path:
    return _cache("bedmap_survey_cells", subregion)


def grounded_geom():
    """Grounded-ice polygon from the MEaSUREs grounding line, loaded once."""
    if not _GROUNDED:
        _GROUNDED.append(gpd.read_file(paths.GL_SHP).geometry.iloc[0])
    return _GROUNDED[0]


def region_geom(name: str):
    reg = gpd.read_file(paths.REGIONAL_SHP)
    return reg.loc[reg["name"] == name, "geometry"].unary_union


def gate_xy(gate: str, subregion: str) -> tuple[np.ndarray, np.ndarray]:
    """Gate point coordinates (EPSG:3031) within one IMBIE subregion."""
    fields = np.load(paths.GATES / f"{gate}_gate_fields.npz")
    masks = np.load(
        paths.GATES / f"{gate}_MEaSUREs_glacier_basins_gate_masks.npz", allow_pickle=True
    )
    rows = np.asarray([str(s) == subregion for s in masks["subregions"]])
    sel = np.asarray(masks["mask"], dtype=bool)[rows].any(axis=0)
    return (
        np.asarray(fields["gate_x"], float)[sel],
        np.asarray(fields["gate_y"], float)[sel],
    )


def survey_minus_models(subregion: str) -> dict[str, np.ndarray]:
    """Survey minus model thickness (m) at each survey cell."""
    n = np.load(survey_cache_path(subregion))["x"].size
    z = np.load(_cache("bedmodel_thickness_at_survey_cells", subregion))
    if z["bedmap3"].size != n:
        raise ValueError(f"bed-model cache for {subregion} does not match its survey cells")
    return {"bedmap3": z["bedmap3"], "bedmachine_v4": z["bedmachine_v4"]}
