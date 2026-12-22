"""Paths to the data and output folders."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA = REPO_ROOT / "data"
SMB = DATA / "smb"
DISCHARGE = DATA / "discharge"
MASS_BALANCE = DATA / "mass_balance"
CACHES = DATA / "caches"
IMBIE = DATA / "imbie"
GATES = DATA / "gates"
GIS = DATA / "gis"
THICKNESS_RIGNOT = DATA / "thickness_source_Rignot" / "basins_thickness_source_Rignot.csv"
ENSEMBLE_TIMESERIES = DATA / "ensemble_timeseries.csv"
OUTPUTS = REPO_ROOT / "outputs"

# GIS file stems expected under data/gis/
COAST_SHP = GIS / "Coastline_Antarctica_v02.shp"
GL_SHP = GIS / "GroundingLine_Antarctica_v02.shp"
GLACIER_SHP = GIS / "MEaSUREs_glacier_basins.shp"
REGIONAL_SHP = GIS / "MEaSUREs_regional_basins.shp"

# Gate NPZs under data/gates/
GL_GATE_FIELDS = GATES / "grounding_line_gate_fields.npz"
FG1_GATE_FIELDS = GATES / "gardner_FG1_gate_fields.npz"
GL_GATE_MASKS = GATES / "grounding_line_MEaSUREs_glacier_basins_gate_masks.npz"
FG1_GATE_MASKS = GATES / "gardner_FG1_MEaSUREs_glacier_basins_gate_masks.npz"
