"""Shared constants for the structured ensemble."""
from __future__ import annotations

ENSEMBLE_THICKNESS_SOURCES = ("bedmap3", "bedmachine_v4", "frankenbed")
SMB_SOURCES = ("racmo2.3p2", "racmo2.4p1", "mar3.14", "hirham5")
SHEETS = ("AIS", "WAIS", "APIS", "EAIS")
Y0, Y1 = 2005, 2023

RIGNOT_BALANCE_FLUX_CODES = (0, 4)
RIGNOT_FALLBACK_BED = "bedmachine_v4"
RIGNOT_BED_FOR_CODE = {
    1: "bedmap3",
    2: "bedmachine_v4",
    3: "bedmachine_v4",
    5: "bedmachine_v4",
}

# Gate colours used in Figures 4 and A1
COLOR_MUTED_FG1 = "#800074"
COLOR_MUTED_GL = "#298c8c"
COLOR_MUTED_GRAY_DARK = "#4a4a4a"

IMBIE_SUBREGIONS = [
    "A-Ap", "Ap-B", "B-C", "C-Cp", "Cp-D", "D-Dp", "Dp-E", "E-Ep", "Ep-F",
    "F-G", "G-H", "H-Hp", "Hp-I", "I-Ipp", "Ipp-J", "J-Jpp", "Jpp-K", "K-A",
]
