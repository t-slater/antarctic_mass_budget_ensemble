#!/usr/bin/env python3
"""Figure A1: flux gate selection in each of the 184 drainage basins.

Basins are grouped by ice sheet. Within each sheet, basins whose gate follows
the discharge-uncertainty rule are listed first, then basins moved to FG1
because most nearby thickness surveys predate 2000. Columns show gate
thickness and speed, relative discharge uncertainty, and the median survey
year near the grounding line, for GL and for FG1. Thickness is the mean over
the three ensemble bed products. A colour strip marks the gate chosen for
each basin.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Patch, Polygon, Rectangle
from scipy.spatial import cKDTree

from amb import constants as C
from amb import paths
from amb import style as tc_style  # noqa: F401  (sets the figure fonts)

DATA_DIR = paths.DISCHARGE
GATE_FIELDS_DIR = paths.GATES
GATE_MASK_DIR = paths.GATES
SURVEY_LINES_GPKG = DATA_DIR / "bedmap_survey_lines_near_gl_0_5km.gpkg"
SURVEY_YEAR_POINTS = DATA_DIR / "bedmap_survey_year_points_500m.npz"
BASIN_SHP = str(paths.GLACIER_SHP)

ENSEMBLE_BEDS = list(C.ENSEMBLE_THICKNESS_SOURCES)
COLOR_FG1 = C.COLOR_MUTED_FG1
COLOR_GL = C.COLOR_MUTED_GL
# Ice-sheet strip: Okabe–Ito (own bar, so clash with data cmaps is less of an issue).
COLOR_WAIS = "#E69F00"  # orange
COLOR_EAIS = "#0072B2"  # blue
COLOR_APIS = "#009E73"  # bluish green
REGION_TO_SHEET = {"West": "WAIS", "East": "EAIS", "Peninsula": "APIS"}
SHEET_COLOR = {"WAIS": COLOR_WAIS, "EAIS": COLOR_EAIS, "APIS": COLOR_APIS}
# Geographic ice-sheet order for columns (west → peninsula → east).
SHEET_ORDER = ("WAIS", "APIS", "EAIS")
ERA_YEAR = {"pre-2000": 1990.0, "2000-2012": 2006.0, "2013-onwards": 2018.0}
_BAD_YEARS = {1969.0, 1970.0}

# Distinct sequential cmaps; truncated below so colourbars do not start at white.
# Avoid red so the choice-driver highlight stays clear.
ROW_SPECS = (
    ("GL\nthickness", "m", "GL_H", "Blues"),
    ("FG1\nthickness", "m", "FG1_H", "Blues"),
    ("GL\nvelocity", "m yr$^{-1}$", "GL_V", "Purples"),
    ("FG1\nvelocity", "m yr$^{-1}$", "FG1_V", "Purples"),
    # Relative discharge uncertainty = combined-temporal σ_D/D (fraction, shown as %).
    ("GL relative\ndischarge\nuncertainty", "%", "GL_sigma_d", "Greens"),
    ("FG1 relative\ndischarge\nuncertainty", "%", "FG1_sigma_d", "Greens"),
    ("Median survey\nyear near\ncoast", "year", "age", "YlGnBu"),
)
YEAR_VMIN = 1990.0
YEAR_VMAX = 2020.0
UNC_VMIN = 0.0
UNC_VMAX = 50.0  # %; values above use colourbar extender
UNC_COL = "combined_temporal_discharge_uncertainty_fraction"
_TRI_UNC = "0.45"  # grey mark: lowest relative discharge uncertainty
_TRI_AGE = "0.05"  # black mark: survey-age override (year cell)
def _equilateral_left_edge_triangle(
    j: float, *, dx_px: float, dy_px: float
) -> list[tuple[float, float]]:
    """Equilateral triangle with its base along the left edge of cell row j.

    Vertices at the cell top-left and bottom-left; the third vertex is inset
    so all three sides have equal length on screen (aspect-corrected).
    """
    # Base = full left side of the cell (data height 1 → dy_px on screen).
    # Equilateral tip is (√3/2)*side to the right of the base midpoint.
    tip_x = min((np.sqrt(3.0) / 2.0) * dy_px / dx_px, 0.95)
    return [
        (0.0, float(j)),  # top-left corner
        (0.0, float(j + 1.0)),  # bottom-left corner — base along left side
        (float(tip_x), float(j + 0.5)),  # right tip; other sides = base
    ]


def _legend_equilateral_triangle(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """Legend handle matching the cell marks: base on the left, equal sides."""
    del legend, fontsize
    side = 0.92 * float(height)
    tip_off = side * np.sqrt(3.0) / 2.0
    if tip_off > 0.95 * float(width):
        tip_off = 0.95 * float(width)
        side = tip_off / (np.sqrt(3.0) / 2.0)
    x0 = float(xdescent) + 0.04 * float(width)
    y0 = float(ydescent) + 0.5 * (float(height) - side)
    return Polygon(
        [
            (x0, y0 + side),
            (x0, y0),
            (x0 + tip_off, y0 + 0.5 * side),
        ],
        closed=True,
        facecolor=orig_handle.get_facecolor(),
        edgecolor="none",
    )
_CELL_EDGE = (0.0, 0.0, 0.0, 0.28)  # transparent black cell outlines
_CELL_LW = 0.35
_CMAP_START = 0.22  # skip near-white end
_CMAP_END = 0.82  # skip near-black end
_NAN_COLOR = "#9e9e9e"  # missing data (not white)


def _cmap_no_white(name: str) -> LinearSegmentedColormap:
    base = plt.get_cmap(name)
    colors = base(np.linspace(_CMAP_START, _CMAP_END, 256))
    cmap = LinearSegmentedColormap.from_list(f"{name}_trunc", colors)
    cmap.set_bad(_NAN_COLOR)
    return cmap


def _norm_name(name: object) -> str:
    return " ".join(str(name).strip().lower().split())


def _name_col(gdf: gpd.GeoDataFrame) -> str:
    for c in ("name", "NAME", "basin_name"):
        if c in gdf.columns:
            return c
    raise ValueError("No name column in basin shapefile")


def _era_fractions(row: pd.Series) -> tuple[float, float, float] | None:
    try:
        fp = float(row["fraction_pre_2000_0_5_km_band"])
        fm = float(row["fraction_2000_2012_0_5_km_band"])
        fn = float(row["fraction_2013_onwards_0_5_km_band"])
    except (TypeError, ValueError, KeyError):
        return None
    if not (np.isfinite(fp) and np.isfinite(fm) and np.isfinite(fn)):
        return None
    return fp, fm, fn


def _dominant_era(row: pd.Series) -> str | None:
    fr = _era_fractions(row)
    if fr is None:
        return None
    fp, fm, fn = (round(x, 2) for x in fr)
    if fp <= 0.0 and fm <= 0.0 and fn <= 0.0:
        return None
    if fp >= fm and fp >= fn:
        return "pre-2000"
    if fm >= fn:
        return "2000-2012"
    return "2013-onwards"


def _is_pre2000_dominant(row: pd.Series) -> bool:
    return _dominant_era(row) == "pre-2000"


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    w = w[order]
    cumulative = np.cumsum(w)
    half = 0.5 * cumulative[-1]
    idx = int(np.searchsorted(cumulative, half, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def _weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Masked weighted mean; NaN if no valid samples."""
    m = mask & np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(m):
        return float("nan")
    w = weights[m]
    return float(np.sum(values[m] * w) / np.sum(w))


def _davison_thickness_and_unc(
    dem: np.ndarray,
    dem_unc: np.ndarray,
    bed: np.ndarray,
    bed_unc: np.ndarray,
    fac: np.ndarray,
    fac_unc: np.ndarray,
    speed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference thickness and uncertainty with Davison-style correction."""
    H = dem - bed - fac
    thickness_bad = (H < 50.0) | ~np.isfinite(H)
    fast_flow = speed > 100.0
    corr = fast_flow & thickness_bad

    H_out = np.array(H, dtype=float, copy=True)
    H_unc = np.sqrt(dem_unc**2 + bed_unc**2 + fac_unc**2)
    if np.any(corr):
        H_corr = 0.171 * speed[corr] + 617.53
        H_out[corr] = H_corr
        H_unc[corr] = 0.5 * H_corr
    return H_out, H_unc


def _ensemble_thickness_fields(fields: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    dem = fields["dem"]
    dem_unc = fields["dem_unc"]
    fac = fields["fac"]
    fac_unc = fields["fac_unc"]
    speed = np.hypot(fields["veast_ref"], fields["vnorth_ref"])

    H_stack = []
    unc_stack = []
    for src in ENSEMBLE_BEDS:
        bed = fields[f"bed_{src}"]
        bed_unc = fields[f"bed_unc_{src}"]
        H, unc = _davison_thickness_and_unc(
            dem, dem_unc, bed, bed_unc, fac, fac_unc, speed
        )
        H_stack.append(H)
        unc_stack.append(unc)
    H_ens = np.nanmean(np.stack(H_stack, axis=0), axis=0)
    unc_ens = np.nanmean(np.stack(unc_stack, axis=0), axis=0)
    return H_ens, unc_ens


def _basin_dominant_era_median_years(
    age_by: dict[str, pd.Series],
) -> dict[str, float]:
    if not SURVEY_LINES_GPKG.is_file():
        raise FileNotFoundError(f"Missing {SURVEY_LINES_GPKG}")
    print(
        f"Computing dominant-era median survey years from {SURVEY_LINES_GPKG.name}..."
    )
    survey = gpd.read_file(SURVEY_LINES_GPKG)
    basins = gpd.read_file(BASIN_SHP)
    name_col = _name_col(basins)
    survey = survey.loc[survey["era"].isin(ERA_YEAR)].copy()
    cal = pd.to_numeric(survey["survey_year"], errors="coerce").to_numpy(dtype=float)
    era_fallback = survey["era"].map(ERA_YEAR).to_numpy(dtype=float)
    plausible = (
        np.isfinite(cal)
        & (cal >= 1950.0)
        & (cal <= 2035.0)
        & ~np.isin(cal, list(_BAD_YEARS))
    )
    survey["age_year"] = np.where(plausible, cal, era_fallback)
    survey["line_km"] = survey.geometry.length.to_numpy(dtype=float) / 1000.0
    joined = gpd.sjoin(
        survey[["age_year", "line_km", "era", "geometry"]],
        basins[[name_col, "geometry"]],
        how="inner",
        predicate="intersects",
    )
    out: dict[str, float] = {}
    for name, grp in joined.groupby(name_col, sort=False):
        key = _norm_name(name)
        arow = age_by.get(key)
        era = _dominant_era(arow) if arow is not None else None
        if era is None:
            continue
        sub = grp.loc[grp["era"] == era]
        if sub.empty:
            out[key] = ERA_YEAR[era]
        else:
            out[key] = _weighted_median(
                sub["age_year"].to_numpy(dtype=float),
                sub["line_km"].to_numpy(dtype=float),
            )
    print(f"  dominant-era median available for {len(out)} basins")
    return out


def _nearest_survey_years_for_basins(
    basin_keys: list[str],
) -> dict[str, float]:
    """Median year of the nearest Bedmap survey to each basin's GL gate points.

    Used to fill basins with no usable near-GL (0–5 km) survey-line age. Survey
    points come from the 500 m / 5 km Bedmap year cache.
    """
    if not basin_keys:
        return {}
    if not SURVEY_YEAR_POINTS.is_file():
        raise FileNotFoundError(f"Missing {SURVEY_YEAR_POINTS}")
    print(
        f"Filling {len(basin_keys)} basin ages from nearest survey "
        f"({SURVEY_YEAR_POINTS.name})..."
    )
    z = np.load(SURVEY_YEAR_POINTS)
    xy = z["xy"]
    year = z["year"].astype(float)
    plausible = (
        np.isfinite(year)
        & (year >= 1950.0)
        & (year <= 2035.0)
        & ~np.isin(year, list(_BAD_YEARS))
    )
    tree = cKDTree(xy[plausible])
    years = year[plausible]
    fields = np.load(GATE_FIELDS_DIR / "grounding_line_gate_fields.npz")
    masks = np.load(
        GATE_MASK_DIR / "grounding_line_MEaSUREs_glacier_basins_gate_masks.npz",
        allow_pickle=True,
    )
    names = [str(n) for n in masks["basin_names"]]
    mask = masks["mask"].astype(bool)
    gx = fields["gate_x"]
    gy = fields["gate_y"]
    want = set(basin_keys)
    out: dict[str, float] = {}
    for i, name in enumerate(names):
        key = _norm_name(name)
        if key not in want:
            continue
        m = mask[i]
        if not np.any(m):
            continue
        _, idx = tree.query(np.column_stack([gx[m], gy[m]]), k=1, workers=-1)
        out[key] = float(np.nanmedian(years[np.asarray(idx, dtype=int)]))
    print(f"  nearest-survey age filled for {len(out)} basins")
    return out


def _modal_chosen_gates(
    chosen_df: pd.DataFrame, pre2000_by: dict[str, bool]
) -> dict[str, str]:
    """Modal FG1/GL across ensemble beds after pre-2000 override; ties prefer GL."""
    beds = [c for c in ENSEMBLE_BEDS if c in chosen_df.columns]
    out: dict[str, str] = {}
    for _, row in chosen_df.iterrows():
        name = str(row["basin_name"]).strip()
        if not name:
            continue
        votes: list[str] = []
        for bed in beds:
            g = str(row.get(bed, "")).strip()
            if g not in ("FG1", "GL"):
                continue
            if pre2000_by.get(_norm_name(name), False) and g == "GL":
                g = "FG1"
            votes.append(g)
        if not votes:
            continue
        counts = Counter(votes)
        out[_norm_name(name)] = max(
            counts.keys(), key=lambda g: (counts[g], g == "GL")
        )
    return out


def _highlight_cells(
    *,
    pre2000: bool,
    chosen_gate: str,
    fg1_ok: bool,
    s_fg1: float,
    s_gl: float,
) -> list[dict[str, str]]:
    """Corner marks: grey = lowest σ_D/D; black = survey-age override on the year cell."""
    if not fg1_ok:
        return [{"key": "GL_sigma_d", "style": "unc"}]
    if pre2000:
        out: list[dict[str, str]] = [{"key": "age", "style": "age"}]
        if np.isfinite(s_fg1) and np.isfinite(s_gl):
            lowest = "FG1_sigma_d" if s_fg1 <= s_gl else "GL_sigma_d"
            out.append({"key": lowest, "style": "unc"})
        return out
    if chosen_gate == "FG1":
        return [{"key": "FG1_sigma_d", "style": "unc"}]
    if chosen_gate == "GL":
        return [{"key": "GL_sigma_d", "style": "unc"}]
    return []


def _gate_basin_thickness_and_speed(
    fields_path: Path,
    masks_path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Basin names plus flux-weighted thickness and thickness-weighted speed.

    Thickness uses flux weights H·V·dx. Speed uses thickness weights H·dx only
    (not H·V·dx), so the mean is not pulled toward the single fastest pixels by
    a second factor of V.
    """
    fields = np.load(fields_path)
    masks = np.load(masks_path, allow_pickle=True)
    names = [str(n) for n in masks["basin_names"]]
    mask = masks["mask"].astype(bool)
    dx = fields["dx"]
    H, _ = _ensemble_thickness_fields(fields)
    speed = np.hypot(fields["veast_ref"], fields["vnorth_ref"])
    n = len(names)
    H_mean = np.full(n, np.nan, dtype=float)
    V_mean = np.full(n, np.nan, dtype=float)
    for i in range(n):
        m = mask[i]
        flux_w = H * speed * dx
        thick_w = H * dx
        H_mean[i] = _weighted_mean(H, flux_w, m)
        V_mean[i] = _weighted_mean(speed, thick_w, m)
    return names, H_mean, V_mean


def _ensemble_relative_discharge_uncertainty(gate: str) -> dict[str, float]:
    """Ensemble-mean combined-temporal σ_D/D (%) per basin for one gate."""
    frames: list[pd.Series] = []
    for bed in ENSEMBLE_BEDS:
        if gate == "FG1":
            path = DATA_DIR / f"gardner_FG1_{bed}_discharge_uncertainty_fractions.csv"
        else:
            path = (
                DATA_DIR / f"grounding_line_{bed}_discharge_uncertainty_fractions.csv"
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, low_memory=False)
        df = df.loc[df["basin_set"] == "MEaSUREs_glacier_basins", ["basin_name", UNC_COL]]
        s = df.set_index(df["basin_name"].map(_norm_name))[UNC_COL].astype(float)
        s = s[~s.index.duplicated(keep="first")]
        frames.append(s)
    mean_frac = pd.concat(frames, axis=1).mean(axis=1) * 100.0
    return {str(k): float(v) for k, v in mean_frac.items()}


def _median_distance_to_any_survey_km() -> dict[str, float]:
    """Median distance from GL gate points to the nearest Bedmap survey (any era)."""
    print("Computing median GL distance to nearest Bedmap survey (any era)...")
    if not SURVEY_YEAR_POINTS.is_file():
        raise FileNotFoundError(f"Missing {SURVEY_YEAR_POINTS}")
    pts = np.load(SURVEY_YEAR_POINTS)
    tree = cKDTree(pts["xy"])
    fields = np.load(GATE_FIELDS_DIR / "grounding_line_gate_fields.npz")
    masks = np.load(
        GATE_MASK_DIR / "grounding_line_MEaSUREs_glacier_basins_gate_masks.npz",
        allow_pickle=True,
    )
    gx = fields["gate_x"]
    gy = fields["gate_y"]
    print(f"  querying {gx.size:,} GL points against {len(pts['xy']):,} survey points...")
    dist_m, _ = tree.query(np.column_stack([gx, gy]), k=1, workers=-1)
    dist_km = dist_m / 1000.0
    names = [str(n) for n in masks["basin_names"]]
    mask = masks["mask"].astype(bool)
    out: dict[str, float] = {}
    for i, name in enumerate(names):
        m = mask[i]
        if not np.any(m):
            continue
        out[_norm_name(name)] = float(np.nanmedian(dist_km[m]))
    print(f"  distance available for {len(out)} basins")
    return out


def _build_metric_table() -> pd.DataFrame:
    print("Loading flux-/thickness-weighted gate thickness and speed...")
    fg1_names, fg1_H, fg1_V = _gate_basin_thickness_and_speed(
        GATE_FIELDS_DIR / "gardner_FG1_gate_fields.npz",
        GATE_MASK_DIR / "gardner_FG1_MEaSUREs_glacier_basins_gate_masks.npz",
    )
    gl_names, gl_H, gl_V = _gate_basin_thickness_and_speed(
        GATE_FIELDS_DIR / "grounding_line_gate_fields.npz",
        GATE_MASK_DIR / "grounding_line_MEaSUREs_glacier_basins_gate_masks.npz",
    )
    if fg1_names != gl_names:
        raise ValueError("FG1 and GL basin name lists differ")

    print("Loading ensemble-mean combined-temporal relative discharge uncertainty...")
    fg1_sigma = _ensemble_relative_discharge_uncertainty("FG1")
    gl_sigma = _ensemble_relative_discharge_uncertainty("GL")

    age = pd.read_csv(DATA_DIR / "bedmap_survey_age_summary.csv", low_memory=False)
    age_by = {_norm_name(r["basin_name"]): r for _, r in age.iterrows()}
    age_year_by = _basin_dominant_era_median_years(age_by)

    chosen_df = pd.read_csv(
        DATA_DIR / "flux_gate_choice_by_thickness.csv",
        low_memory=False,
    )
    sheet_by = {
        _norm_name(r["basin_name"]): REGION_TO_SHEET.get(str(r["region"]).strip(), "")
        for _, r in chosen_df.iterrows()
    }
    pre2000_by = {
        _norm_name(r["basin_name"]): bool(_is_pre2000_dominant(r))
        for _, r in age.iterrows()
    }
    modal_gate = _modal_chosen_gates(chosen_df, pre2000_by)

    # Provisional ages, then fill basins with no near-GL line age from the
    # nearest survey to the GL gate (5 km Bedmap year-point cache).
    provisional_age: dict[str, float] = {}
    missing_age_keys: list[str] = []
    for name in fg1_names:
        key = _norm_name(name)
        arow = age_by.get(key)
        if key in age_year_by:
            provisional_age[key] = age_year_by[key]
        elif arow is not None:
            era = _dominant_era(arow)
            if era is not None:
                provisional_age[key] = ERA_YEAR[era]
            else:
                missing_age_keys.append(key)
        else:
            missing_age_keys.append(key)
    age_fill = _nearest_survey_years_for_basins(missing_age_keys)
    for key, val in age_fill.items():
        provisional_age[key] = val

    rows = []
    n_rule = 0
    n_rule_differs_from_modal = 0
    for i, name in enumerate(fg1_names):
        key = _norm_name(name)
        arow = age_by.get(key)
        pre = bool(arow is not None and _is_pre2000_dominant(arow))
        age_year = provisional_age.get(key, float("nan"))
        modal = modal_gate.get(key)
        if modal not in ("FG1", "GL"):
            continue

        s_fg1 = fg1_sigma.get(key, float("nan"))
        s_gl = gl_sigma.get(key, float("nan"))
        fg1_ok = bool(
            np.isfinite(fg1_H[i]) and np.isfinite(fg1_V[i]) and np.isfinite(s_fg1)
        )
        # Figure gate colour/strip must match the green-row comparison so the
        # FG1↔GL flip in group (a) is contiguous (no interleaving).
        if not fg1_ok:
            gate = "GL"
            pre = False
        elif pre:
            gate = "FG1"
        elif np.isfinite(s_fg1) and np.isfinite(s_gl):
            # Same rule as per-bed choice, applied to ens-mean σ shown here.
            gate = "FG1" if s_fg1 <= s_gl else "GL"
            n_rule += 1
            if gate != modal:
                n_rule_differs_from_modal += 1
        else:
            gate = modal

        rows.append(
            {
                "basin_name": name,
                "basin_name_norm": key,
                "chosen_gate": gate,
                "ice_sheet": sheet_by.get(key, ""),
                "pre2000_dominant": pre,
                "fg1_available": fg1_ok,
                "highlights": _highlight_cells(
                    pre2000=pre,
                    chosen_gate=gate,
                    fg1_ok=fg1_ok,
                    s_fg1=s_fg1,
                    s_gl=s_gl,
                ),
                "FG1_H": fg1_H[i],
                "GL_H": gl_H[i],
                "FG1_V": fg1_V[i],
                "GL_V": gl_V[i],
                "FG1_sigma_d": s_fg1,
                "GL_sigma_d": s_gl,
                "age": age_year,
            }
        )
    if n_rule:
        print(
            f"  rule-based figure gate uses ens-mean σ_D/D; differs from modal "
            f"per-bed choice for {n_rule_differs_from_modal}/{n_rule} basins"
        )
    df = pd.DataFrame(rows)
    return _order_basin_columns(df)


def _order_basin_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ice sheet (WAIS→APIS→EAIS); within each, rule-based then age override.

    Rule-based and age-override blocks both sort by FG1−GL ens-mean σ so
    lowest-σ outlines flip cleanly; override uses age as a secondary key.
    Basins not covered by FG1 sit at the GL end of the rule block.
    """
    parts: list[pd.DataFrame] = []
    known = set(SHEET_ORDER)
    sheet_seq = list(SHEET_ORDER) + sorted(
        {s for s in df["ice_sheet"].unique() if s and s not in known}
    )
    for sheet in sheet_seq:
        sub = df.loc[df["ice_sheet"] == sheet].copy()
        if sub.empty:
            continue
        override = sub["pre2000_dominant"].to_numpy(dtype=bool)
        g_a = sub.loc[~override].copy()
        g_b = sub.loc[override].copy()
        if not g_a.empty:
            diff = (
                g_a["FG1_sigma_d"].to_numpy(dtype=float)
                - g_a["GL_sigma_d"].to_numpy(dtype=float)
            )
            diff = np.where(g_a["fg1_available"].to_numpy(dtype=bool), diff, np.inf)
            g_a = g_a.assign(_sigma_diff=diff).sort_values(
                ["_sigma_diff", "basin_name"],
                ascending=[True, True],
                kind="mergesort",
                na_position="last",
            )
            g_a["column_group"] = "rule"
            parts.append(g_a)
        if not g_b.empty:
            # Same FG1−GL sort as the rule block so dashed lowest-σ outlines
            # form a clean FG1→GL flip (age kept as a secondary key).
            diff_b = (
                g_b["FG1_sigma_d"].to_numpy(dtype=float)
                - g_b["GL_sigma_d"].to_numpy(dtype=float)
            )
            g_b = g_b.assign(_sigma_diff=diff_b).sort_values(
                ["_sigma_diff", "age", "basin_name"],
                ascending=[True, True, True],
                kind="mergesort",
                na_position="last",
            )
            g_b["column_group"] = "override"
            parts.append(g_b)
    out = pd.concat(parts, ignore_index=True)
    return out.drop(columns=["_sigma_diff"], errors="ignore")


def _row_clim(values: np.ndarray, key: str) -> tuple[float, float]:
    """Colour limits: start at 0 (except calendar year); vmax from robust max."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    if key == "age":
        return YEAR_VMIN, YEAR_VMAX
    if key in ("FG1_sigma_d", "GL_sigma_d"):
        return UNC_VMIN, UNC_VMAX
    pct = 98.0
    hi = float(np.nanpercentile(finite, pct))
    if not np.isfinite(hi) or hi <= 0.0:
        hi = float(np.nanmax(finite))
    if not np.isfinite(hi) or hi <= 0.0:
        hi = 1.0
    # Snap clim high to a round ceiling so ticks land on clean values, but only
    # if that does not inflate the scale by more than ~25%.
    nice = _nice_ceil(hi)
    if nice <= hi * 1.25:
        hi = nice
    return 0.0, hi


def _nice_ceil(x: float) -> float:
    """Ceil x to a round colour-limit value."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    exp = 10 ** np.floor(np.log10(x))
    for m in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0):
        cand = m * exp
        if cand >= x - 1e-9:
            return float(cand)
    return float(10.0 * exp)


def _nice_step(span: float, target_intervals: int) -> float:
    """Round step size for ~target_intervals across span."""
    if not np.isfinite(span) or span <= 0:
        return 1.0
    raw = span / max(target_intervals, 1)
    exp = 10 ** np.floor(np.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * exp >= raw - 1e-12:
            return float(m * exp)
    return float(10.0 * exp)


def _linear_ticks(vmin: float, vmax: float, n: int = 4) -> tuple[list[float], list[str]]:
    """Evenly spaced linear ticks on a nice step (e.g. 0, 5, 10)."""
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return [0.0, 1.0], ["0", "1"]
    step = _nice_step(vmax - vmin, n - 1)
    ticks = [float(t) for t in np.arange(vmin, vmax + 0.5 * step, step) if t <= vmax + 1e-9]
    if not ticks:
        ticks = [float(vmin)]
    if abs(ticks[-1] - vmax) > 0.25 * step:
        ticks.append(float(vmax))
    elif ticks[-1] < vmax:
        ticks[-1] = float(vmax)
    if ticks[0] > vmin:
        ticks.insert(0, float(vmin))
    labels = []
    for t in ticks:
        if abs(t - round(t)) < 1e-6:
            labels.append(f"{t:.0f}")
        else:
            labels.append(f"{t:.1f}".rstrip("0").rstrip("."))
    return ticks, labels


# Paired FG1/GL rows share one colour scale / colourbar.
_ROW_GROUPS: tuple[tuple[tuple[int, ...], str, str], ...] = (
    ((0, 1), "m", "Blues"),
    ((2, 3), "m yr$^{-1}$", "Purples"),
    ((4, 5), "%", "Greens"),
    ((6,), "year", "YlGnBu"),
)


def _plot_heatmap(df: pd.DataFrame) -> None:
    """Portrait layout: basins on y, metrics as columns."""
    n_basins = len(df)
    n_metrics = len(ROW_SPECS)
    gates = df["chosen_gate"].tolist()
    sheets = df["ice_sheet"].tolist()
    highlights = df["highlights"].tolist()
    groups = df["column_group"].tolist()
    names = df["basin_name"].tolist()

    sheet_breaks: list[int] = []
    rule_override_breaks: list[int] = []
    sheet_spans: list[tuple[str, float, float]] = []
    start_sheet = 0
    prev_group = groups[0]
    for i in range(1, n_basins + 1):
        if i == n_basins or sheets[i] != sheets[start_sheet]:
            sheet_spans.append((sheets[start_sheet], float(start_sheet), float(i)))
            if i < n_basins:
                sheet_breaks.append(i)
                start_sheet = i
                prev_group = groups[i]
        elif groups[i] != prev_group:
            rule_override_breaks.append(i)
            prev_group = groups[i]

    fig_w = 9.5
    fig_h = max(16.0, 0.078 * n_basins + 2.8)
    fig = plt.figure(figsize=(fig_w, fig_h))
    # Flat gridspec with small spacers so multi-line headers do not overlap.
    # Pair gap is identical for thickness, velocity, and uncertainty.
    pair_gap = 0.012  # same GL↔FG1 gap for thickness, velocity, uncertainty
    group_gap = 0.018  # between thickness / velocity / uncertainty / age groups
    slot_metrics: list[int | None] = []
    width_ratios: list[float] = []
    for gi, (idxs, _unit, _cmap_name) in enumerate(_ROW_GROUPS):
        if gi > 0:
            slot_metrics.append(None)
            width_ratios.append(group_gap)
        for li, i in enumerate(idxs):
            if li > 0:
                slot_metrics.append(None)
                width_ratios.append(pair_gap)
            slot_metrics.append(i)
            width_ratios.append(0.25)
    # width_ratios are relative within left..right, so scaling every metric
    # column equally does nothing unless the gridspec span shrinks too.
    # Reference layout: metric ratio 0.5 with right=0.80; keep spacer absolute
    # widths and make metric columns match the 0.25 ratio.
    _gs_left = 0.02
    _ref_metric_w = 0.5
    _ref_right = 0.80
    _n_metric = sum(m is not None for m in slot_metrics)
    _ratio_sum = float(sum(width_ratios))
    _ref_ratio_sum = _ratio_sum + _n_metric * (_ref_metric_w - 0.25)
    _gs_right = _gs_left + (_ref_right - _gs_left) * (_ratio_sum / _ref_ratio_sum)
    gs = fig.add_gridspec(
        1,
        len(slot_metrics),
        width_ratios=width_ratios,
        # Keep wspace at 0 — spacer columns alone set the gaps; wspace would
        # add extra whitespace on both sides of every spacer.
        wspace=0.0,
        left=_gs_left,
        right=_gs_right,
        top=0.75,
        bottom=0.07,
    )

    norms: dict[int, Normalize] = {}
    cmaps: dict[int, LinearSegmentedColormap] = {}
    for idxs, _unit, cmap_name in _ROW_GROUPS:
        keys = [ROW_SPECS[i][2] for i in idxs]
        vals = np.concatenate([df[k].to_numpy(dtype=float) for k in keys])
        vmin, vmax = _row_clim(vals, keys[0])
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = _cmap_no_white(cmap_name)
        for i in idxs:
            norms[i] = norm
            cmaps[i] = cmap

    axes: list = []
    ax0 = None
    col_axes: dict[int, object] = {}
    tri_marks: list[tuple[object, int, str]] = []
    for slot, metric_i in enumerate(slot_metrics):
        if metric_i is None:
            continue
        col_axes[metric_i] = fig.add_subplot(gs[slot], sharey=ax0)
        if ax0 is None:
            ax0 = col_axes[metric_i]

    # y=0 at top so first basin (WAIS…) reads top → bottom.
    for i, (label, _unit, key, _cmap_name) in enumerate(ROW_SPECS):
        ax = col_axes[i]
        vals = df[key].to_numpy(dtype=float)
        data = np.ma.masked_invalid(vals.reshape(-1, 1))
        im = ax.imshow(
            data,
            aspect="auto",
            cmap=cmaps[i],
            norm=norms[i],
            interpolation="nearest",
            extent=(0, 1, n_basins, 0),
            origin="upper",
            zorder=1,
        )
        for j in range(n_basins):
            ax.add_patch(
                Rectangle(
                    (0.0, j),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor=_CELL_EDGE,
                    linewidth=_CELL_LW,
                    zorder=4,
                    clip_on=True,
                )
            )
        for j, cell_hs in enumerate(highlights):
            for h in cell_hs:
                if h.get("key") != key:
                    continue
                colour = _TRI_AGE if h.get("style") == "age" else _TRI_UNC
                tri_marks.append((ax, j, colour))
        for y in rule_override_breaks:
            ax.axhline(y, color="0.45", lw=0.5, zorder=5)
        for y in sheet_breaks:
            ax.axhline(y, color="0.15", lw=1.0, zorder=5)
        ax.set_xlim(0, 1)
        ax.set_ylim(n_basins, 0)
        ax.set_xticks([])
        ax.tick_params(axis="x", length=0, labeltop=False, labelbottom=False)
        ax.tick_params(axis="y", labelleft=False, length=0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        axes.append((ax, im, key))

    first_pos = axes[0][0].get_position()
    last_pos = axes[-1][0].get_position()
    strip_w = 0.016
    strip_gap = 0.005
    # Ice sheet is the first data column (left of metrics); selected gate stays
    # after the age column on the right.
    sheet_ax = fig.add_axes(
        [first_pos.x0 - strip_gap - strip_w, first_pos.y0, strip_w, first_pos.height]
    )
    gate_ax = fig.add_axes(
        [last_pos.x1 + strip_gap, first_pos.y0, strip_w, first_pos.height]
    )
    for j, sheet in enumerate(sheets):
        sheet_ax.add_patch(
            Rectangle(
                (0.0, j),
                1.0,
                1.0,
                facecolor=SHEET_COLOR.get(sheet, _NAN_COLOR),
                edgecolor=_CELL_EDGE,
                linewidth=_CELL_LW,
                clip_on=True,
            )
        )
    for j, gate in enumerate(gates):
        gate_ax.add_patch(
            Rectangle(
                (0.0, j),
                1.0,
                1.0,
                facecolor=COLOR_FG1 if gate == "FG1" else COLOR_GL,
                edgecolor=_CELL_EDGE,
                linewidth=_CELL_LW,
                clip_on=True,
            )
        )
    # Strip titles as figure text (narrow axes can't hold horizontal labels).
    for sax in (sheet_ax, gate_ax):
        sax.set_xlim(0, 1)
        sax.set_ylim(n_basins, 0)
        sax.set_xticks([])
        sax.tick_params(axis="y", labelleft=False, length=0)
        for spine in sax.spines.values():
            spine.set_linewidth(0.5)
        for y in rule_override_breaks:
            sax.axhline(y, color="0.45", lw=0.5, zorder=5)
        for y in sheet_breaks:
            sax.axhline(y, color="0.15", lw=1.0, zorder=5)

    # Basin names left-aligned, flush against the ice-sheet strip.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _probe = fig.text(0, 0, "", fontsize=3.6, fontweight="medium")
    max_w_px = 0.0
    for name in names:
        _probe.set_text(str(name))
        max_w_px = max(max_w_px, _probe.get_window_extent(renderer).width)
    _probe.remove()
    pad_px = 3.0
    label_w = (max_w_px + pad_px) / (fig.get_figwidth() * fig.dpi)
    sheet_pos = sheet_ax.get_position()
    # Shift the whole block right so names fit left of the ice-sheet strip.
    shift = max(0.0, label_w + 0.004 - sheet_pos.x0)
    if shift > 0:
        for ax, _im, _key in axes:
            pos = ax.get_position()
            ax.set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])
        for sax in (sheet_ax, gate_ax):
            pos = sax.get_position()
            sax.set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])
        sheet_pos = sheet_ax.get_position()
    label_ax = fig.add_axes(
        [sheet_pos.x0 - label_w, sheet_pos.y0, label_w, sheet_pos.height]
    )
    label_ax.set_xlim(0, 1)
    label_ax.set_ylim(n_basins, 0)
    label_ax.set_xticks([])
    label_ax.set_yticks([])
    for spine in label_ax.spines.values():
        spine.set_visible(False)
    for j, (name, gate) in enumerate(zip(names, gates)):
        label_ax.text(
            0.0,
            j + 0.5,
            name,
            ha="left",
            va="center",
            fontsize=3.6,
            color=COLOR_FG1 if gate == "FG1" else COLOR_GL,
            fontweight="medium",
            clip_on=False,
            zorder=3,
        )

    # Full-width row guides on a transparent overlay (names → gate).
    lab_pos = label_ax.get_position()
    gate_pos = gate_ax.get_position()
    grid_ax = fig.add_axes(
        [
            lab_pos.x0,
            lab_pos.y0,
            gate_pos.x1 - lab_pos.x0,
            lab_pos.height,
        ]
    )
    grid_ax.set_zorder(8)
    grid_ax.set_facecolor("none")
    grid_ax.patch.set_visible(False)
    grid_ax.set_xlim(0.0, 1.0)
    grid_ax.set_ylim(n_basins, 0)
    grid_ax.set_xticks([])
    grid_ax.set_yticks([])
    for spine in grid_ax.spines.values():
        spine.set_visible(False)
    for j in range(n_basins + 1):
        grid_ax.axhline(j, color=(0.0, 0.0, 0.0, 0.40), lw=0.35, zorder=1)
    for y in rule_override_breaks:
        grid_ax.axhline(y, color="0.45", lw=0.55, zorder=2)
    for y in sheet_breaks:
        grid_ax.axhline(y, color="0.15", lw=1.0, zorder=3)

    # Equilateral left-edge triangles on the overlay (above row guides).
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_grid = grid_ax.transData.inverted()
    for ax, j, colour in tri_marks:
        bbox = ax.get_window_extent(renderer=renderer)
        dx_px = max(float(bbox.width), 1.0)
        dy_px = max(float(bbox.height) / float(n_basins), 1.0)
        verts_ax = _equilateral_left_edge_triangle(
            float(j), dx_px=dx_px, dy_px=dy_px
        )
        verts_disp = ax.transData.transform(verts_ax)
        verts_grid = inv_grid.transform(verts_disp)
        grid_ax.add_patch(
            Polygon(
                verts_grid,
                closed=True,
                facecolor=colour,
                edgecolor="none",
                zorder=5,
                clip_on=False,
            )
        )

    # One header row: Ice sheet / Selected gate / metric titles share the same y.
    # Colourbars sit just above that row (shrink=0.75).
    inv_fig = fig.transFigure.inverted()
    axes_top = max(
        sheet_ax.get_position().y1,
        gate_ax.get_position().y1,
        max(ax.get_position().y1 for ax, _im, _key in axes),
    )
    header_y = axes_top + 0.006
    header_artists = []
    for sax, top_label in (
        (sheet_ax, "Ice\nsheet"),
        (gate_ax, "Selected\ngate"),
    ):
        pos = sax.get_position()
        header_artists.append(
            fig.text(
                pos.x0 + 0.5 * pos.width,
                header_y,
                top_label,
                ha="center",
                va="bottom",
                fontsize=5.5,
                linespacing=0.9,
                transform=fig.transFigure,
                clip_on=False,
                zorder=20,
            )
        )
    label_by_key = {key: lab for lab, _unit, key, _cmap in ROW_SPECS}
    for ax, _im, key in axes:
        pos = ax.get_position()
        header_artists.append(
            fig.text(
                pos.x0 + 0.5 * pos.width,
                header_y,
                label_by_key[key],
                ha="center",
                va="bottom",
                fontsize=5.4,
                linespacing=0.92,
                transform=fig.transFigure,
                clip_on=False,
                zorder=20,
            )
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    header_top = header_y
    for artist in header_artists:
        bb = artist.get_window_extent(renderer=renderer)
        header_top = max(header_top, float(inv_fig.transform((0.0, bb.y1))[1]))

    cbar_height = 0.0045
    cbar_shrink = 0.75
    # Tick labels sit under the bar; small gap above the shared header row.
    cbar_bottom = header_top + 0.018
    colorbars = []
    for idxs, unit, _cmap_name in _ROW_GROUPS:
        left_pos = axes[idxs[0]][0].get_position()
        right_pos = axes[idxs[-1]][0].get_position()
        full_w = right_pos.x1 - left_pos.x0
        cbar_width = full_w * cbar_shrink
        cbar_left = left_pos.x0 + 0.5 * (full_w - cbar_width)
        cax = fig.add_axes(
            [cbar_left, cbar_bottom, cbar_width, cbar_height]
        )
        im = axes[idxs[0]][1]
        keys = [ROW_SPECS[i][2] for i in idxs]
        vals = np.concatenate([df[k].to_numpy(dtype=float) for k in keys])
        finite = vals[np.isfinite(vals)]
        vmin = float(norms[idxs[0]].vmin)
        vmax = float(norms[idxs[0]].vmax)
        has_under = bool(finite.size and np.any(finite < vmin))
        has_over = bool(finite.size and np.any(finite > vmax))
        if has_under and has_over:
            extend = "both"
        elif has_under:
            extend = "min"
        elif has_over:
            extend = "max"
        else:
            extend = "neither"
        cmap = cmaps[idxs[0]]
        if has_under:
            cmap.set_under(cmap(0.0))
        if has_over:
            cmap.set_over(cmap(1.0))
        cb = fig.colorbar(
            im,
            cax=cax,
            orientation="horizontal",
            extend=extend,
            extendfrac=0.08,
            extendrect=False,
        )
        cb.ax.tick_params(labelsize=5, length=2, pad=1)
        key0 = ROW_SPECS[idxs[0]][2]
        if key0 == "age":
            ticks = [1990, 2000, 2010, 2020]
            labels = None
        elif key0 in ("FG1_sigma_d", "GL_sigma_d"):
            ticks = [0, 25, 50]
            labels = [f"{t:.0f}" for t in ticks]
        else:
            ticks, labels = _linear_ticks(vmin, vmax, n=4)
        cb.set_ticks(ticks)
        if key0 == "age":
            # Decade ticks at 2000/2010; labels only at 1990 and 2020.
            cb.ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(
                    lambda x, _pos: f"{x:.0f}" if abs(x - 1990) < 0.5 or abs(x - 2020) < 0.5 else ""
                )
            )
        else:
            cb.set_ticklabels(labels)
        cb.set_label(unit, fontsize=6.5, labelpad=1)
        cb.ax.xaxis.set_label_position("top")
        cb.ax.xaxis.set_ticks_position("bottom")
        colorbars.append(cb)
    # Legends above the colourbar unit labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cbar_block_top = max(cb.ax.get_position().y1 for cb in colorbars)
    for cb in colorbars:
        label = cb.ax.xaxis.label
        if label.get_text():
            bb = label.get_window_extent(renderer=renderer)
            cbar_block_top = max(
                cbar_block_top, float(inv_fig.transform((0.0, bb.y1))[1])
            )
    leg_y = cbar_block_top + 0.012
    grid_x0 = sheet_ax.get_position().x0
    grid_x1 = gate_ax.get_position().x1
    grid_w = grid_x1 - grid_x0
    tri_unc = Polygon(
        [[0.0, 1.0], [0.0, 0.0], [0.866, 0.5]],
        closed=True,
        facecolor=_TRI_UNC,
        edgecolor="none",
        label="Lowest relative\ndischarge uncertainty",
    )
    tri_age = Polygon(
        [[0.0, 1.0], [0.0, 0.0], [0.866, 0.5]],
        closed=True,
        facecolor=_TRI_AGE,
        edgecolor="none",
        label="Survey age\noverride",
    )
    tri_handler = HandlerPatch(patch_func=_legend_equilateral_triangle)
    # Keep both legends within the grid width.
    sheet_fs, gate_fs = 6.0, 5.6
    sheet_title_fs, gate_title_fs = 7.0, 7.0
    gate_colspace, gate_pad, gate_ncol = 0.7, 0.35, 3
    handlelength, handletextpad = 1.0, 0.3
    leg_sheet = None
    leg_gate = None
    for attempt in range(10):
        if leg_sheet is not None:
            leg_sheet.remove()
        if leg_gate is not None:
            leg_gate.remove()
        leg_sheet = fig.legend(
            handles=[
                Patch(
                    facecolor=COLOR_WAIS, edgecolor="0.5", linewidth=0.4, label="WAIS"
                ),
                Patch(
                    facecolor=COLOR_EAIS, edgecolor="0.5", linewidth=0.4, label="EAIS"
                ),
                Patch(
                    facecolor=COLOR_APIS, edgecolor="0.5", linewidth=0.4, label="APIS"
                ),
            ],
            loc="lower left",
            bbox_to_anchor=(grid_x0, leg_y),
            bbox_transform=fig.transFigure,
            ncol=3,
            frameon=True,
            fancybox=False,
            edgecolor="0.35",
            fontsize=sheet_fs,
            title="Ice sheet",
            title_fontsize=sheet_title_fs,
            handlelength=handlelength,
            handletextpad=handletextpad,
            borderaxespad=0.0,
            borderpad=0.35,
        )
        leg_sheet.get_frame().set_linewidth(0.7)
        leg_sheet.get_frame().set_facecolor("white")
        fig.add_artist(leg_sheet)
        leg_gate = fig.legend(
            handles=[
                Patch(facecolor=COLOR_FG1, edgecolor="none", label="FG1"),
                Patch(facecolor=COLOR_GL, edgecolor="none", label="GL"),
                tri_unc,
                tri_age,
                Patch(
                    facecolor=_NAN_COLOR,
                    edgecolor="none",
                    label="Not covered\nby FG1",
                ),
            ],
            loc="lower right",
            bbox_to_anchor=(grid_x1, leg_y),
            bbox_transform=fig.transFigure,
            ncol=gate_ncol,
            frameon=True,
            fancybox=False,
            edgecolor="0.35",
            fontsize=gate_fs,
            title="Selected gate",
            title_fontsize=gate_title_fs,
            columnspacing=gate_colspace,
            handlelength=handlelength,
            handletextpad=handletextpad,
            borderaxespad=0.0,
            borderpad=gate_pad,
            handler_map={tri_unc: tri_handler, tri_age: tri_handler},
        )
        leg_gate.get_frame().set_linewidth(0.7)
        leg_gate.get_frame().set_facecolor("white")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        sheet_bb = leg_sheet.get_window_extent(renderer=renderer)
        gate_bb = leg_gate.get_window_extent(renderer=renderer)
        sheet_x0 = float(inv_fig.transform((sheet_bb.x0, 0.0))[0])
        sheet_x1 = float(inv_fig.transform((sheet_bb.x1, 0.0))[0])
        gate_x0 = float(inv_fig.transform((gate_bb.x0, 0.0))[0])
        gate_x1 = float(inv_fig.transform((gate_bb.x1, 0.0))[0])
        fits = (
            sheet_x0 >= grid_x0 - 1e-3
            and gate_x1 <= grid_x1 + 1e-3
            and sheet_x1 <= gate_x0 - 0.003
        )
        if fits:
            break
        if attempt == 3 and gate_ncol == 3:
            gate_ncol = 2
        sheet_fs *= 0.9
        gate_fs *= 0.9
        sheet_title_fs *= 0.9
        gate_title_fs *= 0.9
        gate_colspace = max(0.35, gate_colspace * 0.88)
        gate_pad = max(0.2, gate_pad * 0.88)
        handlelength = max(0.7, handlelength * 0.92)
        handletextpad = max(0.2, handletextpad * 0.92)


# Draw the figure.
print("Building metric table...")
df = _build_metric_table()
print(
    f"Basins: {len(df)} "
    f"(rule={int((df['column_group'] == 'rule').sum())}, "
    f"override={int((df['column_group'] == 'override').sum())}, "
    f"not_covered_by_fg1={int((~df['fg1_available']).sum())}; "
    + ", ".join(
        f"{s}={int((df['ice_sheet'] == s).sum())}" for s in SHEET_ORDER
    )
    + ")"
)
print("Drawing figure...")
_plot_heatmap(df)

out_dir = paths.OUTPUTS
(out_dir / "png").mkdir(parents=True, exist_ok=True)
plt.savefig(
    out_dir / "png" / "figA1.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.12,
)
print(f"Wrote {out_dir}/png/figA1.png")
plt.close("all")
