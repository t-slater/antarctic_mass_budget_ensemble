"""Structured ensemble members from curated discharge / SMB / MB CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import constants as C
from . import gates
from . import paths
from . import series
from .util import sheet_of


class Data:
    def __init__(self, repo: Path | None = None, smb_sources: list[str] | None = None):
        self.repo = Path(repo) if repo else paths.REPO_ROOT
        smb_sources = list(smb_sources or C.SMB_SOURCES)
        self.region, self.subregion, self.gate, self.codes, _ = gates.load_gates_and_maps(
            self.repo
        )
        mb_dir = self.repo / "data/mass_balance"
        d_dir = self.repo / "data/discharge"
        s_dir = self.repo / "data/smb"
        self.smb = {s: series.load_series(s_dir / f"{s}_smb.csv") for s in smb_sources}
        self.smb_u = {
            s: series.load_series(s_dir / f"{s}_smb_uncertainty.csv") for s in smb_sources
        }
        self.mb, self.mb_u, self.d, self.d_u = {}, {}, {}, {}
        for t in C.ENSEMBLE_THICKNESS_SOURCES:
            gl_d = series.load_series(d_dir / f"grounding_line_{t}_discharge.csv")
            gl_du = series.load_series(
                d_dir / f"grounding_line_{t}_discharge_uncertainty.csv"
            )
            for s in smb_sources:
                for g, pref in [("FG1", "gardner_FG1"), ("GL", "grounding_line")]:
                    k = (t, s, g)
                    self.mb[k] = series.load_series(
                        mb_dir / f"{pref}_{t}_{s}_mass_balance.csv"
                    )
                    self.mb_u[k] = series.load_series(
                        mb_dir / f"{pref}_{t}_{s}_mass_balance_uncertainty.csv"
                    )
                    if g == "GL":
                        self.d[k], self.d_u[k] = gl_d, gl_du
                    else:
                        self.d[k] = series.load_series(
                            d_dir / f"{pref}_{t}_{s}_discharge.csv"
                        )
                        self.d_u[k] = series.load_series(
                            d_dir / f"{pref}_{t}_{s}_discharge_uncertainty.csv"
                        )
        for s in smb_sources:
            k = ("smb_flux", s, None)
            self.mb[k] = series.load_series(mb_dir / f"smb_flux_{s}_mass_balance.csv")
            self.mb_u[k] = series.load_series(
                mb_dir / f"smb_flux_{s}_mass_balance_uncertainty.csv"
            )
            self.d[k] = series.load_series(d_dir / f"smb_flux_{s}_discharge.csv")
            self.d_u[k] = series.load_series(
                d_dir / f"smb_flux_{s}_discharge_uncertainty.csv"
            )


def basin_source(data: Data, b: str, bed: str, smb: str, gate_mode: str):
    if bed == "rignot":
        c = data.codes.get(b)
        if c in C.RIGNOT_BALANCE_FLUX_CODES and b in data.mb[("smb_flux", smb, None)]:
            return ("smb_flux", smb, None)
        bed = gates.rignot_source_for_basin(c)
        if bed == "smb_flux":
            bed = C.RIGNOT_FALLBACK_BED
    g = data.gate[b][bed] if gate_mode == "optimal" else gate_mode
    k = (bed, smb, g)
    if b not in data.mb[k]:
        k = (bed, smb, "GL" if g == "FG1" else "FG1")
    return k


def build_member(
    data: Data, bed: str, smb: str, gate_mode: str = "optimal"
) -> dict:
    years = np.arange(C.Y0, C.Y1 + 1)
    sheets = list(C.SHEETS)
    vars_ = ["mb", "d", "smb"]
    ann = {v: {s: np.zeros(years.size) for s in sheets} for v in vars_}
    cnt = {v: {s: np.zeros(years.size, int) for s in sheets} for v in vars_}
    u2 = {v: {s: 0.0 for s in sheets} for v in vars_}
    basins = {v: {} for v in vars_}
    gl_d = np.zeros(years.size)
    smb_years = np.isfinite(np.vstack(list(data.smb[smb].values()))).any(axis=0)
    for b in data.region:
        sh = sheet_of(data.region[b])
        if sh is None:
            continue
        k = basin_source(data, b, bed, smb, gate_mode)
        if b not in data.mb[k]:
            continue
        series_map = {
            "mb": (data.mb[k][b], data.mb_u[k].get(b)),
            "d": (data.d[k].get(b), data.d_u[k].get(b)),
            "smb": (data.smb[smb].get(b), data.smb_u[smb].get(b)),
        }
        for v, (x, u) in series_map.items():
            if x is None:
                continue
            x = np.where(smb_years, x, np.nan)
            basins[v][b] = x
            ok = np.isfinite(x)
            for s in (sh, "AIS"):
                ann[v][s][ok] += x[ok]
                cnt[v][s][ok] += 1
                if u is not None and np.isfinite(u[ok]).any():
                    u2[v][s] += float(np.nanmean(u[ok])) ** 2
        if k[2] == "GL" and series_map["d"][0] is not None:
            gl_d += np.where(np.isfinite(series_map["d"][0]), series_map["d"][0], 0.0)
    out = {"bed": bed, "src": smb, "basins": basins, "gl_d": gl_d}
    for v in vars_:
        out[v] = {s: np.where(cnt[v][s] > 0, ann[v][s], np.nan) for s in sheets}
        out[v + "_u"] = {s: float(np.sqrt(u2[v][s])) for s in sheets}
    return out
