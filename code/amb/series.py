"""Load annual glacier-basin series from ensemble CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import constants as C
from .util import normalize_basin_name


def load_annual_glacier_series(
    path: Path, y0: int, y1: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not path.is_file():
        return np.array([], dtype=int), {}
    df = pd.read_csv(path, header=None)
    names = df.iloc[1, 1:].astype(str).values
    t = pd.to_numeric(df.iloc[2:, 0], errors="coerce").to_numpy(dtype=float)
    V = df.iloc[2:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    years_i = np.floor(t).astype(int)
    mask = np.isfinite(t) & (years_i >= y0) & (years_i <= y1)
    years = years_i[mask]
    V = V[mask]
    grid = np.arange(y0, y1 + 1)
    out: dict[str, np.ndarray] = {}
    for j, name in enumerate(names):
        full = np.full(grid.size, np.nan)
        full[years - y0] = V[:, j]
        out[normalize_basin_name(name)] = full
    return grid, out


def load_series(path: Path) -> dict[str, np.ndarray]:
    """Annual series per basin on the C.Y0–C.Y1 grid (empty if the file is missing)."""
    return load_annual_glacier_series(path, C.Y0, C.Y1)[1]
