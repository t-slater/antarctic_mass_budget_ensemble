"""Shared figure style.

Importing this module sets matplotlib to use Helvetica, including in math
text. It also provides unit strings, a number formatter and a panel-label
helper used by the figure scripts.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

_HELVETICA_TTC = Path("/System/Library/Fonts/Helvetica.ttc")


def _register_helvetica_faces() -> None:
    """Matplotlib only reads the first face of a .ttc, so bold/oblique Helvetica
    would silently fall back to regular. Extract those faces to temp .ttf files."""
    if not _HELVETICA_TTC.is_file():
        return
    from fontTools.ttLib import TTCollection

    out_dir = Path(tempfile.gettempdir()) / "tc_style_fonts"
    out_dir.mkdir(exist_ok=True)
    for i, font in enumerate(TTCollection(str(_HELVETICA_TTC)).fonts):
        name = font["name"].getDebugName(4)
        if name not in ("Helvetica Bold", "Helvetica Oblique", "Helvetica Bold Oblique"):
            continue
        path = out_dir / f"{name.replace(' ', '')}.ttf"
        if not path.is_file():
            font.save(str(path))
        font_manager.fontManager.addfont(str(path))


_register_helvetica_faces()

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold",
        "mathtext.sf": "Helvetica",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "savefig.dpi": 300,
    }
)

GT_YR = r"Gt yr$^{-1}$"
KG_M2_YR = r"kg m$^{-2}$ yr$^{-1}$"
M_YR = r"m yr$^{-1}$"

THIN_SPACE = "\u2009"
MINUS = "\u2212"


def fmt_int(x: float) -> str:
    """Integer with a thin space as the thousands separator and a true minus sign."""
    n = int(round(x))
    s = str(abs(n))
    if len(s) >= 5:
        groups = []
        while s:
            groups.append(s[-3:])
            s = s[:-3]
        s = THIN_SPACE.join(reversed(groups))
    return (MINUS if n < 0 else "") + s


def fmt_signed(x: float, fmt: str = ".0f") -> str:
    """Signed number with a true minus sign (e.g. +17, −13); values rounding to zero give '0'."""
    s = format(x, "+" + fmt)
    if float(s) == 0.0:
        return format(0.0, fmt)
    return s.replace("-", MINUS)


int_fmt = FuncFormatter(lambda x, p: fmt_int(x))


def panel_label(letter: str) -> str:
    """Panel label, e.g. '(a)'."""
    return f"({letter})"
