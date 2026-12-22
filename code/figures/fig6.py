#!/usr/bin/env python3
"""Figure 6: airborne survey thickness at the flux gates compared with Bedmap3 and BedMachine v4."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amb.survey_thickness import write_fig6

if __name__ == "__main__":
    raise SystemExit(0 if write_fig6() else 1)
