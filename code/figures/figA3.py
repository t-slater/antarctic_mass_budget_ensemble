#!/usr/bin/env python3
"""Figure A3: airborne survey thickness across the grounded ice sheet compared with Bedmap3 and BedMachine v4."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amb.survey_thickness import write_figA3

if __name__ == "__main__":
    raise SystemExit(0 if write_figA3() else 1)
