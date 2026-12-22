"""Small helpers."""
from __future__ import annotations

def normalize_basin_name(name: str) -> str:
    s = str(name).strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(s.split())


def sheet_of(region: str) -> str | None:
    r = str(region).strip().lower()
    if r in {"west", "wais"}:
        return "WAIS"
    if r in {"east", "eais"}:
        return "EAIS"
    if r in {"peninsula", "apis"}:
        return "APIS"
    return None
