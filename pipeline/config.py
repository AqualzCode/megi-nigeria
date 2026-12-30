"""Shared settings for the MEGI Nigeria pilot."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OPEN = ROOT / "data" / "open"
DOCS = ROOT / "docs"
for p in (RAW, OPEN, DOCS):
    p.mkdir(parents=True, exist_ok=True)
SURVEY = "NG2024DHS"
ISO3 = "NGA"
SEED = 42
