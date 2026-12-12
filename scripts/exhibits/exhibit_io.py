"""Paths and shared data conventions for Figures 2–5 and Tables 6–9."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPERS = ROOT / "data/analysis/papers.csv"
FROZEN = ROOT / "data/results"
RESULTS = FROZEN
OUT = ROOT / "generated/exhibits"


def configure(results, out):
    """Select a results run and an output tree before importing any renderers."""
    global RESULTS, OUT
    RESULTS, OUT = results.resolve(), out.resolve()
    if OUT.is_relative_to(ROOT / "data") or OUT.is_relative_to(RESULTS):
        raise ValueError("Choose an output path outside the input directories.")


def read_papers(columns):
    """Use raw fixed-effect keys, equivalent to Stata egen group() for grouping."""
    keys = {key + "_key": key for key in ("vy", "inst", "topic") if key in columns}
    names = {v: k for k, v in keys.items()}
    return pd.read_csv(PAPERS, usecols=[names.get(c, c) for c in columns],
                       keep_default_na=False, na_values=[""]).rename(columns=keys)
