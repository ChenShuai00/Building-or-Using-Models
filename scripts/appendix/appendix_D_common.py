"""Numerical cells shared by the Appendix D table builders."""

import argparse
from pathlib import Path
from dataclasses import dataclass
from math import isfinite


ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "data/results"
PAPERS = ROOT / "data/analysis/papers.csv"


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", type=Path, default=FROZEN,
                        help="Directory with the RQ CSVs and appendix/ diagnostics")
    parser.add_argument("--out", type=Path, default=ROOT / "generated/appendix",
                        help="Destination for the generated LaTeX files")
    args = parser.parse_args()
    args.results = args.results.resolve()
    args.out = args.out.resolve()
    if args.out.is_relative_to(ROOT / "data") or args.out.is_relative_to(args.results):
        parser.error("Choose an output directory outside the data directories.")
    return args


@dataclass(frozen=True)
class Estimate:
    value: float
    lo: float
    hi: float
    digits: int

    @property
    def significant(self):
        return self.lo > 0 or self.hi < 0


def est(value, lo, hi, digits=2, scale=100):
    """Convert the frozen coefficient and both bounds into the publication unit."""
    numbers = [float(item) * scale for item in (value, lo, hi)]
    if not all(map(isfinite, numbers)) or numbers[1] > numbers[2]:
        raise ValueError(f"Invalid coefficient or interval: {numbers}")
    return Estimate(*numbers, digits)
