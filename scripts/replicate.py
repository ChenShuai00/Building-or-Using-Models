"""Verify the frozen release, optionally refit in Stata, and rebuild the exhibits."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

import build_front
import check_models
import estimate

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/results"
SCRIPTS = ROOT / "scripts"


def integrity():
    expected = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed or missing release file: {name}")
    print(f"Verified {len(expected)} release checksums.", flush=True)


def compare(actual, reference):
    keys = ["rq", "spec", "outcome", "institution_fe", "institution", "term", "fit",
            "target", "block", "mediator", "year", "predictor", "last_year", "config",
            "sample", "variable", "channel", "modality", "no_funder", "no_modality"]
    ref = pd.read_csv(reference)
    new = pd.read_csv(actual)
    by = [k for k in keys if k in ref]
    if by:
        ref = ref.set_index(by).sort_index()
        new = new.set_index(by).sort_index()
        if not ref.index.is_unique or not new.index.is_unique:
            raise ValueError(f"Duplicate row identifiers in {reference.name}")
    pd.testing.assert_frame_equal(new, ref, obj=reference.name, check_like=True,
                                  check_dtype=False, check_exact=False, atol=1e-7, rtol=1e-8)


def compare_estimates(results):
    refs = [*FROZEN.glob("rq*.csv"), FROZEN / "ipw_diagnostics.csv", FROZEN / "table5_stats.csv",
            *(p for p in (FROZEN / "appendix").glob("*.csv") if p.name != "manuscript_rows.csv")]
    for ref in sorted(refs):
        compare(results / ref.relative_to(FROZEN), ref)
    print(f"Matched {len(refs)} Stata exports to their frozen references.")


def render(results, out):
    checks = out / "checks"
    check_models.run(results, checks)
    for name in ("primary_regressions.csv", "primary_gelbach.csv"):
        compare(checks / name, FROZEN / name)
    build_front.build(results, out / "exhibits")
    for script, folder in (("exhibits/build_exhibits.py", "exhibits"),
                           ("appendix/build_appendix_D.py", "appendix"),
                           ("appendix/verify_appendix_D.py", "appendix")):
        subprocess.run([sys.executable, "-B", str(SCRIPTS / script), "--results", str(results),
                        "--out", str(out / folder)], check=True, cwd=ROOT)
    print(f"Replication complete. See {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-frozen-outputs", action="store_true",
                        help="Use the archived Stata estimates and rerun all display checks.")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Disable Python optimization so that all verification checks run.")
    integrity()
    out = ROOT / "generated"
    if out.resolve().parent != ROOT or out.is_symlink():
        raise ValueError("Use a local generated directory within the package.")
    out.mkdir(exist_ok=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg",
                      MPLCONFIGDIR=str(out / "work/matplotlib"))
    if args.from_frozen_outputs:
        results = FROZEN
    else:
        estimate.run(out)
        results = out / "results"
        compare_estimates(results)
    render(results, out)


if __name__ == "__main__":
    main()
