"""Reproduce the two definitional tables, summary statistics and framework figure."""
from pathlib import Path
import csv
import hashlib
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/results"
TEMPLATES = ROOT / "scripts/templates"
ROWS = {
    1: "f3b9e39a6d759ac93b363830ff2405d0ec93b99f47becec0d50ee502ac0bf178",
    2: "ab6a538e61332bee024ec1f478647b991ace6694e610ae3c9a326f66207a9242",
    5: "9e601bb40af82bf0f6d7752e28b1e469bb161cdfce2b97e2c03002fc16a0785d",
}
SOURCES = ["public_gov", "industry", "university_internal", "nonprofit_foundation"]
CHANNELS = ["l1_physical", "l2_cloud", "l3_shared_hpc", "l4_hosted_api"]
LOGS = {"team_size", "organization_count", "funder_count", "log_citations"}


def check_descriptives(stats):
    """Independently reproduce 90 Stata summary rows using observed denominators."""
    papers = pd.read_csv(ROOT / "data/analysis/papers.csv", keep_default_na=False, na_values=[""])
    assert len(papers) == 107937 and papers.paper_id.is_unique
    assert papers.year.between(2020, 2025).all() and papers.venue.nunique() == 14
    assert papers.openalex_id.notna().sum() == 107886 and papers.doi.notna().sum() == 105449
    assert papers.acad.sum() == 102229 and papers.disc.sum() == 67042
    activities = ["topic_llm_gen", "task_train_ft", "task_prompt_agent", "task_eval_bench"]
    observed = papers[activities].notna().all(axis=1)
    assert (observed & papers.disc.eq(1)).sum() == 67016
    assert (observed & papers.disc.eq(1) & papers.acad.eq(1)).sum() == 63486
    assert papers[CHANNELS].isin([0, 1]).all().all()
    assert papers[CHANNELS].any(axis=1).eq(papers.disc).all()
    a, b, c, d = (papers[k] for k in CHANNELS)
    config = np.select([b.eq(1) & c.eq(1), c.eq(1), b.eq(1), a.eq(1), d.eq(1)],
                       [8, 6 + d, 4 + d, 1 + 2*d, 2], default=0)
    np.testing.assert_array_equal(config, papers.config.fillna(0))
    for k in range(2, 9):
        np.testing.assert_array_equal(papers[f"cfg{k}"], config == k)
    ack = papers.acad.eq(1) & papers.ack.eq(1)
    disc = papers.acad.eq(1) & papers.disc.eq(1)
    samples = {"ack": ack, "disc": disc, "pub": ack & disc & papers.public_gov.eq(1)}
    assert [int(s.sum()) for s in samples.values()] == [84220, 63492, 42761]
    assert (ack & disc).sum() == 52646
    funded = papers.fund_ref.eq(1) & papers[SOURCES].eq(1).any(axis=1)
    papers.loc[~funded, "funder_count"] = np.nan
    papers.loc[papers.fund_ref.ne(1), SOURCES] = np.nan
    for name, col, n in [("modality", "funding_modality", 4), ("config", "config", 8)]:
        for i in range(1, n+1):
            papers[f"{name}{i}"] = papers[col].eq(i).astype(float).where(papers[col].notna())
    assert len(stats) == 90 and not stats.duplicated(["sample", "variable"]).any()
    for r in stats.itertuples():
        series = papers.loc[samples[r.sample], r.variable].dropna()
        assert len(series) == r.n, r
        np.testing.assert_allclose([series.mean(), series.std(ddof=1)], [r.mean, r.sd],
                                   atol=1e-10, rtol=1e-10, err_msg=r.variable)


def build(results, out):
    if not __debug__:
        raise RuntimeError("Disable Python optimization to run the replication checks.")
    tables, figures = out / "tables", out / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FROZEN / "figure1.png", figures / "figure1.png")
    shutil.copyfile(TEMPLATES / "main_exhibits.tex", out / "main_exhibits.tex")
    for number, expected in ROWS.items():
        name = f"table{number}"
        tex = (TEMPLATES / f"{name}.tex").read_text(encoding="utf-8")
        if number in (1, 2):
            definitions = FROZEN / f"{name}_definitions.csv"
            with definitions.open(encoding="utf-8", newline="") as stream:
                lines = [" & ".join(row) + r" \\" for row in csv.reader(stream)]
            tex = tex.replace("<<HEADER>>", lines[0]).replace("<<ROWS>>", "\n        ".join(lines[1:]))
        else:
            stats = pd.read_csv(results / "table5_stats.csv")
            check_descriptives(stats)
            data = stats.set_index(["sample", "variable"])
            for i, var in enumerate(stats.loc[stats["sample"] == "ack", "variable"]):
                fields = []
                for sample in ("ack", "disc", "pub"):
                    r = data.loc[(sample, var)]
                    factor = 1 if var in LOGS else 100
                    digits = 3 if 0 < r["mean"] * factor < 0.01 else 2
                    fields.extend([f"{int(r.n):,}", f"{r['mean'] * factor:.{digits}f}",
                                   f"{r.sd * factor:.2f}"])
                tex = tex.replace(f"<<ROW{i}>>", " & ".join(fields))
        rows = "\n".join(line.strip() for line in tex.splitlines() if " & " in line)
        if "<<" in tex or hashlib.sha256(rows.encode()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the manuscript at display precision.")
        (tables / f"{name}.tex").write_text(tex, encoding="utf-8", newline="\n")
    print("Verified the framework asset, definition tables, 90 summary rows and paper counts.")


if __name__ == "__main__":
    build(FROZEN, ROOT / "generated/exhibits")
