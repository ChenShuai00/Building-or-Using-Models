"""Independent manuscript anchors, evaluated at their printed row and column."""

import csv
import re
from appendix_D_common import Estimate


def anchors(tables, parsed, tex, results, decoded, parsed_cell):
    from appendix_D_rq1 import anchors as rq1

    count = 0
    failures = []

    def check(i, p, r, c, expected):
        nonlocal count
        panel = tables[i]["panels"][p]
        source = panel["rows"][r][c]
        field = parsed[i][p][r]
        path = f"S{i} / {panel['title']} / {panel['rows'][r][0]} / {panel['headers'][c]}"
        if isinstance(source, Estimate):
            printed, _ = parsed_cell(field, c)
            targets = expected if isinstance(expected, tuple) else (expected,)
            ok = all(abs(float(a) - b) <= 1e-8 for a, b in zip(targets, printed))
            actual = str(printed)
        else:
            actual = decoded(field[c])
            if isinstance(expected, str):
                ok = expected == actual
            else:
                try:
                    ok = abs(float(actual.replace(",", "").strip("%")) - expected) < 1e-7
                except ValueError:
                    ok = False
        count += 1
        if not ok:
            failures.append(f"{path}: expected {expected}, printed {actual}, source {source}")

    def select(i, title, rowname, colname, expected, *, sub=False):
        def find(values, value, contains):
            values = [str(x).lower() for x in values]
            value = value.lower()
            return next(j for j, v in enumerate(values) if (value in v if contains else value == v))
        try:
            p = find([x["title"] for x in tables[i]["panels"]], title, True)
            panel = tables[i]["panels"][p]
            r = find([x[0] for x in panel["rows"]], rowname, sub)
            c = colname if isinstance(colname, int) else find(panel["headers"], colname, True)
        except StopIteration:
            raise ValueError(f"Missing anchor location: S{i}, {title}, {rowname}, {colname}") from None
        check(i, p, r, c, expected)

    for location in rq1(tables):
        check(*location)
    for i, marks in [(1, ["84,220"]), (17, ["98.0%"]), (18, ["3,167", "3,179"])]:
        for mark in marks:
            count += 1
            if mark not in decoded(tex[i]):
                failures.append(f"S{i} missing scope or percentage anchor in the printed note: {mark}")
    for panel, n in [("Panel E.", 57085), ("Panel F1.", 42443), ("Panel F2.", 42443)]:
        select(6, panel, "Observations", 1, n)
    for row, expected in [("99th percentile (cap)", 3.346), ("Kish effective sample size", 40556)]:
        select(6, "Panel G2.", row, 1, expected)
    for i, second, targets in [(8, "Identifiability status component", [(-.0113, -.0048), (.0137, .0035)]),
                               (9, "Research tasks component", [(-.0100, -.0068), (.0121, .0056)])]:
        for panel, (a, b) in zip(("Panel A.", "Panel B."), targets):
            select(i, panel, "Compute configurations component", "Cumulative log citations", a, sub=True)
            select(i, panel, second, "Cumulative log citations", b, sub=True)
    for k, expected in (("Public funding", -.0126), ("Industry funding", .0142)):
        select(10, "Panel A", k + " — Compute configuration contribution", "Cumulative log citations", expected)
    for k, expected in (("Public funding", -.0132), ("Industry funding", .0052)):
        select(10, "Panel D", k + " — Compute configuration contribution", "Cumulative log citations", expected)
    select(10, "Panel E", "Industry coauthorship — Compute configuration contribution", "Cumulative log citations", -.0023)
    for p,r,c,expected in [(1,0,1,.454), (1,1,5,47.1)]:
        check(12, p, r, c, expected)
    select(12, "Panel B1", "Observations", 5, 16557)
    for p,n in [(2,5852), (4,3806)]:
        for c in (1,2):
            check(15, p, 15, c, n)
    for i, panel, n in [(5,"Panel A",60049), (5,"Panel B",25952), (6,"Panel A1",60049),
                         (6,"Panel G1",65270)]:
        select(i, panel, "Observations", 1, n)
    select(6, "Panel G2", "Disclosed support", 1, 44783)
    for c, n in enumerate((47828,)*5 + (47752,)*3, 1):
        select(7, "Model diagnostics", "Observations", c, n)
    with (results / "rq4_co_provisioning_support.csv").open(newline="", encoding="utf-8-sig") as f:
        support = list(csv.DictReader(f))
    keys = {(r["last_year"], r["config"], r["outcome"]) for r in support}
    supported = [r for r in support if min(int(r["monetary_n"]), int(r["co_n"])) >= 50]
    with (results / "rq4_co_provisioning_contrasts.csv").open(newline="", encoding="utf-8-sig") as f:
        reported = list(csv.DictReader(f))
    def support_key(r):
        return tuple(r[k] for k in ("last_year", "config", "outcome", "monetary_n", "co_n"))
    if len(keys) != len(support) or len(support) != 96 or len(supported) != 92 or \
            set(map(support_key, supported)) != set(map(support_key, reported)):
        failures.append("S16 support table and reported contrasts disagree")
    printed_contrasts = sum(row.count("@ci") for p in tables[16]["panels"] for row in p["rows"])
    if printed_contrasts != 92:
        failures.append(f"S16 printed {printed_contrasts} of 92 expected contrasts")
    count += 2
    for row in support:
        if int(row["threshold_met"]):
            continue
        outcome = {"log_citations": "Cumulative log citations", "top_cited_10": "Top 10% cited",
                   "top_cited_5": "Top 5% cited", "top_cited_1": "Top 1% cited"}[row["outcome"]]
        counts = f"({int(row['monetary_n']):,} and {int(row['co_n']):,})"
        count += 1
        if f"2020--2024, Hosted model APIs only, {outcome} {counts}" not in decoded(tex[16]):
            failures.append(f"S16 missing threshold exclusion: {outcome} {counts}")
    # Separate the S11 baseline slope from the S16 within-configuration contrast.
    with (results / "rq4_coefficients.csv").open(newline="", encoding="utf-8-sig") as f:
        baseline = next(r for r in csv.DictReader(f) if
                        (r["spec"], r["outcome"], r["term"]) == ("baseline_2024", "log_citations", "cfg8"))
    with (results / "rq4_co_provisioning_contrasts.csv").open(newline="", encoding="utf-8-sig") as f:
        contrast = next(r for r in csv.DictReader(f) if
                        (r["last_year"], r["outcome"], r["config"]) == ("2024", "log_citations", "8"))
    p = tables[11]["panels"][0]
    r = next(j for j, row in enumerate(p["rows"]) if row[0] == "Both commercial cloud and shared HPC")
    c = next(j for j, h in enumerate(p["headers"]) if "Cumulative log citations" in h)
    printed = parsed_cell(parsed[11][0][r], c)[0][2]
    if abs(printed - float(baseline["ci_high"])) > .00051:
        failures.append(f"S11 rendered upper bound {printed} differs from source {baseline['ci_high']}")
    if abs(printed - .323) > .00051:
        failures.append(f"S11 cumulative log citations, 2020–2024. Expected upper bound 0.323, found {printed}")
    if abs(float(contrast["ci_high"]) - .540) > .00051:
        failures.append("S16 support-modality contrast has an unexpected upper bound")
    count += 2
    if failures:
        raise ValueError(f"{count - len(failures)} of {count} keyed anchor checks passed.\n\n" +
                         "\n\n".join(failures))
    return f"{count} keyed manuscript anchors matched."
