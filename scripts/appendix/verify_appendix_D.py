"""Check the printed tables against the regression outputs and manuscript row hashes."""

import csv
import hashlib
import re
from collections import defaultdict

from appendix_D_common import Estimate, FROZEN, arguments
from appendix_D_checks import anchors
from build_appendix_D import DOCUMENT, ORDER, SECTIONS, WIDE, body, load_tables, render


NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
INTERVAL = re.compile(r"\[(" + NUM + "), (" + NUM + r")\]")
STACK = re.compile(r"\\shortstack\{(.*?)\\\\\{\\scriptsize (.*?)\}\}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table_rows(tex):
    """Parse only printed data lines, after the final repeated heading/footer."""
    panels = []
    for block in re.split(r"\\endlastfoot|% Data rows\n", tex)[1:]:
        data = re.split(r"\\end\{longtable\}|\\bottomrule\\end\{tabular\*\}", block)[0]
        rows = [line[:-3].split(" & ") for line in data.splitlines() if line.endswith(r" \\")]
        panels.append(rows)
    return panels


def decoded(cell):
    return cell.replace("$-$", "-").replace(r"\%", "%").replace(r"\,", "")


def point_number(field):
    s = re.sub(r"\\textbf\{([^}]+)\}", r"\1", decoded(field))
    require(re.fullmatch(NUM, s), f"Invalid point estimate {field}")
    return float(s)


def parsed_cell(row, j):
    field = decoded(row[j])
    m = STACK.fullmatch(field)
    if m:
        point, ci = m.groups()
    else:
        point, ci = field, decoded(row[j + 1])
    ci_match = INTERVAL.fullmatch(ci)
    require(ci_match, f"Invalid confidence interval: {ci}")
    return (point_number(point), *map(float, ci_match.groups())), r"\textbf{" in point


def labels(tex, out):
    expected = [f"tab:S{i}" for i in ORDER]
    actual = [key for i in ORDER for key in re.findall(r"\\label\{([^}]+)\}", tex[i])]
    require(actual == expected, f"Table labels {actual}")
    for i in ORDER:
        require(rf"\renewcommand{{\thetable}}{{S{i}}}" in tex[i], f"S{i} displayed number")
    require(len(list((out / "tables").glob("table_S*.tex"))) == 18, "Unexpected table files")
    require((out / "appendix_D_body.tex").read_text(encoding="utf-8") == body(), "Section order or body changed")
    return "18 unique labels and displayed numbers in manuscript order, including S17 and S18 in D.1."


def leads_and_scope(tex):
    for i, t in tex.items():
        require(t.startswith(r"\begingroup") and t.strip().endswith(r"\endgroup"), f"S{i}: missing local group")
        require(r"\gdef" not in t and t.count(r"\renewcommand{\thetable}") == 1, f"S{i}: table counter scope")
        call = r"\ifdefined\AppendixDLead\AppendixDLead\fi"
        require(t.count(call) == int(i in SECTIONS), f"S{i}: unexpected lead placement")
        if i in SECTIONS:
            first = re.search(r"\\begin\{(?:longtable|table\*?)\}", t)
            require(first and t.index(call) < first.start(), f"S{i}: lead inside table")
            if i in WIDE:
                require(t.index(r"\begin{landscape}") < t.index(call), f"S{i}: lead before landscape")
    return "S1 and S5 introduce portrait sections. S7 and S11 introduce landscape sections. All four leads precede the tables. All 18 number overrides are local."


def manuscript_rows(tex):
    """Match the data rows exactly after normalizing line wraps and whitespace.

    The reference CSV uses the text between each manuscript table's label and
    its closing group. Continuation lines starting with & are joined first.
    Headers starting with a boldface command are excluded. Rows are joined
    with one LF, without a trailing LF, then encoded as UTF-8 for SHA-256.
    """
    with (FROZEN / "appendix/manuscript_rows.csv").open(newline="", encoding="utf-8") as f:
        reference = {row["table"]: row for row in csv.DictReader(f)}
    require(len(reference) == len(tex), "Missing reference table hash")
    total = 0
    for i, contents in tex.items():
        target = reference[f"S{i}"]
        lines = re.sub(r"\n\s*&", " &", contents).splitlines()
        rows = [" ".join(x.split()) for x in lines if " & " in x and not x.startswith(r"\textbf{")]
        actual = hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()
        require(len(rows) == int(target["rows"]) and actual == target["sha256"],
                f"S{i} data rows differ from the manuscript at printed precision")
        total += len(rows)
    return f"{total:,} table body rows match the manuscript at printed precision."


def names(tex):
    forbidden = re.compile(r"(?<![A-Za-z])L[1-4](?![A-Za-z])|task_|topic_|Ack_No_Funder|"
                           r"Public_Gov|University_Internal|Nonprofit_Foundation|Industry_Coauthorship|"
                           r"cfg[1-8]\b|_|\\textsuperscript\{\*|\\resizebox", re.I)
    for i, contents in tex.items():
        m = forbidden.search(contents)
        require(m is None, f"S{i}: internal code or forbidden formatting at {m.group() if m else ''}")
    return "All 18 fragments passed the scan for internal field names, underscores, significance stars and scaling."


def cells(tables, tex, parsed):
    total = bold_count = 0
    for i in ORDER:
        panels = tables[i]["panels"]
        require(len(parsed[i]) == len(panels), f"S{i} panel count")
        for k, p in enumerate(panels):
            require(len(p["rows"]) == len(parsed[i][k]), f"S{i} panel {k+1} row count")
            for idx, (source, row) in enumerate(zip(p["rows"], parsed[i][k])):
                require(len(row) == len(source), f"S{i} row {idx+1} has wrong width")
                for j, cell in enumerate(source):
                    if not isinstance(cell, Estimate):
                        continue
                    (point, lo, hi), bold = parsed_cell(row, j)
                    pos = f"S{i}, {p['title']}, {source[0]}, {p['headers'][j]}"
                    require((lo * hi > 0) == bold == (cell.lo * cell.hi > 0), f"{pos}: bold / CI mismatch")
                    for shown, raw in zip((point, lo, hi), (cell.value, cell.lo, cell.hi)):
                        require(abs(shown - raw) <= .5000001 * 10**-cell.digits, f"{pos}: {shown} versus source {raw}")
                    total += 1
                    bold_count += int(bold)
        require(tex[i] == render(tables[i]), f"S{i} differs from source-generated fragment")
    return f"{total:,} printed estimates and intervals matched their sources and bolding rules ({bold_count:,} bold)."


def gelbach(tables, parsed, results):
    groups = defaultdict(dict)
    for path in (results / "rq3_gelbach.csv", results / "appendix/s09_extra_gelbach.csv"):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok":
                    groups[(r["spec"], r["outcome"], r["target"])][r["block"]] = r
    worst = 0
    for key, blocks in groups.items():
        row = blocks["total"]
        delta = float(row["beta_base"]) - float(row["beta_full"])
        parts = sum(float(r["estimate"]) for b, r in blocks.items() if b != "total")
        err = max(abs(delta - float(row["estimate"])), abs(delta - parts))
        require(err < 1e-10, f"Source Gelbach identity failed {key}: {err}")
        worst = max(worst, err)
        for r in blocks.values():
            if r["share_pct"]:
                require(float(r["base_ci_low"]) * float(r["base_ci_high"]) > 0, f"{key}: ineligible share")
    displayed = 0
    for i in (7, 8, 9, 10):
        for panel_idx, p in enumerate(tables[i]["panels"]):
            base = full = None
            components = {}
            for row_idx, row in enumerate(p["rows"]):
                print_row = parsed[i][panel_idx][row_idx]
                label = str(row[0]).lower()
                if "baseline" in label and isinstance(row[1], Estimate):
                    base = row[1:]
                    base_fmt = [parsed_cell(print_row, j)[0][0] for j in range(1,len(row))]
                elif "full" in label and isinstance(row[1], Estimate):
                    full = row[1:]
                    full_fmt = [parsed_cell(print_row, j)[0][0] for j in range(1,len(row))]
                elif (("total explained" in label or (i in (7, 10) and "contribution" in label))
                      and isinstance(row[1], Estimate)):
                    require(base and full, f"S{i} decomposition order: {label}")
                    for j, (b, f, d) in enumerate(zip(base, full, row[1:])):
                        if isinstance(d, Estimate):
                            require(abs(b.value - f.value - d.value) < 1e-8, f"S{i}: {label} identity")
                            gap = base_fmt[j] - full_fmt[j] - parsed_cell(print_row, j+1)[0][0]
                            tolerance = .500001 * sum(10**-x.digits for x in (b, f, d))
                            require(abs(gap) <= tolerance, f"S{i}: printed identity differs by {gap}")
                            displayed += 1
                elif label.endswith(" component"):
                    components[label.removesuffix(" component")] = row[1:]
                elif "share" in label and base and "mean" not in label:
                    availability = components.get(label.removesuffix(" share (%)"), base)
                    for b, part, share in zip(base, availability, row[1:]):
                        if isinstance(b, Estimate):
                            require(bool(re.search(r"\d", str(share))) == (b.significant and isinstance(part, Estimate)),
                                    f"S{i}: share eligibility in {label}, baseline {b}")
    require(displayed == 216, f"Checked {displayed} of 216 expected printed decompositions")
    return (f"{len(groups)} archived and supplemental decompositions and {displayed} printed baseline/full differences passed. "
            f"Maximum discrepancy across exported sums {worst:.2e}. Shares respect component availability and the baseline CI rule.")


def main():
    args = arguments(__doc__)
    tables = load_tables(args.results)
    tex = {i: (args.out / f"tables/table_S{i:02}.tex").read_text(encoding="utf-8") for i in ORDER}
    parsed = {i: table_rows(text) for i, text in tex.items()}
    require((args.out / "appendix_D.tex").read_text(encoding="utf-8") == DOCUMENT, "Wrong document wrapper")
    print(labels(tex, args.out))
    print(leads_and_scope(tex))
    print(names(tex))
    print(anchors(tables, parsed, tex, args.results, decoded, parsed_cell))
    print(cells(tables, tex, parsed))
    print(gelbach(tables, parsed, args.results))
    print(manuscript_rows(tex))


if __name__ == "__main__":
    main()
