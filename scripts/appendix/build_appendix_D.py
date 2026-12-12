"""Build the robustness appendix and its 18 individual LaTeX table fragments."""

import re

from appendix_D_common import Estimate, arguments


ORDER = (1, 2, 3, 4, 17, 18, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
INTRO = (
    r"Coefficients for binary outcomes are in percentage points. Cumulative log citations are measured in log units. "
    r"Brackets in the outcome regressions give pointwise 95\% confidence intervals with two-way clustering by "
    r"venue $\times$ year and first-author institution (or last-author institution where noted). "
    r"Bold estimates have confidence intervals that exclude zero. Additional decimal places clarify the signs "
    r"of confidence limits near zero."
)
SECTIONS = {
    1: ("rq1", "Funding and compute provisioning",
        "Public funding is positively associated with shared HPC use across institutional definitions. "
        "This association falls close to zero when compute evidence is restricted to the main text. "
        "The corresponding estimates for hosted model APIs change little "
        r"(Tables~\ref{tab:S1}--\ref{tab:S4}, \ref{tab:S17}, and \ref{tab:S18})."),
    5: ("rq2", "Compute configurations and research activities",
        "Compared with papers using local physical hardware only, papers using hosted model APIs only report "
        "less training and fine-tuning, more prompting and agentic inference, and more benchmarking and evaluation. "
        "These differences persist after inverse probability weighting on common empirical support "
        r"(Tables~\ref{tab:S5}--\ref{tab:S6})."),
    7: ("rq3", "Decomposition of funding differences",
        "When compute configurations are identified from the main text alone, their contribution to the public "
        "funding coefficient on cumulative log citations remains negative. The corresponding contribution for "
        r"industry funding becomes smaller, and its 95\% confidence interval includes zero "
        r"(Tables~\ref{tab:S7}--\ref{tab:S10})."),
    11: ("rq4", "Research outcomes among publicly funded papers",
         "Among publicly funded papers, the positive difference in cumulative log citations for hosted model APIs "
         "only relative to local physical hardware only narrows after adjustment for topic and research tasks. "
         "In the ACL, EMNLP, and NAACL hardware subsample, the positive citation difference for local hardware "
         "plus hosted APIs relative to local physical hardware only is robust to controlling for reported GPU "
         r"throughput in both publication windows (Tables~\ref{tab:S11}--\ref{tab:S16})."),
}
WIDE = {4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}


def load_tables(results):
    from appendix_D_rq1 import build as rq1
    from appendix_D_rq23 import build as rq23
    from appendix_D_rq4 import build as rq4

    tables = [*rq1(results), *rq23(results), *rq4(results)]
    if sorted(t["number"] for t in tables) != list(range(1, 19)):
        raise ValueError("Expected exactly S1–S18")
    return {t["number"]: t for t in tables}


def escape(item):
    replacements = {"%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "$": r"\$",
                    "{": r"\{", "}": r"\}", "×": r"\(\times\)", "−": "$-$",
                    "²": r"\(^2\)", "≤": r"\(\leq\)", "≥": r"\(\geq\)",
                    "β": r"\(\beta\)", "Δ": r"\(\Delta\)", "–": "--", "—": "---"}
    s = "".join(replacements.get(c, c) for c in str(item))
    s = s.replace("[[hardware-citation]]", r"\citep{chenComputationalResourcesImpact2026}")
    s = s.replace("R^2", r"R\(^2\)")
    return re.sub(r"(?<![\w$-])-(?=\d)", lambda _: "$-$", s)


def decimal(value, digits, *, bound=False):
    # Preserve the side of zero when ordinary rounding would mask the CI decision.
    while bound and value and float(f"{value:.{digits}f}") == 0:
        digits += 1
    s = f"{value:.{digits}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def point_and_ci(cell):
    point = decimal(cell.value, cell.digits)
    if cell.significant:
        point = r"\textbf{" + point + "}"
    precision = cell.digits
    if precision == 4 and 0 < min(abs(cell.lo), abs(cell.hi)) < .0001:
        precision = 5
    ci = "[" + ", ".join(decimal(b, precision, bound=True) for b in (cell.lo, cell.hi)) + "]"
    return point, ci


def render_row(cells):
    fields = []
    for i, cell in enumerate(cells):
        if isinstance(cell, Estimate):
            point, ci = point_and_ci(cell)
            if i + 1 < len(cells) and cells[i + 1] == "@ci":
                fields.append(point)
            else:
                fields.append(r"\shortstack{" + point + r"\\{\scriptsize " + ci + "}}")
        elif cell == "@ci":
            fields.append(point_and_ci(cells[i - 1])[1])
        else:
            fields.append(escape(cell))
    return " & ".join(fields) + r" \\"


def alignment(n, number, headers):
    if number == 16 and n == 8:
        weights = [.19, .18, .092, .092, .084, .118, .145, .099]
    elif n == 9:
        # The elsarticle text block is narrower than a full A4 sheet. Reserve
        # room for precise log intervals and the longest unbreakable header.
        targets = {"Benchmarking and evaluation": .108, "Cumulative log citations": .120}
        if number == 14:
            targets["Training and fine-tuning"] = .105
        widths = [next((w for name, w in targets.items() if h.startswith(name)), 0) for h in headers[1:]]
        stub = .19
        remainder = (1 - stub - sum(widths)) / widths.count(0)
        weights = [stub, *(w or remainder for w in widths)]
    else:
        stub = {2: .56, 3: .42, 4: .33, 5: .29}.get(n, .24 if n < 8 else .20)
        weights = [stub] + [(1 - stub) / (n - 1)] * (n - 1)
    specs = []
    for idx, w in enumerate(weights):
        align = r"\raggedright" if idx == 0 or (number == 16 and idx == 1) else r"\centering"
        specs.append(r">{" + align + r"\arraybackslash}p{\dimexpr"
                     + f"{w:.7f}" + r"\linewidth-2\tabcolsep\relax}")
    return "".join(specs)


def render(t):
    number = t["number"]
    floating = number in {1, 2, 3}
    notes = " ".join(escape(note) for note in t["notes"])
    notes = re.sub(r"\bTable S(\d+)\b", lambda m: "Table~" + rf"\ref{{tab:S{m[1]}}}", notes)
    note_text = r"\footnotesize\textit{Notes.} " + notes
    group = [r"\begingroup"]
    if number in WIDE:
        group.append(r"\ifdefined\AppendixDInLandscape\else\begin{landscape}\fi")
    if number in SECTIONS:
        group.append(r"\ifdefined\AppendixDLead\AppendixDLead\fi")
    group += [rf"\renewcommand{{\thetable}}{{S{number}}}",
              rf"\ifdefined\theHtable\renewcommand{{\theHtable}}{{robustness.S{number}.\arabic{{table}}}}\fi",
              r"\footnotesize\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.15}",
              r"\setlength{\LTpre}{4pt}\setlength{\LTpost}{4pt}\setlength{\LTcapwidth}{0.94\linewidth}"]
    if number in {4, 7, 8, 9}:
        spacing = "1.04" if number in {7, 8} else "1.10"
        group += [rf"\renewcommand{{\arraystretch}}{{{spacing}}}" + r"\setlength{\LTpre}{2pt}\setlength{\LTpost}{2pt}"]
    if floating:
        group += [r"\begin{table}[!htbp]\centering\footnotesize",
                  rf"\caption{{{escape(t['title'])}}}\label{{tab:S{number}}}\smallskip"]
    for idx, p in enumerate(t["panels"]):
        headers = p["headers"]
        n = len(headers)
        colspec = alignment(n, number, headers)
        begin = r"\begin{tabular*}{\linewidth}{" if floating else r"\begin{longtable}{"
        group += [f"% Panel {idx + 1}", begin + colspec + "}"]
        if idx == 0 and not floating:
            group += [rf"\caption{{{escape(t['title'])}}}\label{{tab:S{number}}}\\"]
        def spanning(content, fmt=r"\raggedright"):
            return (rf"\multicolumn{{{n}}}{{@{{}}p{{\linewidth}}@{{}}}}{{{fmt} "
                    + content + r"\arraybackslash} \\")
        panel_title = escape(p["title"])
        header = " & ".join(r"\textbf{" + escape(h) + "}" for h in headers) + r" \\"
        continuation = rf"\textit{{Table S{number} (continued)}}\quad " if idx and not floating else ""
        first_title = [spanning(continuation + r"\textbf{" + panel_title + "}")] if panel_title else []
        group += [r"\toprule", *first_title, header]
        if floating:
            group += [r"\midrule", "% Data rows"]
        else:
            group += [r"\midrule\endfirsthead",
                      spanning(rf"\textit{{Table S{number} (continued)}}" + (r"\quad " + panel_title if panel_title else "")),
                      r"\toprule", header, r"\midrule\endhead",
                      r"\midrule", spanning(r"\textit{Continued on next page}", r"\raggedleft"),
                      r"\endfoot", r"\bottomrule"]
            if idx == len(t["panels"]) - 1:
                group += [r"\addlinespace[2pt]", spanning(note_text)]
            group += [r"\endlastfoot"]
        for row in p["rows"]:
            if len(row) != n:
                raise ValueError(f"S{number} panel {idx + 1}: expected {n} cells, found {len(row)} in {row}")
            if re.match(r"Outcome mean", str(row[0]), re.I):
                group.append(r"\midrule")
            group.append(render_row(row))
        group += [r"\bottomrule\end{tabular*}\par\smallskip" if floating else r"\end{longtable}"]
    if floating:
        group += [r"\par\smallskip\raggedright\noindent " + note_text + r"\par", r"\end{table}"]
    if number in WIDE:
        group.append(r"\ifdefined\AppendixDInLandscape\else\end{landscape}\fi")
    return "\n".join([*group, r"\endgroup", ""])


def body():
    lines = [r"% Load array, booktabs, longtable, pdflscape and natbib in the manuscript.",
             r"% Input this file from its own directory after the appendix command.",
             r"\clearpage", r"\begingroup\edef\AppendixDPreviousCounter{\arabic{table}}"]
    landscape = False
    for i in ORDER:
        # A landscape environment clears the page at both ends. Keep adjacent wide
        # tables in one environment so they can share a page within each section.
        if landscape and i not in WIDE:
            lines.append(r"\end{landscape}")
        elif not landscape and i in WIDE:
            lines += [r"\begin{landscape}", r"\def\AppendixDInLandscape{}"]
        elif i in SECTIONS and i != 1:
            lines.append(r"\clearpage")
        landscape = i in WIDE
        if i in SECTIONS:
            key, title, lead = SECTIONS[i]
            lines += [r"\def\AppendixDLead{%"]
            if i == 1:
                lines += [r"\section{Robustness checks}\label{app:robustness}", INTRO + r"\par"]
            lines += [rf"\subsection{{{title}}}\label{{app:robustness-{key}}}", lead + r"\par\medskip}"]
        path = f"tables/table_S{i:02}.tex"
        lines.append(rf"\input{{{path}}}")
    if landscape:
        lines.append(r"\end{landscape}")
    return "\n".join([*lines, r"\setcounter{table}{\AppendixDPreviousCounter}\endgroup", ""])


DOCUMENT = r"""\documentclass[a4paper,10pt]{article}
\usepackage[margin=20mm]{geometry}
\usepackage{amsmath,array,booktabs,longtable,pdflscape,natbib}
\usepackage[hidelinks]{hyperref}
\begin{document}
\appendix
\setcounter{section}{3}
\input{appendix_D_body.tex}
\begin{thebibliography}{1}
\bibitem[Chen et al.(2026)]{chenComputationalResourcesImpact2026}
Chen, S., Bao, T., Peng, J., Zhang, C., 2026.
More Computational Resources Do Not Ensure Higher Scholarly Impact: Evidence from Leading NLP Conference Papers.
In: Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing, pp. 8307--8338.
\url{https://aclanthology.org/2026.emnlp-main.363/}
\end{thebibliography}
\end{document}
"""


def source_map(tables):
    lines = ["# Sources for the robustness tables", "",
             "CSV paths are relative to the selected results directory. "
             "Tables S1–S4, S17 and S18 belong to RQ1. "
             "Tables S5–S6, S7–S10 and S11–S16 cover RQ2, RQ3 and RQ4 respectively.", ""]
    for i in ORDER:
        table = tables[i]
        lines.extend([f"## Table S{i}. {table['title']}", "", table["mapping"], ""])
        lines.extend(f"- `{source}`" for source in table["sources"])
        lines.append("")
    return "\n".join(lines)


def main():
    args = arguments(__doc__)
    tables = load_tables(args.results)
    files = {"appendix_D.tex": DOCUMENT, "appendix_D_body.tex": body(),
             "data_source_map.md": source_map(tables)}
    for i in ORDER:
        files[f"tables/table_S{i:02}.tex"] = render(tables[i])
    for name, text in files.items():
        path = args.out / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Built {len(tables)} robustness tables and appendix_D.tex")


if __name__ == "__main__":
    main()
