# Building or Using Models? Research Funding, Compute Provisioning, and Scientific Impact in AI

Replication materials for the *Research Policy* manuscript. The empirical analysis starts with 107,937 papers from 14 AI conferences in 2020–2025. All model inputs and the December 2026 citation snapshot are frozen. The estimated associations and Gelbach decompositions have a descriptive, conditional interpretation.

## Quick start

Extract the archive and open a shell in `replication_package/`. Install the tested Python stack in a clean CPython 3.12 environment. The example uses a virtual environment next to the package.

```bash
python -m venv ../rp-env
source ../rp-env/bin/activate
python -m pip install -r requirements.txt
bash run_all.sh --from-frozen-outputs
```

On Windows, use Git Bash with `source ../rp-env/Scripts/activate`. A direct PowerShell alternative after installing the dependencies is `& ../rp-env/Scripts/python.exe -B scripts/replicate.py --from-frozen-outputs`. The shell entry point also accepts the `PYTHON` environment variable for an explicit interpreter.

**Frozen mode** needs Python only. It checks the release hashes, verifies the original model outputs, recalculates all 90 descriptive summaries and the figure panels, rebuilds the exhibits, and checks their values against the manuscript. It uses both the paper-level inputs and the archived results. It makes no external service calls.

**Full mode** also needs a licensed Stata 19 installation, ftools 2.49.1 and reghdfe 6.12.5. Install the tagged versions listed in [stata-packages.txt](stata-packages.txt) on the Stata search path or unpack the two releases into one local directory with `ftools-2.49.1/src` and `reghdfe-6.12.5/src` directly beneath it. For the latter arrangement, set `STATA_LIBS` to that parent directory. Set `STATA_BIN` to the executable if Stata is outside the shell search path.

```bash
export STATA_BIN="stata-mp"
export STATA_LIBS="../stata-libraries"
bash run_all.sh
```

Omit the second export for an existing installation on the Stata search path. On Windows set `STATA_BIN` to the executable location using forward slashes. The full pipeline estimates the propensity model and the RQ1–RQ4 specifications in order, compares 27 Stata CSVs with the archive, then runs the same display checks. The Stata programs load only the released observations. All runs are offline once dependencies are installed. Run without Python optimization so that verification remains active.

The outputs are written to `generated/`. Running again replaces matching generated files. Neither mode edits `data/`. To avoid mixing output from different runs, use a fresh extraction. In full mode the batch logs are in `generated/logs/`, intermediate Stata data are in `generated/work/` and the new estimates are in `generated/results/`.

## Environment and resources

- Tested with 64-bit Windows, Git Bash, CPython 3.12.13 and Stata/MP 19.0 using two processors. [requirements.txt](requirements.txt) pins the tested Python packages. Allow 8 GB of RAM and 1 GB of free storage as a working budget. No GPU is required for either empirical workflow.
- Figures use Arial where available and fall back to DejaVu Sans. Fonts can change pixel placement. The numerical panel data and table checks are independent of pixel-level differences.
- The pipeline writes PNG and vector figures and LaTeX table fragments. LaTeX is optional. For a compiled supplement, run `pdflatex appendix_D.tex` from `generated/appendix/` and repeat to resolve references. It uses geometry, amsmath, array, booktabs, longtable, pdflscape, natbib and hyperref. For a 12-page main exhibit booklet in current manuscript numbering, compile `main_exhibits.tex` twice from `generated/exhibits/`. It uses fix-cm, geometry, amsmath, array, booktabs, graphicx, tabularx and hyperref.
- Optional upstream methods use a separate environment described in [scripts/methods/README.md](scripts/methods/README.md).

## Directory tree

```text
replication_package/
├── README.md, CODEBOOK.md, LICENSE
├── requirements.txt, stata-packages.txt, SHA256SUMS
├── run_all.sh
├── data/
│   ├── analysis/papers.csv
│   └── results/
│       ├── rq*.csv, ipw_diagnostics.csv, primary_*.csv
│       ├── table1_definitions.csv, table2_definitions.csv, table5_stats.csv
│       ├── figure1.png
│       ├── exhibits/     figure panels and table summaries
│       └── appendix/     additional fits, diagnostics and manuscript row hashes
├── scripts/
│   ├── replicate.py, estimate.py, check_models.py, build_front.py
│   ├── stata/            estimation programs and the RQ3 Mata helper
│   ├── templates/        conceptual and descriptive table layouts
│   ├── exhibits/         main regression tables and figures
│   ├── appendix/         supplementary estimation and table checks
│   └── methods/          optional upstream code, rules, guidance and prompts
└── generated/            created when the pipeline runs
```

## Script → Manuscript Output

The compiled manuscript has **seven main tables**. Its descriptive and empirical Tables 3–7 correspond to the existing analysis filenames numbered 5–9. The package keeps those filenames for traceability. The project contains no separate analysis tables numbered 3 and 4 in that older sequence. The compiled manuscript calls the robustness supplement **Appendix C**. The replication entry points and stand-alone supplement use **Appendix D**. Table identifiers S1–S18 are unchanged. Use the titles and row checks below to match versions.

Script paths in the following tables are relative to `scripts/`. Main images appear under `generated/exhibits/figures/` and tables under `generated/exhibits/tables/`.

| Manuscript exhibit | Analysis file or output | Generating script and source |
|---|---|---|
| Figure 1. Analytical framework | `figure1.png` | `build_front.py` copies the original conceptual artwork. There is no statistical panel for this figure. |
| Figure 2. Provisioning, funding and activities | `figure2_descriptive.png` | `exhibits/plot_figure2_descriptive.py` from paper indicators and descriptive checks |
| Figure 3. Support modalities, coauthorship and annual access | `figure3_rq1.png` | `exhibits/plot_figure3_rq1.py` from RQ1 coefficients and annual slopes |
| Figure 4. Configurations and activities | `figure4_rq2_forest.png` | `exhibits/plot_figure4_rq2_forest.py` from RQ2 |
| Figure 5. Publicly funded papers | `figure5_rq4.png` | `exhibits/plot_figure5_rq4.py` from RQ4 |
| Table 1. Institutional attributes of provisioning modes | `table1.tex` | `build_front.py` from author-defined categories |
| Table 2. Research activity decision rules | `table2.tex` | `build_front.py` from author-defined criteria |
| Table 3. Descriptive statistics | Analysis Table 5, `table5.tex` | `stata/table5_stats.do` and `build_front.py` |
| Table 4. Funding and compute access | Analysis Table 6, `table6_rq1.tex` | `stata/10_rq1.do` and `exhibits/build_table6_rq1.py` |
| Table 5. Configurations and research activities | Analysis Table 7, `table7_rq2_activities.tex` | `stata/20_rq2.do` and `exhibits/build_table7_rq2.py` |
| Table 6. Gelbach decomposition | Analysis Table 8, `table8_rq3_gelbach.tex` | `stata/30_rq3.do`, `stata/rq3_within.ado` and `exhibits/generate_table8.py` |
| Table 7. Public funding, activities and citations | Analysis Table 9, `table9_rq4.tex` | `stata/40_rq4.do` and `exhibits/build_table9_rq4.py` |

The supplement is assembled by `appendix/build_appendix_D.py` and checked by `appendix/verify_appendix_D.py`. The command produces `generated/appendix/appendix_D.tex`, individual fragments `tables/table_S01.tex` through `tables/table_S18.tex` and a detailed `data_source_map.md`. The main and supplementary fits share the same estimation rows through `appendix/start.do` and `appendix/finish.do`.

| Supplement | Content | Table builder |
|---|---|---|
| S1–S4 | Identifiability, industry interactions, support modalities and annual dynamics | `appendix/appendix_D_rq1.py` |
| S17–S18 | Body-text sensitivity, funding portfolios and institutional boundaries | `appendix/appendix_D_rq1.py` with `stata/rq1_body_coverage.do` |
| S5–S6 | Channels, configurations, robustness and inverse probability weighting | `appendix/appendix_D_rq23.py` with `stata/05_stata_data.do` |
| S7–S10 | Complete, extended and joint Gelbach decompositions and sensitivity tests | `appendix/appendix_D_rq23.py` |
| S11–S16 | Publicly funded subsamples, citation thresholds, controls and support contrasts | `appendix/appendix_D_rq4.py` |

## Verification and sample definitions

[CODEBOOK.md](CODEBOOK.md) defines all 66 fields and the categorical reference groups. `paper_id` is a unique release-specific row key. OpenAlex IDs and DOIs are supplied where matched. The frozen observations preserve the original row order.

| Population | Papers |
|---|---:|
| All conference papers | 107,937 |
| Identifiable provisioning across the full corpus | 67,042 |
| Identifiable provisioning and all four activity indicators observed | 67,016 |
| Academic participation | 102,229 |
| Academic participation with acknowledgments | 84,220 |
| Academic participation with identifiable provisioning | 63,492 |
| Intersection of the preceding two groups | 52,646 |
| Publicly funded papers in that intersection | 42,761 |

**Denominator note.** The manuscript subsection on compute identification reports 67,016 for the corpus-wide provisioning count. In the archived data, 26 of the 67,042 papers with identified provisioning lack complete activity indicators. The count 67,016 describes the complete-activity population used for the validation sampling frame. The main academic provisioning sample includes all 63,492 eligible papers, of which 63,486 have complete activities. The release preserves these distinctions. Regression sample sizes further reflect outcome availability and removal of fixed-effect singletons.

`SHA256SUMS` covers all distributed files except itself. The pipeline checks model keys, coefficient and sample consistency, common support, decomposition identities, the 50-per-group reporting threshold, table rows at publication precision and figure-panel values. Full-mode numerical comparisons allow absolute differences of 1e-7 and relative differences of 1e-8 for export precision. The checks include 580 main and sensitivity model fits across RQ1, RQ2 and RQ4, 60 RQ3 sample records and 20 matched weighted/unweighted pairs. One RQ3 block has no variation and is explicitly flagged. Additional S9 and S11 estimates are stored separately. See `generated/checks/validation.json` for run diagnostics.

## Data Availability & Exclusion Note

Publisher copyright restrictions on full-text excerpts preclude redistribution of raw paper PDFs, parsed full texts, manually annotated text windows and inter-rater audit datasets. The release also excludes individual validation labels, annotator exports, training examples, private service settings and fitted model weights. `rq1_body_coverage.csv` contains only aggregate counts for the body-text sensitivity analysis.

The complete derived paper-level dataset, frozen regression results and full econometric, tabulation and plotting pipeline support end-to-end empirical replication from the released observations. The package includes text-processing and classifier code, later retrieval rules, coding guidance, and the available research-activity and support-modality prompts without examples. The original teacher and funding-provider instructions and the pilot dictionary are unavailable and omitted. No model calls, raw text or manual records are needed for the empirical analysis. The original classification accuracy and inter-rater agreement statistics are reported only. The optional [method notes](scripts/methods/README.md) describe how to retrain using independently authorized inputs.

## Attribution and license

Cite *Building or Using Models? Research Funding, Compute Provisioning, and Scientific Impact in AI* and the version of these materials used. OpenAlex supplied upstream bibliographic, topic and citation metadata. Code is distributed under MIT and the derived structured datasets under CC BY 4.0. See [LICENSE](LICENSE).
"# Building-or-Using-Models" 
