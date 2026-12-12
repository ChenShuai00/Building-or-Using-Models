# Paper-level variable dictionary

The unit of observation in `data/analysis/papers.csv` is one conference paper. The file has 107,937 rows and 66 fields, including records outside the academic sample. Fields are UTF-8 CSV values. Empty cells indicate missing or inapplicable observations. Binary indicators use 1 for yes and 0 for no. A zero for a resource indicates that the pipeline found no qualifying evidence of its use.

## Identification and fixed effects

| Column | Manuscript term and coding |
|---|---|
| `paper_id` | Unique release key in frozen row order, from P000001 to P107937. This replaces internal source filenames and is the key for within-package joins. |
| `openalex_id` | Canonical OpenAlex work URL, observed on 107,886 rows. |
| `doi` | Digital object identifier in URL form, observed on 105,449 rows. |
| `year` | Conference publication year, 2020–2025. Post-2022 is 1 for 2023–2025. |
| `venue` | Lowercase conference code, 14 venues. |
| `vy_key` | Venue × year fixed effect and first clustering dimension, 76 combinations in the corpus. |
| `topic_key` | OpenAlex primary topic fixed effect. Missing for 52 papers. |
| `inst_key` | First-author primary institution, the first listed institution of the first author. Main institution fixed effect and second clustering dimension. |
| `last_key` | Last-author primary institution. Replaces the institution fixed effect and cluster together in sensitivity tests. |

OpenAlex work and DOI identifiers each have four repeated occurrences beyond their distinct counts. Retain the source observations. Institution keys are ROR URLs or study-specific organization codes. The Stata preparation script maps nonmissing group keys to integer identifiers `vy`, `topic`, `inst` and `last`. The public bibliographic identifiers do not enter the models.

## Participation, funding and support modalities

| Column | Manuscript term and coding |
|---|---|
| `acad` | Academic participation. Includes academic-only papers and papers with industry coauthorship. |
| `acad_only` | Academic-only authorship. The academic sector includes universities, research institutes, major research facilities, nonprofit research organizations and medical research institutions. |
| `industry_coauthorship` | Academic and industry affiliations both present. |
| `ack` | Paper with an acknowledgment section. |
| `public_gov` | Public funding, including government funding. |
| `industry` | Industry funding. This is a funding disclosure, independent of author affiliations. |
| `university_internal` | University/institute internal funding. |
| `nonprofit_foundation` | Nonprofit and other funding, including foundations. |
| `fund_ref` | Valid funding classification. All four source indicators are observed, with at least one source or a confirmed acknowledgment with no funder. Use this flag for the four-source comparison. |
| `ack_no_funder` | Unfunded reference group. An acknowledgment, a no-funder classification and four observed zeros must agree. |
| `funding_portfolio` | Mutually exclusive funding portfolio. Codes appear below. |
| `funding_modality` | Mutually exclusive support modality. Codes appear below. |
| `co_provisioning` | Public funding with combined monetary and in-kind support. In the RQ4 comparison of modalities 2 and 4, 1 indicates combined support and 0 indicates monetary funding only. |
| `funder_count` | Funding breadth, ln(1 + number of funding entries). The descriptive table reports it for confirmed funded papers only. |

Funding sources can overlap. The following numbers have separate meanings in the two categorical fields.

| Code | `funding_portfolio` | `funding_modality` |
|---|---|---|
| 1 | Acknowledgment with no funder | Unidentified support modality, including the confirmed no-funder group |
| 2 | Public funding without industry funding | Monetary funding only |
| 3 | Industry funding without public funding | In-kind compute support only |
| 4 | University/institute internal or nonprofit funding only | Combined monetary and in-kind support |
| 5 | Both public and industry funding | Unused |

Portfolio codes 2, 3 and 5 allow internal or nonprofit support. Blank modality is coded 1 only for confirmed acknowledgments with no funder. Other unresolved cases remain missing. A funding source indicates an institutional funding context. The indicators do not trace purchases to specific grants.

## Compute provisioning

| Column | Manuscript term and coding |
|---|---|
| `l1_physical` | Local physical hardware. |
| `l2_cloud` | Commercial cloud, where researchers run their own workloads. |
| `l3_shared_hpc` | Shared HPC, including allocated access to shared supercomputing facilities. |
| `l4_hosted_api` | Hosted model APIs, where the provider operates the model. |
| `disc`, `any_disclosed` | Identifiable compute provisioning, equal to 1 if any of the four modes is identified. The second name is used as the RQ1 outcome. |
| `config` | Eight-category provisioning configuration. Missing if no mode is identified. |
| `empirical` | At least one of the three technical tasks is flagged. The foundation model topic alone does not qualify. |
| `undisclosed_empirical` | A technical task is flagged and no compute mode is identified. |
| `nonemp_no_compute` | Neither a technical task nor a compute mode is identified. |
| `body_l1`, `body_l2`, `body_l3`, `body_l4` | Corresponding four modes based on body-text evidence after removing acknowledgment and overlapping evidence. |
| `body_config` | Body-text configuration. Uses codes 1–8 below and 0 when all body flags are observed and zero. |
| `body_none` | Body-text configuration equals zero. |

The full-text channels may overlap. The configuration partition gives priority to simultaneous cloud and shared HPC use. Cloud and HPC configurations can include local hardware. Each nonreference dummy below equals 1 for its configuration. Full-text dummies equal zero for papers without identified compute. Use `disc` when restricting to identifiable papers. The 103 papers lacking admissible body evidence have missing body indicators and dummies.

| Code | Configuration | Full-text dummy | Body-text dummy |
|---|---|---|---|
| 1 | Local physical hardware only | Reference | Reference |
| 2 | Hosted model APIs only | `cfg2` | `body_cfg2` |
| 3 | Local physical hardware + hosted APIs | `cfg3` | `body_cfg3` |
| 4 | Commercial cloud without hosted APIs or shared HPC | `cfg4` | `body_cfg4` |
| 5 | Commercial cloud + hosted APIs without shared HPC | `cfg5` | `body_cfg5` |
| 6 | Shared HPC without hosted APIs or commercial cloud | `cfg6` | `body_cfg6` |
| 7 | Shared HPC + hosted APIs without commercial cloud | `cfg7` | `body_cfg7` |
| 8 | Both commercial cloud and shared HPC, with or without hosted APIs | `cfg8` | `body_cfg8` |

## Research activities, citation impact and controls

| Column | Manuscript term and coding |
|---|---|
| `topic_llm_gen` | Foundation model topic. Observed for 67,016 papers with identifiable compute and complete activity indicators. |
| `task_train_ft` | Training and fine-tuning, including parameter updates. |
| `task_prompt_agent` | Prompting and agentic inference. |
| `task_eval_bench` | Benchmarking and evaluation. |
| `log_citations` | Cumulative log citations, ln(1 + cumulative citations), including self-citations through the December 2026 OpenAlex snapshot. |
| `top_cited_10` | Top 10% cited status in the external OpenAlex primary topic × publication year reference cohort. |
| `top_cited_5`, `top_cited_1` | Top 5% and top 1% cited status in the same cohort. All three statuses are missing for 226 papers. |
| `team_size` | Log team size, ln(number of authors). |
| `organization_count` | Institutional collaboration size, ln(1 + number of organizations). |
| `strict_university_only` | All listed institutions are academic and have the ROR education type. |
| `dual_affiliation_only` | Among academic–industry papers, 1 when all affiliations can be verified and every industry-affiliated author is also academically affiliated. A verified industry-only author gives 0. Unresolved cases are missing. Coded 0 outside the mixed group. |
| `gpu_scale` | GPU scale, ln(1 + GPU count × peak non-Tensor FP16 TFLOP/s per GPU). Observed for 10,860 ACL, EMNLP and NAACL papers with both quantities. |

Activities are nonexclusive. The citation cohort comprises journal articles, conference papers and preprints. The earlier publication period ends in 2024 and uses the same citation snapshot. All logarithms are natural and the transformed values are ready for use.

## Result files

The `rq*_models.csv` files give eligible, complete and effective sample counts, singleton losses, cluster counts and within-model R² by specification and outcome. Match coefficient files by research question, specification, outcome and institution effect, then select the term. Omitted coefficients are flagged. Binary dependent variables use probability units in the regression exports and percentage points in the exhibits. Log citations remain in log units. Confidence intervals are pointwise 95% intervals with two-way clustering.

For RQ3, join the sample, contribution and term files on specification and outcome, with target, block and mediator identifying finer rows. Component products sum to the baseline minus full-model coefficient. A share is displayed only when the baseline confidence interval excludes zero and the component is identified. The supplemental files prefixed `s09_extra_` extend the joint decomposition to stricter citation outcomes. The RQ4 contrast files report configuration-specific comparisons only when each group contains at least 50 effective observations.
