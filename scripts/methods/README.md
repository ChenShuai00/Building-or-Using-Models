# Upstream measurement methods

These optional tools document how the paper-level indicators were constructed. The empirical replication starts from the released indicators. No original text, individual coding records, weak labels, adjudications, training partitions, credentials or model parameters accompany this directory. The original classification accuracy estimates cannot be independently regenerated from the release. Use only material you are entitled to process. Keep private inputs and model outputs outside the release directory.

## Provenance and scope

| File | Origin and function |
| --- | --- |
| [GUIDELINES.md](GUIDELINES.md) | English synthesis of Appendix A and the project coding rules, including the auxiliary training target. |
| [retrieval.py](retrieval.py) | Project term matcher, sentence splitter, context assembly and hit-preserving trimming. A new iterator exposes the rules without the original sampling or manual-coding infrastructure. |
| [acknowledgements.py](acknowledgements.py) | Project functions for extracting titled acknowledgements and detecting unheaded statements. Inspect the disposition before using a recovery. |
| [funding.py](funding.py) | Project name matching, grant recognition and support cues, with an English interface and 224 organization and program entries in [funders.csv](rules/funders.csv). These are candidate sectors, subject to reconciliation. Private corrections and paper-specific overrides are excluded. |
| [extract.py](extract.py) | Provider-independent request construction, output validation, weak-target coding and modality pooling. |
| [train_candist.py](train_candist.py) | Project training, calibration and evaluation code. Defaults use the selected SciBERT trial. The release enforces disjoint paper partitions and writes aggregate evaluation metrics only. |
| [infer.py](infer.py) | Project section traversal, exclusions and chunking, with a compact batch scorer and a paper-level CSV writer. |

## Candidate screening

The available later export supplies [32,695 lexical rules](rules/candidate_recall_terms.csv) and [35 retrieval expressions](rules/candidate_recall_patterns.csv). Cleaning removed eleven incidental vendor commands, flags, assignments and paths. The original pilot dictionary is unavailable and omitted. This rule set describes the later sampling stage only.

* The ten [negative rules](rules/negative_patterns.csv) are separate. The iterator flags these by default. Pass `suppress=True` to remove affected candidate categories before review. Rule hits are retrieval cues only.

Running `python scripts/methods/retrieval.py` from the package root loads and checks the available rules with the standard library. In Python, call `ScreeningRules().candidates(sections)` on pairs of section paths and direct text, separately for each paper. The iterator combines the hit with adjacent sentences, trims the input to 512 characters with priority given to the hit, and deduplicates within paper. Source identifiers refer to public hardware, cloud, facility and model catalogs, including the Hugging Face Hub and Epoch AI. Model identifiers retain their public namespaces.

## Classifiers and prompts

[Activities](prompts/activities.md) and [support modality](prompts/modality.md) retain the project instructions and output formats with examples removed. Use title and abstract for the former and individual support statements for the latter. The manuscript identifies GPT-6.1-sol for activities. The modality workflow records GPT-6-luna. Both use medium reasoning.

The original instructions for the teacher model and funder extraction are unavailable and omitted. The two released tasks are `activities` and `modality`.

`extract.extract(task, evidence, complete)` calls a supplied function that accepts chat messages and returns a JSON string. A preconfigured client can be adapted with `via_client(client, model, medium=True)`. There is no automatic external submission. Resolve unsupported or conflicting cases before aggregating. `combine_support` returns a missing value when no support decisions exist. `weak_targets` converts a user-supplied mapping of five candidate states to the training format.

## Optional training and inference

Use a separate Python 3.11 environment. [requirements.txt](requirements.txt) records the source environment (Python 3.11.15 and CUDA 12.8 build of PyTorch). For a CPU-only installation, choose the CPU build of PyTorch 2.7.1. Inference and training do not require a completion service. Obtain the public base checkpoint and tokenizer from [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased) or supply a local copy to `--model-name`. The fitted research checkpoint is excluded.

Provide a directory of UTF-8 JSON Lines files. Each line must have a unique paper identifier in `paper_id` shared by all passages from that paper, plus `window_text_model_raw512` or `window_text_raw`. Maintain disjoint sets of papers across training, calibration and final testing.

| Input | Additional fields |
| --- | --- |
| `trusted_train.jsonl`, `calibration.jsonl`, optional `test.jsonl` | `resource_labels`, a list of supported codes from the guidelines. An empty list means no positive head. |
| `candidate_train.jsonl` | Merge the fields returned by `weak_targets`, including minimum, maximum and initial target vectors. |
| Optional `boundary.jsonl` | `aux_target_l1_l5` and `aux_mask_l1_l5`, five-element binary vectors in L1–L5 order. A mask value of one selects an observed target. |

The selected run recorded 3,714 hard-label anchors, 30,000 teacher records and an additional 1,000 boundary training records repeated three times. These log counts describe training inputs. They do not refer to the paper-level activity validation sample. The auxiliary masked loss includes a dropout consistency penalty. The five output heads share a backbone. Only the first four measure provisioning. The `provisioning_only` entry in each evaluation summary reports their micro and macro F1 scores. Thresholds for a retrained model must be selected on its own calibration set.

The following commands assume local paths supplied in the indicated shell variables. Omit the boundary option when that input is unavailable, which changes the training objective.

```bash
python scripts/methods/train_candist.py \
  --model-name "$BASE_MODEL" --split-dir "$PRIVATE_SPLITS" \
  --boundary-aux-train-file "$PRIVATE_SPLITS/boundary.jsonl" --output-dir "$MODEL_RUN"
python scripts/methods/infer.py \
  --model "$MODEL_RUN/best_model" --thresholds "$MODEL_RUN/thresholds.json" \
  --papers "$PRIVATE_PAPERS" > "$MODEL_RUN/provisioning.csv"
```

For inference each line holds a `paper_id` and nested `sections`. Each node contains `section_kind`, `title_normalized`, `path_titles`, `text_direct` and optional `children`. Training uses sentence contexts. Corpus inference follows the production implementation with overlapping 384-token chunks (64-token overlap), excluding front matter and literature-review sections. A positive hit anywhere in the retained chunks activates the corresponding paper indicator. Check zero-chunk cases separately. The historical thresholds in L1–L5 order were 0.87, 0.95, 0.38, 0.93 and 0.50. Downstream reconciliation and review are reflected in the frozen analysis data.
