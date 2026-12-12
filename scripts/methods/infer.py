"""Score structured papers with a local five-head SciBERT checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

RESOURCE_LABELS = (
    "L1_INTERNAL",
    "L2_CLOUD",
    "L3_PUBLIC_HPC",
    "L4_EXTERNAL_API",
    "L5_OPEN_MODEL",
)
CHANNELS = ("l1_physical", "l2_cloud", "l3_shared_hpc", "l4_hosted_api")
EXCLUDED_SECTION_KINDS = {"abstract", "introduction", "background", "references"}
EXCLUDED_PATH_RE = re.compile(
    r"\b(?:"
    r"background|preliminar(?:y|ies)|related\s+works?|prior\s+works?|"
    r"previous\s+works?|literature\s+review|bibliograph(?:y|ies)|works\s+cited"
    r")\b",
    flags=re.I,
)


def section_path(section: dict[str, Any]) -> str:
    titles = section.get("path_titles")
    if isinstance(titles, list) and titles:
        return " / ".join(str(title) for title in titles if str(title).strip())
    return str(section.get("title_normalized") or section.get("title_raw") or "")


def section_exclusion_reason(section: dict[str, Any]) -> str | None:
    kind = str(section.get("section_kind") or "").strip().lower()
    if kind in EXCLUDED_SECTION_KINDS:
        return f"excluded_kind_{kind}"
    if EXCLUDED_PATH_RE.search(section_path(section)):
        return "excluded_path_pattern"
    return None


def iter_section_nodes(sections: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """Yield every nested section once in document order."""
    for section in sections:
        yield section
        children = section.get("children") or []
        if isinstance(children, list):
            yield from iter_section_nodes(children)


def content_token_budget(tokenizer: Any, max_length: int) -> int:
    special_count = int(tokenizer.num_special_tokens_to_add(pair=False))
    budget = max_length - special_count
    if budget <= 0:
        raise RuntimeError(
            f"max_length={max_length} does not leave content tokens after {special_count} special tokens"
        )
    return budget


def add_bert_special_tokens(tokenizer: Any, content_ids: list[int]) -> list[int]:
    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id
    if cls_token_id is None or sep_token_id is None:
        raise RuntimeError("the saved SciBERT tokenizer must define CLS and SEP token IDs")
    return [int(cls_token_id), *content_ids, int(sep_token_id)]


def iter_token_slices(token_count: int, content_budget: int, overlap_tokens: int) -> Iterable[tuple[int, int]]:
    if token_count <= 0:
        return
    if overlap_tokens < 0 or overlap_tokens >= content_budget:
        raise ValueError(
            f"overlap_tokens must be in [0, {content_budget - 1}], got {overlap_tokens}"
        )
    step = content_budget - overlap_tokens
    start = 0
    while start < token_count:
        end = min(start + content_budget, token_count)
        yield start, end
        if end >= token_count:
            break
        start += step



def chunks(paper, tokenizer, length=384, overlap=64):
    budget = content_token_budget(tokenizer, length)
    for section in iter_section_nodes(paper["sections"]):
        if section_exclusion_reason(section):
            continue
        text = str(section.get("text_direct") or "")
        if not text.strip():
            continue
        encoded = tokenizer(text, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True)
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        if len(ids) != len(offsets):
            raise ValueError("Invalid tokenizer offsets")
        for start, end in iter_token_slices(len(ids), budget, overlap):
            if offsets[end - 1][1] > offsets[start][0]:
                yield add_bert_special_tokens(tokenizer, ids[start:end])


def score_paper(paper, tokenizer, model, thresholds, batch_size=32):
    """Threshold the per-channel maxima across retained chunks. Never export text."""
    from itertools import islice
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    result = {"paper_id": paper["paper_id"], "chunks_scored": 0, **dict.fromkeys(CHANNELS, 0)}
    stream = chunks(paper, tokenizer)
    model.eval()
    with torch.inference_mode():
        while batch := list(islice(stream, batch_size)):
            inputs = tokenizer.pad({"input_ids": batch}, padding=True, return_tensors="pt")
            logits = model(**{name: tensor.to(model.device) for name, tensor in inputs.items()}).logits
            if logits.shape[1] != len(RESOURCE_LABELS):
                raise ValueError("Expected five scores in the documented order")
            maxima = torch.sigmoid(logits).amax(dim=0).tolist()
            for column, label, score in zip(CHANNELS, RESOURCE_LABELS, maxima):
                result[column] |= int(score >= thresholds[label])
            result["chunks_scored"] += len(batch)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True, help="Local structured papers in JSON Lines")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    if set(thresholds) != set(RESOURCE_LABELS) or not all(0 <= v <= 1 for v in thresholds.values()):
        raise ValueError("Invalid calibration thresholds")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True
    ).float().to(args.device)
    output = csv.DictWriter(sys.stdout, lineterminator="\n", fieldnames=["paper_id", "chunks_scored", *CHANNELS])
    output.writeheader()
    with args.papers.open(encoding="utf-8") as handle:
        for record in handle:
            if record.strip():
                output.writerow(score_paper(json.loads(record), tokenizer, model, thresholds))


if __name__ == "__main__":
    main()
