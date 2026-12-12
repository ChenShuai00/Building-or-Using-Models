#!/usr/bin/env python3
"""Fine-tune SciBERT with supervised anchors and CA_all candidate distillation."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RESOURCE_LABELS = [
    "L1_INTERNAL",
    "L2_CLOUD",
    "L3_PUBLIC_HPC",
    "L4_EXTERNAL_API",
    "L5_OPEN_MODEL",
]
L0_LABEL = "L0_NO_SPECIFIC_RESOURCE"
EVAL_LABELS = RESOURCE_LABELS + [L0_LABEL]
DEFAULT_MODEL = "allenai/scibert_scivocab_uncased"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require_dependencies() -> None:
    missing = [
        name for name in ["torch", "transformers"]
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise RuntimeError(
            "missing training dependencies: "
            + ", ".join(missing)
            + ". Install the optional methods requirements."
        )


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_line_no"] = line_no
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("_line_no", ""))


def row_text(row: dict[str, Any]) -> str:
    return str(row.get("window_text_model_raw512") or row.get("window_text_raw") or "")


def row_labels(row: dict[str, Any]) -> list[str]:
    labels = row.get("resource_labels")
    if not labels:
        labels = row.get("primary_labels") or row.get("labels") or []
    if isinstance(labels, str):
        try:
            labels = json.loads(labels)
        except json.JSONDecodeError:
            labels = [part.strip() for part in labels.replace(";", "|").replace(",", "|").split("|")]
    specific = [label for label in RESOURCE_LABELS if label in set(labels)]
    return specific or [L0_LABEL]


def target_vector(row: dict[str, Any]) -> list[float]:
    labels = set(row_labels(row))
    return [1.0 if label in labels else 0.0 for label in RESOURCE_LABELS]


def candidate_vector(row: dict[str, Any], field: str) -> list[float]:
    values = row.get(field)
    if not isinstance(values, list) or len(values) != len(RESOURCE_LABELS):
        raise ValueError(f"candidate row {row_id(row)} has invalid {field}")
    return [float(value) for value in values]


def candidate_initial_vector(row: dict[str, Any]) -> list[float]:
    return candidate_vector(row, "candidate_initial_target_l1_l5")


def candidate_min_vector(row: dict[str, Any]) -> list[float]:
    return candidate_vector(row, "candidate_allowed_min_l1_l5")


def candidate_max_vector(row: dict[str, Any]) -> list[float]:
    return candidate_vector(row, "candidate_allowed_max_l1_l5")


def aux_vector(row: dict[str, Any], field: str) -> list[float]:
    values = row.get(field)
    if not isinstance(values, list) or len(values) != len(RESOURCE_LABELS):
        raise ValueError(f"boundary aux row {row_id(row)} has invalid {field}")
    return [float(value) for value in values]


def aux_target_vector(row: dict[str, Any]) -> list[float]:
    return aux_vector(row, "aux_target_l1_l5")


def aux_mask_vector(row: dict[str, Any]) -> list[float]:
    return aux_vector(row, "aux_mask_l1_l5")


def resource_label_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(label for label in row_labels(row) if label in RESOURCE_LABELS)
    return counts


def candidate_state_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts = {label: {"yes": 0, "no": 0, "uncertain": 0, "missing": 0} for label in RESOURCE_LABELS}
    for row in rows:
        states = row.get("candidate_states") or {}
        for label in RESOURCE_LABELS:
            state = states.get(label)
            if state in {"yes", "no", "uncertain"}:
                counts[label][state] += 1
            else:
                counts[label]["missing"] += 1
    return counts


def aux_mask_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {label: 0 for label in RESOURCE_LABELS}
    for row in rows:
        try:
            mask = aux_mask_vector(row)
        except ValueError:
            continue
        for label, value in zip(RESOURCE_LABELS, mask):
            if value > 0:
                counts[label] += 1
    return counts


def compute_pos_weights_for_training(rows: list[dict[str, Any]], max_pos_weight: float) -> list[float]:
    if not rows:
        return [1.0 for _ in RESOURCE_LABELS]
    positive_mass = [0.0 for _ in RESOURCE_LABELS]
    for row in rows:
        vector = candidate_initial_vector(row) if row.get("_train_kind") == "candidate" else target_vector(row)
        for index, value in enumerate(vector):
            positive_mass[index] += float(value)
    total = float(len(rows))
    weights: list[float] = []
    for positive in positive_mass:
        negative = max(total - positive, 0.0)
        if positive <= 0:
            weights.append(1.0)
            continue
        weights.append(min(negative / positive, max_pos_weight))
    return weights


def vector_to_labels(vector: list[int | float], thresholds: dict[str, float] | None = None) -> list[str]:
    thresholds = thresholds or {label: 0.5 for label in RESOURCE_LABELS}
    labels = [
        label
        for label, value in zip(RESOURCE_LABELS, vector)
        if float(value) >= float(thresholds[label])
    ]
    return labels or [L0_LABEL]


def gold_eval_labels(row: dict[str, Any]) -> list[str]:
    labels = row_labels(row)
    return labels if labels != [] else [L0_LABEL]


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": tp + fn,
        "predicted_positive": tp + fp,
    }


def evaluate_predictions(
    rows: list[dict[str, Any]],
    probabilities: list[list[float]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    per_label: dict[str, dict[str, Any]] = {}
    exact = 0

    gold_sets = [set(gold_eval_labels(row)) for row in rows]
    pred_sets: list[set[str]] = []
    for scores in probabilities:
        labels = vector_to_labels(scores, thresholds)
        pred_sets.append(set(labels))
    for label in EVAL_LABELS:
        tp = fp = fn = 0
        for gold, pred in zip(gold_sets, pred_sets):
            gold_positive = label in gold
            pred_positive = label in pred
            if gold_positive and pred_positive:
                tp += 1
            elif not gold_positive and pred_positive:
                fp += 1
            elif gold_positive and not pred_positive:
                fn += 1
        per_label[label] = prf(tp, fp, fn)

    for gold, pred in zip(gold_sets, pred_sets):
        if gold == pred:
            exact += 1

    micro = prf(
        sum(int(per_label[label]["tp"]) for label in RESOURCE_LABELS),
        sum(int(per_label[label]["fp"]) for label in RESOURCE_LABELS),
        sum(int(per_label[label]["fn"]) for label in RESOURCE_LABELS),
    )
    macro_f1 = sum(float(per_label[label]["f1"]) for label in RESOURCE_LABELS) / len(RESOURCE_LABELS)
    min_f1 = min(float(per_label[label]["f1"]) for label in RESOURCE_LABELS)
    labels_below = [label for label in RESOURCE_LABELS if float(per_label[label]["f1"]) < 0.85]
    summary = {
        "created_at": utc_now(),
        "label_set": "primary_l1_l5_l0",
        "evaluated_labels": EVAL_LABELS,
        "target_labels": RESOURCE_LABELS,
        "row_counts": {"gold": len(rows), "evaluated_gold": len(rows), "predictions": len(rows), "matched": len(rows)},
        "exact_match": {"count": exact, "rate": exact / len(rows) if rows else 0.0},
        "primary_l1_l5": {
            "label_set": "primary_l1_l5",
            "target_labels": RESOURCE_LABELS,
            "micro": micro,
            "macro_f1": macro_f1,
            "min_f1": min_f1,
            "labels_below_0_85": labels_below,
            "passes_all_labels_f1_0_85": not labels_below,
        },
        "metric_key": "primary_l1_l5",
        "per_label": per_label,
        "thresholds": thresholds,
    }
    channels = RESOURCE_LABELS[:4]
    summary["provisioning_only"] = {
        "micro": prf(*(sum(int(per_label[label][key]) for label in channels)
                       for key in ("tp", "fp", "fn"))),
        "macro_f1": sum(float(per_label[label]["f1"]) for label in channels) / len(channels),
    }
    return summary


def write_per_label_csv(path: Path, per_label: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["label", "tp", "fp", "fn", "precision", "recall", "f1", "support", "predicted_positive"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label in EVAL_LABELS:
            writer.writerow({"label": label, **per_label[label]})


def tune_thresholds(
    rows: list[dict[str, Any]],
    probabilities: list[list[float]],
    *,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    values: list[float] = []
    current = threshold_min
    while current <= threshold_max + 1e-9:
        values.append(round(current, 6))
        current += threshold_step

    gold_vectors = [target_vector(row) for row in rows]
    for label_index, label in enumerate(RESOURCE_LABELS):
        best = (0.0, 0.0, 0.5)
        for threshold in values:
            tp = fp = fn = 0
            for gold_vec, score_vec in zip(gold_vectors, probabilities):
                gold_positive = gold_vec[label_index] >= 0.5
                pred_positive = score_vec[label_index] >= threshold
                if gold_positive and pred_positive:
                    tp += 1
                elif not gold_positive and pred_positive:
                    fp += 1
                elif gold_positive and not pred_positive:
                    fn += 1
            metric = prf(tp, fp, fn)
            candidate = (float(metric["f1"]), float(metric["precision"]), threshold)
            if candidate > best:
                best = candidate
        thresholds[label] = best[2]
    return thresholds


def write_eval_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    probabilities: list[list[float]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    summary = evaluate_predictions(
        rows,
        probabilities,
        thresholds,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metrics_summary.json", summary)
    write_per_label_csv(output_dir / "per_label_metrics.csv", summary["per_label"])
    return summary


def label_f1(summary: dict[str, Any], label: str) -> float:
    try:
        return float(summary["per_label"][label]["f1"])
    except (KeyError, TypeError, ValueError):
        return 0.0


def selection_score(
    summary: dict[str, Any],
    *,
    objective: str,
    macro_weight: float,
    l2_floor: float,
    l5_floor: float,
    weak_penalty: float,
) -> float:
    primary = summary["primary_l1_l5"]
    macro_f1 = float(primary["macro_f1"])
    min_f1 = float(primary["min_f1"])
    if objective == "macro_f1":
        return macro_f1
    if objective == "min_f1":
        return min_f1
    if objective == "macro_min_blend":
        return (macro_weight * macro_f1) + ((1.0 - macro_weight) * min_f1)
    if objective == "l2_l5_min_f1":
        return min(label_f1(summary, "L2_CLOUD"), label_f1(summary, "L5_OPEN_MODEL"))
    if objective == "weak_guarded_macro":
        l2_penalty = max(0.0, l2_floor - label_f1(summary, "L2_CLOUD"))
        l5_penalty = max(0.0, l5_floor - label_f1(summary, "L5_OPEN_MODEL"))
        return macro_f1 - (weak_penalty * (l2_penalty + l5_penalty))
    raise ValueError(f"unknown selection objective: {objective}")


def progress_enabled(mode: str) -> bool:
    return mode == "on" or (mode == "auto" and sys.stderr.isatty())


def progress_iter(iterable: Any, *, enabled: bool, **kwargs: Any) -> Any:
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    kwargs.setdefault("ascii", True)
    return tqdm(iterable, **kwargs)


def apply_train_limit(
    trusted_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not limit:
        return trusted_rows, candidate_rows
    if trusted_rows and candidate_rows:
        trusted_target = min(len(trusted_rows), max(1, limit // 2))
        candidate_target = min(len(candidate_rows), limit - trusted_target)
        if trusted_target + candidate_target < limit:
            trusted_target = min(len(trusted_rows), trusted_target + (limit - trusted_target - candidate_target))
        return trusted_rows[:trusted_target], candidate_rows[:candidate_target]
    if trusted_rows:
        return trusted_rows[:limit], []
    return [], candidate_rows[:limit]


def mark_train_rows(
    trusted_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {**row, "_train_kind": "trusted"} for row in trusted_rows
    ] + [
        {**row, "_train_kind": "candidate"} for row in candidate_rows
    ]


def repeat_rows(rows: list[dict[str, Any]], repeat: int) -> list[dict[str, Any]]:
    if repeat <= 1:
        return list(rows)
    repeated: list[dict[str, Any]] = []
    for _ in range(repeat):
        repeated.extend(rows)
    return repeated


def mark_boundary_aux_rows(rows: list[dict[str, Any]], repeat: int) -> list[dict[str, Any]]:
    return [
        {**row, "_train_kind": "boundary_aux"}
        for row in repeat_rows(rows, max(1, repeat))
    ]


def check_partitions(groups: dict[str, list[dict[str, Any]]]) -> None:
    """Check training, calibration and optional test partition boundaries by paper."""
    owners: dict[str, str] = {}
    for split, rows in groups.items():
        for row in rows:
            key = str(row.get("paper_id") or "").strip()
            if not key or not row_text(row).strip():
                raise ValueError(f"{split} requires both paper_id and nonempty model text")
            if owners.setdefault(key, split) != split:
                raise ValueError(f"Paper overlap between {owners[key]} and {split}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--trusted-train-file")
    parser.add_argument("--candidate-train-file")
    parser.add_argument("--calib-file")
    parser.add_argument("--test-file")
    parser.add_argument("--boundary-aux-train-file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=6.51005333489e-06)
    parser.add_argument("--weight-decay", type=float, default=0.0844766060135)
    parser.add_argument("--warmup-ratio", type=float, default=0.00262314633355)
    parser.add_argument("--max-pos-weight", type=float, default=30.8326110427)
    parser.add_argument("--disable-pos-weight", action="store_true")
    parser.add_argument("--supervised-loss-weight", type=float, default=0.738324682128)
    parser.add_argument("--candidate-loss-weight", type=float, default=1.67284812258)
    parser.add_argument("--boundary-aux-loss-weight", type=float, default=1.0)
    parser.add_argument("--boundary-aux-consistency-weight", type=float, default=0.1)
    parser.add_argument("--boundary-aux-repeat", type=int, default=3)
    parser.add_argument("--tau-conf", type=float, default=0.875907983063)
    parser.add_argument("--out-of-candidate-threshold", type=float, default=0.978403866418)
    parser.add_argument("--out-of-candidate-weight", type=float, default=0)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument(
        "--selection-objective",
        choices=["macro_f1", "min_f1", "macro_min_blend", "l2_l5_min_f1", "weak_guarded_macro"],
        default="weak_guarded_macro",
    )
    parser.add_argument("--selection-macro-weight", type=float, default=0.7)
    parser.add_argument("--selection-l2-floor", type=float, default=0.85)
    parser.add_argument("--selection-l5-floor", type=float, default=0.85)
    parser.add_argument("--selection-weak-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-boundary-aux", type=int)
    parser.add_argument("--limit-eval", type=int)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--progress", default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.boundary_aux_repeat < 1:
        raise RuntimeError("--boundary-aux-repeat must be >= 1")
    if args.boundary_aux_loss_weight < 0 or args.boundary_aux_consistency_weight < 0:
        raise RuntimeError("boundary aux loss weights must be non-negative")

    split_dir = Path(args.split_dir)
    trusted_train_file = Path(args.trusted_train_file) if args.trusted_train_file else split_dir / "trusted_train.jsonl"
    candidate_train_file = Path(args.candidate_train_file) if args.candidate_train_file else split_dir / "candidate_train.jsonl"
    calib_file = Path(args.calib_file) if args.calib_file else split_dir / "calibration.jsonl"
    test_file = Path(args.test_file) if args.test_file else split_dir / "test.jsonl"

    output_dir = Path(args.output_dir)
    print(
        "[start] "
        f"output={output_dir} model={args.model_name} epochs={args.epochs} "
        f"warmup_epochs={args.warmup_epochs} batch_size={args.batch_size}",
        flush=True,
    )
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"output exists under {output_dir}. Use --overwrite to replace it.")

    require_dependencies()
    print("[deps] importing torch and transformers", flush=True)
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    print(f"[device] {device}", flush=True)
    show_progress = progress_enabled(args.progress)

    trusted_rows_all = read_jsonl(trusted_train_file)
    candidate_rows_all = read_jsonl(candidate_train_file)
    trusted_rows, candidate_rows = apply_train_limit(trusted_rows_all, candidate_rows_all, args.limit_train)
    base_train_rows = mark_train_rows(trusted_rows, candidate_rows)
    boundary_aux_file = Path(args.boundary_aux_train_file) if args.boundary_aux_train_file else None
    boundary_aux_rows = read_jsonl(boundary_aux_file, args.limit_boundary_aux) if boundary_aux_file else []
    train_rows = base_train_rows + mark_boundary_aux_rows(boundary_aux_rows, args.boundary_aux_repeat)
    calib_rows = read_jsonl(calib_file, args.limit_eval)
    test_rows = read_jsonl(test_file, args.limit_eval) if test_file.exists() else []
    if not trusted_rows or not candidate_rows or not calib_rows:
        raise ValueError("Provide anchor, candidate and calibration records")
    check_partitions({"training": train_rows, "calibration": calib_rows, "test": test_rows})
    pos_weight_values = (
        [1.0 for _ in RESOURCE_LABELS]
        if args.disable_pos_weight
        else compute_pos_weights_for_training(base_train_rows, args.max_pos_weight)
    )
    print(
        f"[data] trusted_train={len(trusted_rows)} candidate_train={len(candidate_rows)} "
        f"boundary_aux={len(boundary_aux_rows)} boundary_aux_repeat={args.boundary_aux_repeat} "
        f"calib={len(calib_rows)} test={len(test_rows)}",
        flush=True,
    )

    print("[model] loading tokenizer", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    class CandistDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            if row.get("_train_kind") == "candidate":
                labels = candidate_initial_vector(row)
                cand_min = candidate_min_vector(row)
                cand_max = candidate_max_vector(row)
                kind = 0
                aux_mask = [0.0 for _ in RESOURCE_LABELS]
            elif row.get("_train_kind") == "boundary_aux":
                labels = aux_target_vector(row)
                cand_min = labels
                cand_max = labels
                kind = 2
                aux_mask = aux_mask_vector(row)
            else:
                labels = target_vector(row)
                cand_min = labels
                cand_max = labels
                kind = 1
                aux_mask = [0.0 for _ in RESOURCE_LABELS]
            return {
                "text": row_text(row),
                "labels": labels,
                "candidate_min": cand_min,
                "candidate_max": cand_max,
                "aux_mask": aux_mask,
                "kind": kind,
            }

    class EvalDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            return {"text": row_text(row), "labels": target_vector(row)}

    def collate_train(batch: list[dict[str, Any]]) -> dict[str, Any]:
        encoded = tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["labels"] for item in batch], dtype=torch.float)
        encoded["candidate_min"] = torch.tensor([item["candidate_min"] for item in batch], dtype=torch.float)
        encoded["candidate_max"] = torch.tensor([item["candidate_max"] for item in batch], dtype=torch.float)
        encoded["aux_mask"] = torch.tensor([item["aux_mask"] for item in batch], dtype=torch.float)
        encoded["kind"] = torch.tensor([item["kind"] for item in batch], dtype=torch.long)
        return encoded

    def collate_eval(batch: list[dict[str, Any]]) -> dict[str, Any]:
        encoded = tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["labels"] for item in batch], dtype=torch.float)
        return encoded

    def predict(rows: list[dict[str, Any]], *, desc: str) -> list[list[float]]:
        loader = DataLoader(EvalDataset(rows), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_eval)
        model.eval()
        probs: list[list[float]] = []
        with torch.no_grad():
            for batch in progress_iter(loader, enabled=show_progress, desc=desc, unit="batch", leave=False):
                batch = {key: value.to(device) for key, value in batch.items()}
                labels = batch.pop("labels")
                _ = labels
                logits = model(**batch).logits
                probs.extend(torch.sigmoid(logits).detach().cpu().tolist())
        return probs

    def masked_bce_with_logits(logits: Any, targets: Any, mask: Any) -> Any:
        per_element = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
            reduction="none",
        )
        masked = per_element * mask
        return masked.sum() / mask.sum().clamp_min(1.0)

    def masked_symmetric_bernoulli_kl(logits_a: Any, logits_b: Any, mask: Any) -> Any:
        eps = 1e-6
        prob_a = torch.sigmoid(logits_a).clamp(eps, 1.0 - eps)
        prob_b = torch.sigmoid(logits_b).clamp(eps, 1.0 - eps)
        kl_ab = prob_a * (prob_a.log() - prob_b.log()) + (1.0 - prob_a) * (
            (1.0 - prob_a).log() - (1.0 - prob_b).log()
        )
        kl_ba = prob_b * (prob_b.log() - prob_a.log()) + (1.0 - prob_b) * (
            (1.0 - prob_b).log() - (1.0 - prob_a).log()
        )
        masked = 0.5 * (kl_ab + kl_ba) * mask
        return masked.sum() / mask.sum().clamp_min(1.0)

    def candist_batch_loss(
        logits: Any,
        labels: Any,
        candidate_min: Any,
        candidate_max: Any,
        aux_mask: Any,
        kind: Any,
        *,
        epoch: int,
        aux_logits_2: Any | None = None,
    ) -> tuple[Any, dict[str, float]]:
        supervised_mask = kind == 1
        candidate_mask = kind == 0
        boundary_aux_mask = kind == 2
        total_loss = logits.new_tensor(0.0)
        stats = {
            "supervised_rows": float(supervised_mask.sum().detach().cpu()),
            "candidate_rows": float(candidate_mask.sum().detach().cpu()),
            "boundary_aux_rows": float(boundary_aux_mask.sum().detach().cpu()),
            "boundary_aux_masked_labels": 0.0,
            "candidate_rows_kept": 0.0,
            "candidate_rows_out_of_candidate": 0.0,
            "candidate_uncertain_refined": 0.0,
            "candidate_high_conf_positive": 0.0,
            "candidate_high_conf_negative": 0.0,
            "supervised_loss": 0.0,
            "candidate_loss": 0.0,
            "boundary_aux_loss": 0.0,
            "boundary_aux_consistency_loss": 0.0,
        }
        if bool(supervised_mask.any()):
            supervised_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits[supervised_mask],
                labels[supervised_mask],
                pos_weight=pos_weight,
            )
            total_loss = total_loss + args.supervised_loss_weight * supervised_loss
            stats["supervised_loss"] = float(supervised_loss.detach().cpu())

        if bool(candidate_mask.any()):
            c_logits = logits[candidate_mask]
            c_min = candidate_min[candidate_mask]
            c_max = candidate_max[candidate_mask]
            c_targets = labels[candidate_mask].clone()
            row_weights = torch.ones(c_logits.shape[0], dtype=torch.float, device=c_logits.device)
            if epoch > args.warmup_epochs:
                probs = torch.sigmoid(c_logits.detach())
                uncertain = (c_min <= 0.0) & (c_max >= 1.0)
                high_pos = uncertain & (probs >= args.tau_conf)
                high_neg = uncertain & (probs <= (1.0 - args.tau_conf))
                mid = uncertain & ~high_pos & ~high_neg
                c_targets[uncertain] = probs[uncertain]
                c_targets[high_pos] = 1.0
                c_targets[high_neg] = 0.0

                outside_positive = (c_max <= 0.0) & (probs >= args.out_of_candidate_threshold)
                out_rows = outside_positive.any(dim=1)
                row_weights[out_rows] = args.out_of_candidate_weight
                stats["candidate_rows_out_of_candidate"] = float(out_rows.sum().detach().cpu())
                stats["candidate_uncertain_refined"] = float(mid.sum().detach().cpu())
                stats["candidate_high_conf_positive"] = float(high_pos.sum().detach().cpu())
                stats["candidate_high_conf_negative"] = float(high_neg.sum().detach().cpu())

            stats["candidate_rows_kept"] = float((row_weights > 0).sum().detach().cpu())
            per_element = torch.nn.functional.binary_cross_entropy_with_logits(
                c_logits,
                c_targets,
                pos_weight=pos_weight,
                reduction="none",
            )
            per_row = per_element.mean(dim=1) * row_weights
            denom = row_weights.sum().clamp_min(1.0)
            candidate_loss = per_row.sum() / denom
            total_loss = total_loss + args.candidate_loss_weight * candidate_loss
            stats["candidate_loss"] = float(candidate_loss.detach().cpu())

        if bool(boundary_aux_mask.any()):
            aux_logits = logits[boundary_aux_mask]
            aux_targets = labels[boundary_aux_mask]
            aux_label_mask = aux_mask[boundary_aux_mask]
            stats["boundary_aux_masked_labels"] = float(aux_label_mask.sum().detach().cpu())
            aux_loss = masked_bce_with_logits(aux_logits, aux_targets, aux_label_mask)
            if aux_logits_2 is not None and args.boundary_aux_consistency_weight > 0:
                aux_logits_second = aux_logits_2[boundary_aux_mask]
                aux_loss = 0.5 * (
                    aux_loss + masked_bce_with_logits(aux_logits_second, aux_targets, aux_label_mask)
                )
                consistency_loss = masked_symmetric_bernoulli_kl(
                    aux_logits,
                    aux_logits_second,
                    aux_label_mask,
                )
                total_loss = total_loss + args.boundary_aux_consistency_weight * consistency_loss
                stats["boundary_aux_consistency_loss"] = float(consistency_loss.detach().cpu())
            total_loss = total_loss + args.boundary_aux_loss_weight * aux_loss
            stats["boundary_aux_loss"] = float(aux_loss.detach().cpu())
        return total_loss, stats

    print("[model] loading sequence classifier", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(RESOURCE_LABELS),
        problem_type="multi_label_classification",
    ).to(device)

    train_loader = DataLoader(CandistDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate_train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    pos_weight = torch.tensor(pos_weight_values, dtype=torch.float, device=device)
    update_steps = max(1, math.ceil(len(train_loader) / max(args.grad_accum_steps, 1)) * args.epochs)
    warmup_steps = int(update_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, update_steps)

    best_score = float("-inf")
    best_macro = -1.0
    best_thresholds = {label: 0.5 for label in RESOURCE_LABELS}
    best_dir = output_dir / "best_model"
    history: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        print(f"[epoch {epoch}/{args.epochs}] training", flush=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_stats: Counter[str] = Counter()
        step_count = 0
        train_iter = progress_iter(
            train_loader,
            enabled=show_progress,
            desc=f"epoch {epoch}/{args.epochs}",
            unit="batch",
            leave=False,
        )
        for batch_index, batch in enumerate(train_iter, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            candidate_min = batch.pop("candidate_min")
            candidate_max = batch.pop("candidate_max")
            aux_mask = batch.pop("aux_mask")
            kind = batch.pop("kind")
            logits = model(**batch).logits
            aux_logits_2 = None
            if args.boundary_aux_consistency_weight > 0 and bool((kind == 2).any()):
                aux_logits_2 = model(**batch).logits
            loss, batch_stats = candist_batch_loss(
                logits,
                labels,
                candidate_min,
                candidate_max,
                aux_mask,
                kind,
                epoch=epoch,
                aux_logits_2=aux_logits_2,
            )
            loss = loss / max(args.grad_accum_steps, 1)
            loss.backward()
            running_loss += float(loss.detach().cpu()) * max(args.grad_accum_steps, 1)
            running_stats.update(batch_stats)
            if batch_index % args.grad_accum_steps == 0 or batch_index == len(train_loader):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step_count += 1
            if hasattr(train_iter, "set_postfix"):
                train_iter.set_postfix(loss=f"{running_loss / batch_index:.4f}")

        calib_probs = predict(calib_rows, desc=f"epoch {epoch}/{args.epochs} calib")
        thresholds = tune_thresholds(
            calib_rows,
            calib_probs,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            threshold_step=args.threshold_step,
        )
        calib_summary = evaluate_predictions(calib_rows, calib_probs, thresholds)
        macro = float(calib_summary["primary_l1_l5"]["macro_f1"])
        score = selection_score(
            calib_summary,
            objective=args.selection_objective,
            macro_weight=args.selection_macro_weight,
            l2_floor=args.selection_l2_floor,
            l5_floor=args.selection_l5_floor,
            weak_penalty=args.selection_weak_penalty,
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            "optimizer_steps": step_count,
            "selection_objective": args.selection_objective,
            "calib_selection_score": score,
            "calib_macro_f1": macro,
            "calib_micro_f1": calib_summary["primary_l1_l5"]["micro"]["f1"],
            "calib_min_f1": calib_summary["primary_l1_l5"]["min_f1"],
            "thresholds": thresholds,
            "dr_stats": dict(running_stats),
        }
        history.append(epoch_record)
        print(
            f"[epoch {epoch}/{args.epochs}] "
            f"loss={epoch_record['train_loss']:.6f} "
            f"selection={score:.4f} "
            f"calib_macro_f1={macro:.4f} "
            f"calib_min_f1={calib_summary['primary_l1_l5']['min_f1']:.4f} "
            f"candidate_out={int(running_stats.get('candidate_rows_out_of_candidate', 0))} "
            f"boundary_aux_loss={running_stats.get('boundary_aux_loss', 0.0):.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_macro = macro
            best_thresholds = thresholds
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    calib_probs = predict(calib_rows, desc="calib final")
    calib_summary = write_eval_outputs(
        output_dir / "calib_eval",
        calib_rows,
        calib_probs,
        best_thresholds,
    )
    test_summary = None
    if test_rows:
        test_probs = predict(test_rows, desc="test final")
        test_summary = write_eval_outputs(
            output_dir / "test_eval",
            test_rows,
            test_probs,
            best_thresholds,
        )

    train_summary = {
        "created_at": utc_now(),
        "rows": {
            "trusted_train": len(trusted_rows),
            "candidate_train": len(candidate_rows),
            "boundary_aux": len(boundary_aux_rows),
            "boundary_aux_after_repeat": len(train_rows) - len(base_train_rows),
            "train_total": len(train_rows),
            "calib": len(calib_rows),
            "test": len(test_rows),
        },
        "device": str(device),
        "resource_heads": RESOURCE_LABELS,
        "derived_l0": L0_LABEL,
        "train_resource_label_counts": dict(resource_label_counts(trusted_rows)),
        "candidate_state_counts": candidate_state_counts(candidate_rows),
        "boundary_aux_mask_counts": aux_mask_counts(boundary_aux_rows),
        "pos_weight": {label: value for label, value in zip(RESOURCE_LABELS, pos_weight_values)},
        "selection_policy": {
            "objective": args.selection_objective,
            "macro_weight": args.selection_macro_weight,
            "l2_floor": args.selection_l2_floor,
            "l5_floor": args.selection_l5_floor,
            "weak_penalty": args.selection_weak_penalty,
            "best_calib_selection_score": best_score,
        },
        "candist_policy": {
            "yes": "{1}",
            "no": "{0}",
            "uncertain": "{0,1} with initial target 0.5 and DR refinement after warmup",
            "warmup_epochs": args.warmup_epochs,
            "tau_conf": args.tau_conf,
            "out_of_candidate_threshold": args.out_of_candidate_threshold,
            "out_of_candidate_weight": args.out_of_candidate_weight,
            "supervised_loss_weight": args.supervised_loss_weight,
            "candidate_loss_weight": args.candidate_loss_weight,
        },
        "boundary_aux_policy": {
            "loss": "masked BCE on aux_target_l1_l5 where aux_mask_l1_l5 is 1",
            "consistency": "dual-dropout symmetric Bernoulli KL on masked aux labels",
            "boundary_aux_loss_weight": args.boundary_aux_loss_weight,
            "boundary_aux_consistency_weight": args.boundary_aux_consistency_weight,
            "boundary_aux_repeat": args.boundary_aux_repeat,
            "limit_boundary_aux": args.limit_boundary_aux,
        },
        "best_thresholds": best_thresholds,
        "history": history,
        "calib_primary_l1_l5": calib_summary["primary_l1_l5"],
        "test_primary_l1_l5": test_summary["primary_l1_l5"] if test_summary else None,
    }
    write_json(output_dir / "thresholds.json", best_thresholds)
    write_json(output_dir / "train_summary.json", train_summary)
    print(
        "[done] "
        f"trusted_train={len(trusted_rows)} candidate_train={len(candidate_rows)} "
        f"calib={len(calib_rows)} test={len(test_rows)} "
        f"best_calib_selection_score={best_score:.4f} "
        f"best_calib_macro_f1={best_macro:.4f} output={output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
