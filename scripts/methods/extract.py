"""Build prompts and validate structured replies, with no network calls at import."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ACTIVITIES = {"task_train_ft", "task_prompt_agent", "task_eval_bench", "topic_llm_gen"}
MODALITIES = {"monetary_grant", "in_kind_compute", "both", "none"}
RESOURCE_LABELS = [
    "L1_INTERNAL", "L2_CLOUD", "L3_PUBLIC_HPC", "L4_EXTERNAL_API", "L5_OPEN_MODEL"
]


def messages(task: str, evidence: str) -> list[dict[str, str]]:
    """Construct an instruction and one user document for a single task."""
    if task not in {"activities", "modality"} or not evidence.strip():
        raise ValueError("Supply a supported task and nonempty text")
    system = (HERE / "prompts" / f"{task}.md").read_text(encoding="utf-8").strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": evidence}]


def validate(task: str, response: str) -> dict:
    """Reject malformed or incomplete output. Never fill missing labels with zeros."""
    parsed = json.loads(response)
    if isinstance(parsed, dict):
        if task == "activities" and set(parsed) == ACTIVITIES:
            if all(type(v) is int and v in (0, 1) for v in parsed.values()):
                return parsed
        if task == "modality" and set(parsed) == {"funding_modality"}:
            if parsed["funding_modality"] in MODALITIES:
                return parsed
    raise ValueError(f"Invalid {task} response")


def extract(task: str, evidence: str, complete: Callable[[list[dict[str, str]]], str]) -> dict:
    """Use a caller-supplied local model or an approved completion service."""
    return validate(task, complete(messages(task, evidence)))


def via_client(client, model: str, *, medium: bool = False):
    """Adapt an externally configured chat completions client. No credentials are stored."""
    def complete(payload):
        options = {"reasoning_effort": "medium"} if medium else {}
        reply = client.chat.completions.create(model=model, messages=payload, **options)
        return reply.choices[0].message.content

    return complete


def weak_targets(states: dict[str, str]) -> dict:
    """Convert validated teacher decisions to the training script's ordered vectors."""
    if set(states) != set(RESOURCE_LABELS) or any(v not in ("yes", "no", "uncertain") for v in states.values()):
        raise ValueError("Expected five valid candidate states")
    values = [states[label] for label in RESOURCE_LABELS]
    return {
        "candidate_states": states,
        "candidate_allowed_min_l1_l5": [float(x == "yes") for x in values],
        "candidate_allowed_max_l1_l5": [float(x != "no") for x in values],
        "candidate_initial_target_l1_l5": [
            {"yes": 1.0, "no": 0.0, "uncertain": 0.5}[x] for x in values
        ],
    }


def combine_support(decisions: list[str]) -> str | None:
    """Pool monetary and in-kind evidence across statements from one paper."""
    labels = set(decisions)
    if not labels <= MODALITIES:
        raise ValueError("Unknown funding modality")
    if not labels:
        return None
    if "both" in labels or {"monetary_grant", "in_kind_compute"} <= labels:
        return "both"
    return next(iter(labels - {"none"}), "none")
