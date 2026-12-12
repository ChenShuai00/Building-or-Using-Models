"""Candidate screening and input formatting for authorized scientific text."""
from __future__ import annotations

import csv
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

RULE_DIR = Path(__file__).resolve().with_name("rules")
TIERS = {"tier_1_high_precision", "tier_2_broad_recall", "tier_3_weak_context"}
EXCLUDED_SECTION_RE = re.compile(
    r"\b(references?|bibliograph(?:y|ies)|works cited|relate(?:d)? works?|previous works?|"
    r"prior works?|background and related works?|literature review|related methods?|"
    r"comparisons? with (?:other )?(?:related|previous) (?:methods?|works?))\b",
    re.I,
)
ABBREVIATIONS = {"e.g.", "i.e.", "et al.", "fig.", "eq.", "sec.", "ref.", "vs.", "dr.", "prof."}


@dataclass
class Rule:
    rule_id: str
    value: str
    labels: tuple[str, ...]
    tier: str
    word_boundary: bool = False


@dataclass
class Node:
    next: dict[str, int] = field(default_factory=dict)
    fail: int = 0
    outputs: list[int] = field(default_factory=list)


class AhoMatcher:
    def __init__(self) -> None:
        self.nodes = [Node()]

    def add(self, term: str, rule_index: int) -> None:
        node_index = 0
        for char in term:
            node_index = self.nodes[node_index].next.setdefault(char, len(self.nodes))
            if node_index == len(self.nodes):
                self.nodes.append(Node())
        self.nodes[node_index].outputs.append(rule_index)

    def build(self) -> None:
        queue: deque[int] = deque()
        for child in self.nodes[0].next.values():
            queue.append(child)
            self.nodes[child].fail = 0
        while queue:
            node_index = queue.popleft()
            node = self.nodes[node_index]
            for char, child_index in node.next.items():
                queue.append(child_index)
                fail_index = node.fail
                while fail_index and char not in self.nodes[fail_index].next:
                    fail_index = self.nodes[fail_index].fail
                self.nodes[child_index].fail = self.nodes[fail_index].next.get(char, 0)
                self.nodes[child_index].outputs.extend(self.nodes[self.nodes[child_index].fail].outputs)

    def iter_matches(self, text: str) -> Iterable[tuple[int, int, int]]:
        node_index = 0
        for pos, char in enumerate(text):
            while node_index and char not in self.nodes[node_index].next:
                node_index = self.nodes[node_index].fail
            node_index = self.nodes[node_index].next.get(char, 0)
            for rule_index in self.nodes[node_index].outputs:
                yield rule_index, pos, node_index


def truthy(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def parse_labels(value: str) -> tuple[str, ...]:
    return tuple(part for part in re.split(r"[|,;]\s*|\s+", value or "") if part)


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text: str) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?。！？])\s+", text):
        candidate = text[start : match.start()].strip()
        tail = candidate[-12:].lower()
        if any(tail.endswith(abbr) for abbr in ABBREVIATIONS):
            continue
        if candidate:
            sentences.append(candidate)
        start = match.end()
    last = text[start:].strip()
    if last:
        sentences.append(last)
    return sentences


def is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def has_boundary(text: str, start: int, end: int) -> bool:
    left_ok = start <= 0 or not is_word_char(text[start - 1])
    right_ok = end >= len(text) or not is_word_char(text[end])
    return left_ok and right_ok


def read_term_rules(rule_dir: Path, include_tiers: set[str]) -> tuple[list[Rule], list[Rule], AhoMatcher, AhoMatcher]:
    insensitive_rules: list[Rule] = []
    sensitive_rules: list[Rule] = []
    insensitive_matcher = AhoMatcher()
    sensitive_matcher = AhoMatcher()
    path = rule_dir / "candidate_recall_terms.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            tier = str(row.get("recall_tier") or "")
            term = str(row.get("term") or "").strip()
            if not term or tier not in include_tiers:
                continue
            rule = Rule(
                rule_id=str(row.get("rule_id") or ""),
                value=term,
                labels=parse_labels(str(row.get("candidate_labels") or "")),
                tier=tier,
                word_boundary=truthy(str(row.get("word_boundary") or "")),
            )
            if truthy(str(row.get("case_sensitive") or "")):
                sensitive_matcher.add(term, len(sensitive_rules))
                sensitive_rules.append(rule)
            else:
                insensitive_matcher.add(term.lower(), len(insensitive_rules))
                insensitive_rules.append(rule)
    insensitive_matcher.build()
    sensitive_matcher.build()
    return insensitive_rules, sensitive_rules, insensitive_matcher, sensitive_matcher


def read_pattern_rules(rule_dir: Path, include_tiers: set[str]) -> list[tuple[Rule, re.Pattern[str]]]:
    out: list[tuple[Rule, re.Pattern[str]]] = []
    path = rule_dir / "candidate_recall_patterns.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            tier = str(row.get("recall_tier") or "")
            pattern = str(row.get("pattern") or "").strip()
            if not pattern or tier not in include_tiers:
                continue
            flags = 0 if truthy(str(row.get("case_sensitive") or "")) else re.I
            compiled = re.compile(pattern, flags)
            rule = Rule(
                rule_id=str(row.get("rule_id") or ""),
                value=pattern,
                labels=parse_labels(str(row.get("candidate_labels") or "")),
                tier=tier,
                word_boundary=truthy(str(row.get("word_boundary") or "")),
            )
            out.append((rule, compiled))
    return out


SECTION_ORDER = ["PREV", "HIT", "NEXT"]
SECTION_MARKER_RE = re.compile(r"\[(PREV|HIT|NEXT)\]\s*", re.I)

def split_window_sections(text: str) -> dict[str, str]:
    matches = list(SECTION_MARKER_RE.finditer(text or ""))
    if not matches:
        return {"HIT": normalize_space(text)}
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1).upper()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[name] = normalize_space(text[start:end])
    return sections


def compose_model_text(sections: dict[str, str]) -> str:
    return " ".join(sections.get(name, "") for name in SECTION_ORDER if sections.get(name, "")).strip()


def head(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return "." * limit
    return text[: limit - 3].rstrip() + "..."


def tail(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return "." * limit
    return "..." + text[-(limit - 3) :].lstrip()


def truncate_raw_model_text(raw_text: str, char_limit: int) -> dict[str, Any]:
    sections = split_window_sections(raw_text)
    model_raw = compose_model_text(sections)
    notes: list[str] = []
    if char_limit <= 0 or len(model_raw) <= char_limit:
        return {
            "window_text_model_raw512": model_raw,
            "char_length_model_raw": len(model_raw),
            "char_length_model_raw512": len(model_raw),
            "raw512_truncated": False,
            "raw512_truncation_notes": notes,
        }

    hit = sections.get("HIT") or model_raw
    prev = sections.get("PREV", "")
    nxt = sections.get("NEXT", "")
    notes.append("hit_preserving_raw512")

    if len(hit) >= char_limit:
        text = head(hit, char_limit)
        notes.append("hit_truncated")
        return {
            "window_text_model_raw512": text,
            "char_length_model_raw": len(model_raw),
            "char_length_model_raw512": len(text),
            "raw512_truncated": True,
            "raw512_truncation_notes": notes,
        }

    remaining = char_limit - len(hit)
    include_prev = bool(prev and remaining > 1)
    include_next = bool(nxt and remaining > 1)
    if not include_prev and not include_next:
        text = head(hit, char_limit)
        notes.append("context_dropped")
    else:
        separator_budget = int(include_prev) + int(include_next)
        context_budget = max(0, remaining - separator_budget)
        if include_prev and include_next:
            prev_budget = context_budget // 2
            next_budget = context_budget - prev_budget
        elif include_prev:
            prev_budget = context_budget
            next_budget = 0
        else:
            prev_budget = 0
            next_budget = context_budget

        prev_piece = tail(prev, prev_budget) if include_prev else ""
        next_piece = head(nxt, next_budget) if include_next else ""
        text = compose_model_text({"PREV": prev_piece, "HIT": hit, "NEXT": next_piece})
        notes.append("context_truncated")

    while len(text) > char_limit and nxt:
        overflow = len(text) - char_limit
        next_piece = head(next_piece, max(0, len(next_piece) - overflow - 1))
        text = compose_model_text({"PREV": prev_piece, "HIT": hit, "NEXT": next_piece})
    while len(text) > char_limit and prev:
        overflow = len(text) - char_limit
        prev_piece = tail(prev_piece, max(0, len(prev_piece) - overflow - 1))
        text = compose_model_text({"PREV": prev_piece, "HIT": hit, "NEXT": next_piece})
    if len(text) > char_limit:
        text = head(text, char_limit)
        notes.append("final_hard_trim")

    return {
        "window_text_model_raw512": text,
        "char_length_model_raw": len(model_raw),
        "char_length_model_raw512": len(text),
        "raw512_truncated": True,
        "raw512_truncation_notes": sorted(set(notes)),
    }


def compose_window(prev_sentence: str, hit_sentence: str, next_sentence: str) -> str:
    return "\n".join(
        part
        for part in [
            f"[PREV] {prev_sentence}" if prev_sentence else "",
            f"[HIT] {hit_sentence}",
            f"[NEXT] {next_sentence}" if next_sentence else "",
        ]
        if part
    )



class ScreeningRules:
    """Load once, then call candidates on the retained sections of each paper."""

    def __init__(self) -> None:
        self.insensitive, self.sensitive, self.lower_index, self.case_index = read_term_rules(RULE_DIR, TIERS)
        self.patterns = read_pattern_rules(RULE_DIR, TIERS)
        with (RULE_DIR / "negative_patterns.csv").open(encoding="utf-8") as handle:
            self.negative = [
                (row["pattern_id"], re.compile(row["pattern"], 0 if truthy(row["case_sensitive"]) else re.I),
                 set(parse_labels(row["suppresses_labels"])))
                for row in csv.DictReader(handle)
            ]

    def hits(self, sentence: str) -> Iterable[Rule]:
        for text, matcher, rules in (
            (sentence.lower(), self.lower_index, self.insensitive),
            (sentence, self.case_index, self.sensitive),
        ):
            for index, end, _ in matcher.iter_matches(text):
                rule = rules[index]
                if not rule.word_boundary or has_boundary(text, end + 1 - len(rule.value), end + 1):
                    yield rule
        for rule, pattern in self.patterns:
            if pattern.search(sentence):
                yield rule

    def candidates(self, sections: Iterable[tuple[str, str]], *, suppress: bool = False):
        """Iterate over (section path, direct prose) pairs. Return in-memory candidates only."""
        seen = set()
        for heading, prose in sections:
            if EXCLUDED_SECTION_RE.search(heading):
                continue
            sentences = split_sentences(prose)
            for i, sentence in enumerate(sentences):
                rules = list(self.hits(sentence))
                if not rules:
                    continue
                labels = {label for rule in rules for label in rule.labels}
                negatives = []
                for identifier, pattern, excluded in self.negative:
                    if pattern.search(sentence):
                        negatives.append(identifier)
                        if suppress:
                            labels.difference_update(excluded)
                if not labels:
                    continue
                text = compose_window(sentences[i-1] if i else "", sentence,
                                      sentences[i+1] if i+1 < len(sentences) else "")
                model_text = truncate_raw_model_text(text, 512)["window_text_model_raw512"]
                if model_text in seen:
                    continue
                seen.add(model_text)
                yield dict(section=heading, position=i, window_text_model_raw512=model_text,
                           rule_ids=sorted({rule.rule_id for rule in rules}),
                           candidate_labels=sorted(labels), negative_rules=negatives)


if __name__ == "__main__":
    rules = ScreeningRules()
    ids = {rule.rule_id for rule in rules.insensitive + rules.sensitive}
    if (len(ids), len(rules.patterns), len(rules.negative)) != (32695, 35, 10):
        raise ValueError("Unexpected rule counts")
    print("32,695 lexical rules, 35 retrieval patterns and 10 negative filters.")
