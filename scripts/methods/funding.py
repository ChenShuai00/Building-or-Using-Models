"""Candidate-level funding rules for local, rights-cleared text."""
from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Any

REGISTRY = Path(__file__).resolve().with_name("rules") / "funders.csv"
TYPES = {"public_gov", "industry", "nonprofit_foundation", "university_internal", "unresolved"}
MODES = {"financial", "cloud credits", "API credits", "hardware", "HPC allocation", "unresolved"}
ORG_WORD = re.compile(r"\b(?:foundation|council|university|universities|institute|institution|laborator(?:y|ies)|lab|academy|agency|ministry|department|government|commission|program(?:me)?|project|fund|funds|center|centre|initiative|committee|association|corporation|company)\b", re.I)
PROPER = r"[A-ZÀ-Ý][A-Za-zÀ-ÿ0-9’'&*/−-]*"
CONNECT = r"(?:of|for|and|the|de|del|la|der|on|in|to|und|für|&|\+)\b"
NAME_RUN = re.compile(rf"\b{PROPER}(?:\s+(?:{PROPER}|{CONNECT})){{1,24}}")
SUPPORT = re.compile(r"\b(?:support(?:ed|s)?|fund(?:ed|ing|s)?|grants?|sponsor(?:ed|ship)?|financ(?:ed|ial)|awards?|fellowships?|scholarships?|donat(?:ed|ion)|gifts?|provided|providing|allocat(?:ed|ion)|access|computing time|compute credits|cloud credits)\b", re.I)
NEGATIVE = re.compile(r"\b(?:did not receive|received no|receives no|no (?:specific |external |third.party |additional )?(?:funding|financial support)|not (?:financially )?(?:funded|supported)|without (?:external |third.party )?funding)\b", re.I)
DISCLAIMER = re.compile(r"(?:opinions|views|conclusions).{0,130}(?:not necessarily|not reflect|not be interpreted)|no official endorsement|competing (?:financial )?interests|financial interests|financial activities outside", re.I)
GRANT_IDENTIFIER = re.compile(r"(?<![\w/])(?:[A-Za-z]\.\d+(?:\.\d+)+|[A-Za-z]+\d[A-Za-z0-9]*(?:\.[A-Za-z0-9]+)+|\d+(?:\.\d+){2,}|[A-Za-z][A-Za-z0-9]*(?:(?:[-/_&]|\\_)[A-Za-z0-9]+)+|\d+(?:[-/&][A-Za-z0-9]+)+|[A-Za-z]*\d[A-Za-z0-9]{3,}(?:(?:[-/_&]|\\_)[A-Za-z0-9]+)*|\d{5,})(?![\w/])")
SHORT_GRANT = re.compile(r"\b(?:grant|award|project|allocation|agreement)\s*(?:(?:no\.?|number|#|code|ref(?:erence)?\.?|ID)\s*)?[.:#]?\s*([A-Z]?\d{1,5})(?![\w/.-])", re.I)
NON_GRANT = re.compile(r"^(?:RTX|GTX|A100|A6000|A40|H100|H200|V100|V40|P100|P40|3090|4090|2080|1080|GPT|CUDA|COVID|ICLR|ICML|NeurIPS|CVPR|EMNLP|ACL|ISBN|ISSN|http|www)", re.I)


def unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def spans(text: str) -> list[tuple[int, int, str]]:
    cuts = [0]
    for match in re.finditer(r"\n\s*\n|(?<=[.!?])\s+(?=[A-Z])", text):
        prefix = text[max(0, match.start() - 12):match.start()]
        if re.search(r"(?:No|Nos|Dr|Prof|Ltd|Inc|Corp|Co|P|C|K|St|U\.S|U\.K|Ph\.D|e\.g|i\.e|e\.V)\.$", prefix):
            continue
        if re.search(r"\b[A-Z]\.$", prefix):
            continue
        if re.search(r"who funded|what support was needed", text[cuts[-1]:match.start()], re.I):
            if not re.search(r"\?\s*\S", text[cuts[-1]:match.start()]):
                continue
        cuts.append(match.end())
    cuts.append(len(text))
    result = []
    for left, right in zip(cuts, cuts[1:]):
        segment = text[left:right]
        start = left + len(segment) - len(segment.lstrip())
        end = right - len(segment) + len(segment.rstrip())
        if start < end:
            result.append((start, end, text[start:end]))
    return result


def type_from_name(name: str) -> tuple[str, str]:
    if re.search(r"\b(?:university|universities|institute|laboratory|lab|academy|supercomputing (?:centre|center))\b", name, re.I):
        return "university_internal", "institution keyword"
    if re.search(r"\b(?:government|ministry|municipal|department of|national research agency|science and technology commission)\b", name, re.I):
        return "public_gov", "government or public program keyword"
    region = r"China|Province|Guangdong|Guangxi|Shanghai|Shenzhen|Beijing|Jiangsu|Zhejiang|Shaanxi|Hubei|Hunan|Shandong|Henan|Hebei|Sichuan|Chongqing|Fujian|Anhui|Jilin|Jiangxi|Liaoning|Yunnan|Tianjin|Heilongjiang|Gansu|Hainan|Ningxia|Qinghai|Xinjiang|Xizang|Inner Mongolia"
    public_fund = r"Natural (?:Science|Sciences) (?:Foundation|Fund)|Science and Technology (?:Program|Project)|Key (?:Research|R&D)|Basic and Applied Basic Research Foundation"
    if re.search(rf"(?:{public_fund}).*(?:{region})|(?:{region}).*(?:{public_fund})", name, re.I):
        return "public_gov", "public research fund or regional program"
    if re.search(r"\b(?:Corporation|Company|Co Ltd|Inc|Ltd)\b", name):
        return "industry", "company legal form"
    return "unresolved", "insufficient evidence"


class Extractor:
    def __init__(self, registry_path: Path = REGISTRY):
        with registry_path.open(encoding="utf-8", newline="") as stream:
            self.registry = list(csv.DictReader(stream))
        aliases = {}
        for entry in self.registry:
            assert entry["source_type"] in TYPES
            for alias in unique([entry["canonical_name"], *entry["aliases"].split("|")]):
                aliases[alias] = entry
        self.alias_lower = {key.casefold(): value for key, value in aliases.items()}
        self.alias_regex = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")(?![A-Za-z0-9])", re.I)

    def entities(self, text: str) -> list[dict[str, Any]]:
        entities = []
        for match in self.alias_regex.finditer(text):
            raw = match.group()
            if re.match(r"[-/]\d", text[match.end():]):
                # Exclude grant prefixes from the organization count.
                continue
            if len(raw) <= 5 and raw.islower():
                continue
            entry = self.alias_lower[raw.casefold()]
            entities.append({"start": match.start(), "end": match.end(), "raw_name": raw,
                             "canonical_name": entry["canonical_name"], "source_type": entry["source_type"],
                             "name_level": entry["name_level"], "name_method": "registry", "type_basis": "registry"})
        for run in NAME_RUN.finditer(text):
            name = run.group().strip()
            if not ORG_WORD.search(name):
                continue
            parts = [name]
            for connector in re.finditer(r"\s+and\s+", name):
                left, right = name[:connector.start()], name[connector.end():]
                if ORG_WORD.search(left) and ORG_WORD.search(right):
                    parts = [left, right]
                    break
            for part in parts:
                part = re.sub(r"\s+(?:and|the|of|for|in|und|on|to)$", "", part).strip()
                part = re.split(r"\s+(?:[A-Z]*\d[A-Z0-9/-]*|No|Nos|Grant|Grants|Award|Awards)\b", part)[0].strip()
                if len(part.split()) < 2 or len(part) < 7 or not ORG_WORD.search(part):
                    continue
                start = run.start() + name.index(part)
                end = start + len(part)
                if any(start < ent["end"] and ent["start"] < end for ent in entities):
                    continue
                if re.match(r"^(?:This|Our|The Authors|We|Acknowledg|Any Other|No Specific|Funding Transparency|Funding Information|Code Of|Human Evaluation)\b", part, re.I):
                    continue
                if re.fullmatch(r"Funding Initiative|Research Project|Research Fund|Research Program|Science and Technology|Support Program|Technology Promotion|Project Number|Project No|Grant Number", part, re.I):
                    continue
                source_type, basis = type_from_name(part)
                level = "program" if re.search(r"\b(?:program|programme|project|fund|funds|initiative)\b", part, re.I) and source_type != "industry" else "organization"
                entities.append({"start": start, "end": end, "raw_name": part, "canonical_name": part,
                                 "source_type": source_type, "name_level": level, "name_method": "source form", "type_basis": basis})
        entities.sort(key=lambda entry: (entry["start"], -entry["end"]))
        for entity in list(entities):
            following = re.match(r"\s*\(([A-Z][A-Z0-9&*.-]{1,12})\)", text[entity["end"]:])
            if following:
                acronym = following.group(1)
                for other in entities:
                    if other["raw_name"] == acronym:
                        for key in ["canonical_name", "source_type", "name_level", "type_basis"]:
                            other[key] = entity[key]
                        other["name_method"] = "local abbreviation"
        result = []
        for ent in entities:
            if result and ent["canonical_name"] == result[-1]["canonical_name"] and re.fullmatch(r"\s*\(?\s*", text[result[-1]["end"]:ent["start"]]):
                result[-1]["end"] = ent["end"]
                result[-1]["raw_name"] = text[result[-1]["start"]:ent["end"]]
                continue
            result.append(ent)
        return result


def grant_ids(text: str) -> list[str]:
    found = []
    excluded_spans = [(match.start(), match.end()) for match in re.finditer(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]+", text)]
    for match in GRANT_IDENTIFIER.finditer(text):
        if any(left <= match.start() < right for left, right in excluded_spans):
            continue
        identifier = match.group().rstrip("./-_")
        identifier = re.sub(r"^(?:No|NO)(?=\d)", "", identifier)
        digits = sum(char.isdigit() for char in identifier)
        if NON_GRANT.search(identifier) or re.fullmatch(r"(?:19|20)\d{2}(?:[-/]\d{2,4})?", identifier) or len(identifier) > 55:
            continue
        if digits >= 3 or (digits >= 2 and len(identifier) >= 7 and re.search(r"grant|project|award|allocat|agreement|No\.", text, re.I)):
            found.append(identifier)
    for match in SHORT_GRANT.finditer(text):
        identifier = match.group(1)
        if not re.fullmatch(r"(?:19|20)\d{2}", identifier) and not NON_GRANT.search(identifier):
            found.append(identifier)
    return unique(found)


def support_modes(text: str) -> list[str]:
    result = []
    cloud = bool(re.search(r"(?:cloud|AWS|Azure|GCP).{0,45}(?:credits?|coupons?|vouchers?)|(?:credits?|coupons?|vouchers?).{0,35}(?:cloud|AWS|Azure|GCP)", text, re.I))
    api = bool(re.search(r"\bAPI\b.{0,35}(?:credits?|quota|tokens?)|(?:credits?|quota|tokens?).{0,25}\bAPI\b", text, re.I))
    if cloud:
        result.append("cloud credits")
    if api:
        result.append("API credits")
    if re.search(r"(?:donat|provid|loan|lend|gift|suppl).{0,65}(?:GPU|hardware|equipment|server|graphics card)|(?:GPU|hardware|equipment|server).{0,50}(?:donat|provid|loan|gift|support)", text, re.I):
        result.append("hardware")
    if re.search(r"(?:HPC|supercomput|comput(?:ing|e) (?:time|resources|allocation)|GPU (?:hours|time)).{0,80}(?:allocat|quota|access|time|provid|grant)|(?:allocat|access|computing time).{0,90}(?:HPC|supercomput|computing resources|IDRIS|GENCI|NSCC)", text, re.I):
        result.append("HPC allocation")
    money = bool(re.search(r"\b(?:funded|funding|financial|financed|grant|grants|fellowship|scholarship|monetary|funds)\b|\bgift\s+from\b|(?:faculty|research|PhD)\s+(?:research\s+)?award|under\s+(?:an?\s+)?award", text, re.I))
    if money and not (cloud or api or "hardware" in result or "HPC allocation" in result):
        result.append("financial")
    elif money and re.search(r"financial|monetary|research grant|funding (?:and|as well as)", text, re.I):
        result.append("financial")
    return result or ["unresolved"]


def local_region(sentence: str, entities: list[dict[str, Any]], index: int) -> tuple[int, int]:
    entity = entities[index]
    left_bound = entities[index - 1]["end"] if index else 0
    prefix = sentence[left_bound:entity["start"]]
    boundary = max(prefix.rfind(","), prefix.rfind(";"))
    conjunction = list(re.finditer(r"\band\b", prefix))
    if conjunction:
        boundary = max(boundary, conjunction[-1].end() - 1)
    start = left_bound + boundary + 1 if boundary >= 0 else left_bound
    end = entities[index + 1]["start"] if index + 1 < len(entities) else len(sentence)
    tail = sentence[entity["end"]:end]
    trailing_connector = re.search(r"[,;]\s*(?:(?:and|as well as)\s+)?(?:(?:a|an|the)\s+)?(?:(?:API|cloud|compute|GPU)\s+)?(?:credits?|quota|gift|support|funding|resources?)\s+(?:(?:were|was)\s+)?(?:provided\s+)?(?:by|from)\s+(?:(?:the|an?|our)\s+)?$|[,;]\s*(?:and\s+)?provided by\s+(?:the\s+)?$", tail, re.I)
    if trailing_connector:
        end = entity["end"] + trailing_connector.start()
    return start, end



def candidates(text: str, registry: Extractor | None = None):
    """Report support candidates and local cues without disclosing the source passage."""
    registry = registry or Extractor()
    for offset, _, sentence in spans(text):
        if not SUPPORT.search(sentence) or NEGATIVE.search(sentence) or DISCLAIMER.search(sentence):
            continue
        entities = registry.entities(sentence)
        for i, entity in enumerate(entities):
            begin, end = local_region(sentence, entities, i)
            clause = sentence[begin:end]
            yield {
                "provider": entity["canonical_name"],
                "sector_hint": entity["source_type"],
                "level": entity["name_level"],
                "position": offset + entity["start"],
                "grant_ids": grant_ids(clause),
                "support_cues": support_modes(clause),
            }
