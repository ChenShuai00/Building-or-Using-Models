"""Locate acknowledgement sections and recover unheaded funding statements."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

ACK_TITLE = re.compile(r"acknowledg(?:e)?ments?|acknowlegements?|致谢", re.IGNORECASE)
STOP_TITLE = re.compile(
    r"^(?:\d+[.\s]*)?(?:references|bibliography|appendi(?:x|ces)|supplementary|"
    r"broader impact|impact statement|limitations|ethic(?:s|al)?(?: statement)?|"
    r"prompts|keyword extraction|qa data generation|annotation guidelines|instructions|"
    r"additional experiments|implementation details|proofs?|hyperparameters|checklist)\b",
    re.IGNORECASE,
)


def clean_acknowledgement_text(text: str) -> str:
    """Remove parsed figure/table payloads but retain prose after funding logos."""
    text = re.sub(r"<details\b[^>]*>.*?(?:</details>|\Z)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<table\b[^>]*>.*?(?:</table>|\Z)", "", text, flags=re.IGNORECASE | re.DOTALL)
    # Image-associated OCR may be outside a <details> block. Remove the
    # image-to-caption span only when no acknowledgement prose intervenes.
    def remove_captioned_image(match: re.Match[str]) -> str:
        segment = match.group(0)
        if re.search(r"we (?:thank|acknowledge|gratefully|would like)|support|funded|grant", segment, re.IGNORECASE):
            return segment
        return ""
    text = re.sub(r"!\[[^\]]*\]\([^\n)]*\).*?\n\n(?:Figure|Fig\.|Table)\s+[A-Z]?\d+[^\n]*(?:\n(?!\n)[^\n]*)*",
                  remove_captioned_image, text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"!\[[^\]]*\](?:\([^\n)]*\))?", "", text)
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if STOP_TITLE.fullmatch(paragraph.lstrip("# ")):
            break
        if re.match(r"^(?:Figure|Fig\.|Table)\s+[A-Z]?\d+[.:\s]", paragraph, re.IGNORECASE):
            continue
        if all(line.strip().startswith("|") for line in paragraph.splitlines()):
            continue
        paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def heading(section: dict[str, Any]) -> str:
    return str(section.get("title_normalized") or section.get("title_raw") or "")


def is_acknowledgement(section: dict[str, Any]) -> bool:
    title = heading(section).lstrip("\\*# ")
    title = re.sub(r"^(?:\d+(?:\.\d+)*[.:]?|[A-Z][.)])\s+", "", title)
    kind = str(section.get("section_kind", "")).lower()
    return kind in {"acknowledgments", "acknowledgements"} or bool(
        ACK_TITLE.match(title)
        or re.match(r"^(?:further code|grant|disclosure of funding|contributions and|funding(?: disclosure and)?|annotation|conclusion\s*&|dicussion, conclusion\s*&|related work(?:, concluding remarks)? and)\s+acknowledg", title, re.IGNORECASE)
    )


def collect_acknowledgements(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select topmost acknowledgement sections without duplicating their children."""
    found = []
    for section in sections:
        if is_acknowledgement(section):
            found.append(section)
        else:
            found.extend(collect_acknowledgements(section.get("children", [])))
    return found


def section_text(section: dict[str, Any]) -> str:
    """Keep acknowledgement descendants, stopping before unrelated end matter."""
    parts = [str(section.get("text_direct") or "").strip()]
    for child in section.get("children", []):
        if STOP_TITLE.search(heading(child).strip()):
            break
        text = section_text(child)
        if text:
            parts.extend([heading(child), text])
    text = "\n\n".join(part for part in parts if part)
    if re.search(r"related work|conclu|contribution", heading(section), re.IGNORECASE):
        paragraphs = text.split("\n\n")
        for index, paragraph in enumerate(paragraphs):
            if re.match(r"^(?:Acknowledg|(?:We|The authors)\b.*?(?:thank|grateful|acknowledg)|This (?:work|research) (?:was|is) (?:supported|funded))", paragraph, re.IGNORECASE):
                return "\n\n".join(paragraphs[index:])
    return text


def extract_document(document: dict[str, Any]) -> dict[str, Any]:
    sections = collect_acknowledgements(document.get("sections", []))
    parts = [section_text(section) for section in sections]
    nonempty = [text for text in parts if text]
    text = clean_acknowledgement_text("\n\n".join(nonempty))
    status = "extracted" if text else ("empty_acknowledgement_section" if sections else "no_acknowledgement_heading_found")
    return {
        "acknowledgement_status": status,
        "acknowledgement_section_count": len(sections),
        "acknowledgement_heading": " | ".join(heading(section) for section in sections),
        "acknowledgement_text": text,
        "acknowledgement_char_count": len(text),
        "source_section_ids": " | ".join(str(section.get("section_id", "")) for section in sections),
        "source_line_ranges": " | ".join(f"{section.get('start_line', '')}-{section.get('end_line', '')}" for section in sections),
    }


ACK = r"acknowledg(?:e)?[\s-]*ments?"
INLINE_ACK = re.compile(rf"\b{ACK}\b\s*[:.\-–—]?", re.IGNORECASE)
THANKS = re.compile(
    r"\b(?:we|the authors?)\s+(?:(?:would|should)\s+(?:also\s+)?like\s+to\s+|"
    r"wish\s+to\s+|(?:also|sincerely|especially|particularly|gratefully|warmly|truly)\s+)*"
    r"(?:thank\b|are\s+(?:very\s+)?(?:grateful|thankful|indebted)\b|express\s+(?:our\s+)?(?:thanks|gratitude)\b|"
    r"appreciate\b[^.!?\n]{0,100}\b(?:reviewers?|feedback|help|comments|discussions|contributions)\b)", re.IGNORECASE,
)
FUNDING = re.compile(
    r"\b(?:this|the|our)\s+(?:research(?:\s+work)?|work|project|study|paper)\s+"
    r"(?:was|is|were|has been|have been|has received|received)\b[^.!?\n]{0,100}?"
    r"\b(?:support(?:ed)?|fund(?:ed|ing)?|sponsor(?:ed)?)\b|"
    r"\b(?:supported|funded|sponsored)\s+(?:(?:in\s+part|partially|partly)\s+)?"
    r"(?:by|under|through|via)\s+[^.!?\n]{0,120}?"
    r"\b(?:grant|foundation|council|scholarship|fellowship|NSF|NSFC|ERC|DARPA|EPSRC|NIH|DFG|EU|Horizon|National|Ministry)\b|"
    r"\backnowledges?\s+(?:financial\s+)?support\b", re.IGNORECASE,
)
ACK_PROSE = re.compile(
    r"\b(?:thank(?:s)?|grateful|gratitude|acknowledge|supported|funded|funding|grant|"
    r"scholarship|fellowship|sponsored|donated|financial support|opinions.*authors|views.*authors)\b", re.IGNORECASE,
)
FUNDER_CUE = re.compile(r"\b(?:grant|foundation|council|scholarship|fellowship|NSF|NSFC|ERC|DARPA|EPSRC|NIH|DFG|"
                        r"fund(?:ed|ing|s)?|sponsored|financial|National|Ministry|Horizon|NVIDIA|Microsoft|Google|Amazon|Huawei|"
                        r"University|HPC|supercomputing|computing resources)\b", re.IGNORECASE)
NONSTANDARD_ACK_HEADING = re.compile(r"^(?:\d+[.\s]*)?acknowledg(?:e)?(?:[\s-]*ments?)?\s*[.:]?$", re.IGNORECASE)
FUNDING_HEADING = re.compile(r"^(?:funding(?:\s+(?:disclosure|sources|statement|information|and.*))?|"
                             r"disclosure(?:\s+of)?\s+funding|financial\s+support|research\s+support|"
                             r"grants?\s+(?:and\s+funding|support))\s*[.:]?$", re.IGNORECASE)
REFERENCE = re.compile(r"\b(?:references|bibliography)\b", re.IGNORECASE)
CHECKLIST = re.compile(r"\b(?:checklist|paper checklist|questionnaire)\b", re.IGNORECASE)
PROMPT = re.compile(r"\b(?:prompt|dialogue|dialog|conversation|translation|generated (?:text|response)|"
                    r"example|annotation guidelines|questionnaire|model\s+(?:Qwen|GPT|Llama|Gemini|Claude)|"
                    r"case study|(?:Phi-?2|Phi)\s+model|model output|model response|attack response|fictional|fictitious)\b", re.IGNORECASE)
WEAK = re.compile(r"\b(?:acknowledg\w*|grateful|gratitude|thank(?:s)?|funding|funded|supported by|"
                  r"financial support|grant (?:no|number))\b", re.IGNORECASE)


def is_ack_heading(title: str) -> bool:
    if NONSTANDARD_ACK_HEADING.fullmatch(title.strip()):
        return True
    letters = re.sub(r"[^a-z]", "", title.lower())
    return letters.startswith(("ack", "akn", "awk")) and max(
        SequenceMatcher(None, letters, target).ratio()
        for target in ["acknowledge", "acknowledgement", "acknowledgements", "acknowledgment", "acknowledgments"]
    ) >= 0.84


def walk_sections(sections: list[dict[str, Any]], ancestors: tuple[str, ...] = ()):
    for section in sections:
        title = str(section.get("title_normalized") or section.get("title_raw") or "")
        yield section, ancestors
        yield from walk_sections(section.get("children", []), (*ancestors, title))


def find_evidence(text: str, title: str = "", ancestors: tuple[str, ...] = (), kind: str = "section") -> list[dict[str, Any]]:
    """Return explicit recoveries and ambiguous candidates with character offsets."""
    context = " / ".join((*ancestors, title))
    in_reference = kind in {"references", "bibliography"} or bool(REFERENCE.search(context))
    in_checklist = bool(CHECKLIST.search(context))
    example_context = bool(PROMPT.search(context))
    paragraphs = list(re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text))
    hits = []
    consumed_until = -1
    for index, match in enumerate(paragraphs):
        if index <= consumed_until:
            continue
        raw = match.group(0)
        explicit_title = is_ack_heading(title)
        if not WEAK.search(raw) and not FUNDING_HEADING.fullmatch(title.strip()) and not explicit_title and not THANKS.search(raw):
            continue
        table_or_graph = bool(re.search(r"<table|<details|^\s*\|", raw, re.IGNORECASE))
        clean = clean_acknowledgement_text(raw)
        if not clean:
            continue
        inline = INLINE_ACK.search(clean)
        thanks = THANKS.search(clean)
        funding = FUNDING.search(clean)
        inline_start = bool(inline and (inline.start() == 0 or re.search(r"[.!?:]\s*$|\n\s*$|\*\*\s*$", clean[:inline.start()])))
        if explicit_title:
            rule, start = "nonstandard_acknowledgement_heading", 0
        elif inline_start and (ACK_PROSE.search(clean[inline.end():]) or len(clean[inline.end():].strip()) < 10):
            rule, start = "inline_acknowledgement", inline.start()
        elif FUNDING_HEADING.fullmatch(title.strip()) and ACK_PROSE.search(clean):
            rule, start = "funding_section", 0
        elif thanks:
            rule, start = "thanks_statement", thanks.start()
        elif funding:
            rule, start = "funding_statement", 0 if funding.start() < 150 else funding.start()
        else:
            rule, start = "weak_keyword", 0
        excerpt = clean[start:].strip()
        end = match.end()
        if rule != "weak_keyword":
            for next_index in range(index + 1, min(index + 9, len(paragraphs))):
                following = clean_acknowledgement_text(paragraphs[next_index].group(0))
                continuing_ack = bool(THANKS.search(following) or FUNDING.search(following) or INLINE_ACK.search(following)
                                      or re.match(r"^(?:Any opinions|The views|The opinions|The content is solely|The authors.*(?:thank|grateful)|For the purpose of Open Access)", following, re.IGNORECASE))
                if not following or not (explicit_title or continuing_ack):
                    break
                if re.match(r"^(?:\[\d+\]|References\b|Figure\s+\d|Table\s+\d)", following, re.IGNORECASE):
                    break
                excerpt += "\n\n" + following
                end = paragraphs[next_index].end()
                consumed_until = next_index
        # Quotations and checklist questions are evidence candidates, never filled
        # into the acknowledgement field as if they were recovered acknowledgements.
        question_or_instruction = bool(re.search(r"\b(?:do (?:the |you )?authors|did you|please|should|must)\b", excerpt[:160], re.IGNORECASE))
        worker_instruction = bool(re.search(r"possible reasons for rejection|work may be rejected|"
                                            r"we appreciate your contributions|task description|annotation instructions|"
                                            r"thank you for (?:agreeing|participating)|we sincerely appreciate your time", context + " " + excerpt, re.IGNORECASE))
        technical_support = bool(rule == "funding_statement"
                                 and re.search(r"foundation models?|model ensemble|externality theory", excerpt, re.IGNORECASE)
                                 and not re.search(r"\b(?:grants?|funded|funding|financial|scholarship)\b", excerpt, re.IGNORECASE))
        quoted = bool(re.match(r'^["“>]', raw.lstrip()))
        ambiguous = (rule == "weak_keyword" or in_reference or in_checklist or table_or_graph
                     or (example_context and rule not in {"nonstandard_acknowledgement_heading", "funding_section"})
                     or (quoted and rule not in {"inline_acknowledgement", "funding_section"})
                     or (rule == "funding_statement" and not FUNDER_CUE.search(excerpt))
                     or question_or_instruction or worker_instruction or technical_support or len(excerpt) > 8_000
                     or (rule == "thanks_statement" and len(excerpt) < 45)
                     or (rule == "inline_acknowledgement" and len(INLINE_ACK.sub("", excerpt).strip()) < 20))
        hits.append({"rule": rule, "disposition": "candidate_requires_review" if ambiguous else "recovered",
                     "section_title": title, "section_kind": kind, "context": context,
                     "character_start": match.start(), "character_end": end,
                     "text": excerpt, "reference_context": in_reference, "checklist_context": in_checklist,
                     "example_context": example_context})
    return hits
