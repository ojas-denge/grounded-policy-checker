"""Conservative, evidence-first policy answer checker.

The rule engine intentionally supports only a narrow surface form. It returns
``needs_review`` when lexical evidence is not enough to establish entailment.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol


TOKEN_RE = re.compile(r"\b[\w]+(?:['’][\w]+)?\b", re.UNICODE)
SENTENCE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")
NUMBER_RE = re.compile(
    r"\b(?P<bound>within|exactly|at\s+least|at\s+most|no\s+more\s+than|up\s+to)?\s*"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>business\s+days?|days?|weeks?|months?|years?|hours?|minutes?|%)?\b",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot|can't|mustn't|may not|prohibited|forbidden|ineligible)\b", re.I)
MODAL_RE = re.compile(r"\b(must|shall|may|can|should|will|cannot|can't|mustn't)\b", re.I)
QUALIFIER_RE = re.compile(
    r"\b(?:if|unless|only\s+if|except(?:\s+for)?|excluding|excluded|provided\s+that|subject\s+to)\b[^.!?;]*",
    re.I,
)
EXCEPTION_RE = re.compile(
    r"\b(?:except|unless|excluding|exclude(?:d|s)?|however|exception|notwithstanding|not\s+applicable|does\s+not\s+apply)\b",
    re.I,
)
STOPWORDS = frozenset(
    "a an the and or but if then of to for from in on at by with within is are was were be been being "
    "it this that these those they them their customer customers product products policy the answer "
    "may can must should will shall do does did has have had as into after before exactly least most up".split()
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int


@dataclass(frozen=True)
class Constraint:
    kind: str
    value: str
    operator: str = ""


@dataclass(frozen=True)
class TextUnit:
    id: str
    text: str
    span: Span
    section: tuple[str, ...] = ()
    is_exception: bool = False


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    span: Span
    tokens: tuple[str, ...]
    core_tokens: tuple[str, ...]
    polarity: str
    modality: str | None
    constraints: tuple[Constraint, ...]
    qualifiers: tuple[str, ...]
    section: tuple[str, ...] = ()
    decomposition_status: str = "sentence_level"
    parent_text: str | None = None


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    span: Span
    section: tuple[str, ...]
    relation: str
    checks: dict[str, str]


@dataclass(frozen=True)
class ClaimResult:
    claim: Claim
    verdict: str
    evidence_sufficiency: str
    evidence: tuple[Evidence, ...]
    reason: str


class SemanticAdapter(Protocol):
    """Experimental NLI hook; implementations must not silently override rules."""

    def compare(self, premise: str, hypothesis: str) -> tuple[str, float]:
        """Return (entailment|contradiction|neutral, score)."""


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(t.casefold().replace("’", "'") for t in TOKEN_RE.findall(text))


def _core(tokens: tuple[str, ...]) -> tuple[str, ...]:
    operators = {"not", "never", "no", "cannot", "can't", "mustn't", "may", "must", "can", "should", "will", "shall"}
    return tuple(t for t in tokens if t not in STOPWORDS and t not in operators and not t.isdigit())


def _sections(text: str) -> dict[int, tuple[str, ...]]:
    """Map line starts to their active Markdown heading path."""
    active: list[tuple[int, str]] = []
    result: dict[int, tuple[str, ...]] = {}
    offset = 0
    for line in text.splitlines(keepends=True):
        heading = re.match(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            level, title = len(heading.group(1)), heading.group(2).strip()
            active = [(lv, name) for lv, name in active if lv < level]
            active.append((level, title))
        result[offset] = tuple(name for _, name in active)
        offset += len(line)
    return result


def segment(text: str, prefix: str) -> list[TextUnit]:
    """Split text into traceable sentences, retaining section headings."""
    section_at = _sections(text)
    section_starts = list(section_at)
    units: list[TextUnit] = []
    for match in SENTENCE_RE.finditer(text):
        raw = match.group(0)
        if re.match(r"^\s*#{1,6}\s+", raw):
            continue
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        if right <= left:
            continue
        start, end = match.start() + left, match.start() + right
        position = bisect_right(section_starts, start) - 1
        active = section_at[section_starts[position]] if position >= 0 else ()
        body = text[start:end]
        units.append(TextUnit(f"{prefix}{len(units) + 1}", body, Span(start, end), active, bool(EXCEPTION_RE.search(body))))
    return units


def _constraints(text: str) -> tuple[Constraint, ...]:
    found: list[Constraint] = []
    for match in NUMBER_RE.finditer(text):
        value = match.group("value")
        unit = re.sub(r"\s+", " ", (match.group("unit") or "number").casefold())
        bound = re.sub(r"\s+", " ", (match.group("bound") or "unspecified").casefold())
        found.append(Constraint("quantity", f"{value} {unit}", bound))
    return tuple(found)


def _qualifiers(text: str) -> tuple[str, ...]:
    return tuple(re.sub(r"\s+", " ", m.group(0).strip().casefold()) for m in QUALIFIER_RE.finditer(text))


def _without_explicit_negation(text: str) -> tuple[str, ...]:
    negators = {"not", "never", "no", "cannot", "can't", "mustn't", "ineligible", "prohibited", "forbidden"}
    return tuple(token for token in _tokens(text) if token not in negators)


def make_claim(unit: TextUnit) -> Claim:
    tokens = _tokens(unit.text)
    negated = bool(NEGATION_RE.search(unit.text))
    modal_match = MODAL_RE.search(unit.text)
    return Claim(
        id=unit.id,
        text=unit.text,
        span=unit.span,
        tokens=tokens,
        core_tokens=_core(tokens),
        polarity="negative" if negated else "positive",
        modality=modal_match.group(1).casefold() if modal_match else None,
        constraints=_constraints(unit.text),
        qualifiers=_qualifiers(unit.text),
        section=unit.section,
        decomposition_status="sentence_level",
    )


CLAUSE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|can|could|may|must|will|shall|should|has|have|had|"
    r"does|do|did|go|goes|receive|receives|require|requires|take|takes|offer|offers|apply|applies|"
    r"process|processes|processed|eligible|accept|accepts|accepted|include|includes|"
    r"arrive|arrives|expire|expires|cost|costs|cover|covers)\b",
    re.I,
)


def _has_explicit_subject_predicate(text: str) -> bool:
    for verb in CLAUSE_VERB_RE.finditer(text):
        subject = _core(_tokens(text[:verb.start()]))
        if subject:
            return True
    return False


def decompose_answer_unit(unit: TextUnit) -> list[tuple[TextUnit, str, str | None]]:
    """Safely split a narrow form of coordinated independent clauses.

    Qualifiers remain on the clause where they occur. Ambiguous coordination is
    retained intact and marked unresolved instead of being split speculatively.
    """
    cuts = list(re.finditer(r",\s+(and|but)\s+", unit.text, re.I))
    if not cuts:
        return [(unit, "sentence_level", None)]
    if len(cuts) != 1 or unit.is_exception:
        return [(unit, "compound_unresolved", None)]
    cut = cuts[0]
    left_text = unit.text[:cut.start()].rstrip()
    right_text = unit.text[cut.end():].lstrip()
    # Require an explicit finite-verb cue on both sides. This rejects shared
    # subjects, fragments, and most cases where conjunction scope is unclear.
    if not left_text or not right_text or not _has_explicit_subject_predicate(left_text) or not _has_explicit_subject_predicate(right_text):
        return [(unit, "compound_unresolved", None)]
    left_start = unit.span.start
    left_end = left_start + len(left_text)
    right_start = unit.span.start + cut.end() + (len(unit.text[cut.end():]) - len(unit.text[cut.end():].lstrip()))
    left = TextUnit(f"{unit.id}.1", left_text, Span(left_start, left_end), unit.section, unit.is_exception)
    right = TextUnit(f"{unit.id}.2", right_text, Span(right_start, unit.span.end), unit.section, unit.is_exception)
    return [(left, "atomic_split", unit.text), (right, "atomic_split", unit.text)]


def _interval(constraint: Constraint) -> tuple[float, float] | None:
    """Return a comparable numeric interval for explicitly bounded quantities."""
    if constraint.kind != "quantity":
        return None
    unit_match = re.match(r"\s*(-?\d+(?:\.\d+)?)\s+(.+)$", constraint.value)
    if not unit_match:
        return None
    value, unit = float(unit_match.group(1)), unit_match.group(2)
    if unit == "number":
        return None
    op = constraint.operator
    if op == "exactly":
        return value, value
    if op in {"within", "at most", "no more than", "up to"}:
        return float("-inf"), value
    if op == "at least":
        return value, float("inf")
    return None


def _numeric_conflict(claim: Claim, evidence_text: str) -> bool:
    other = _constraints(evidence_text)
    if len(claim.constraints) != 1 or len(other) != 1:
        return False
    left, right = claim.constraints[0], other[0]
    left_unit = left.value.partition(" ")[2]
    right_unit = right.value.partition(" ")[2]
    if left_unit != right_unit:
        return False
    a, b = _interval(left), _interval(right)
    return bool(a and b and max(a[0], b[0]) > min(a[1], b[1]))


class EvidenceIndex:
    """A small inverted index used only to retrieve likely evidence units."""

    def __init__(self, units: list[TextUnit]):
        self.units = units
        self.by_id = {unit.id: unit for unit in units}
        self.core_by_id = {unit.id: set(_core(_tokens(unit.text))) for unit in units}
        self.postings: dict[str, set[str]] = {}
        for unit in units:
            for term in self.core_by_id[unit.id]:
                self.postings.setdefault(term, set()).add(unit.id)

    def retrieve(self, claim: Claim) -> list[tuple[float, TextUnit]]:
        terms = set(claim.core_tokens)
        candidate_ids: set[str] = set()
        for term in terms:
            candidate_ids.update(self.postings.get(term, ()))
        ranked = []
        for unit_id in candidate_ids:
            evidence_terms = self.core_by_id[unit_id]
            union = terms | evidence_terms
            score = len(terms & evidence_terms) / len(union) if union else 0.0
            if score >= 0.12:
                ranked.append((score, self.by_id[unit_id]))
        return sorted(ranked, key=lambda item: (-item[0], item[1].id))

    def top(self, claim: Claim, limit: int = 3) -> list[tuple[float, TextUnit]]:
        terms = set(claim.core_tokens)
        ranked = []
        for unit in self.units:
            evidence_terms = self.core_by_id[unit.id]
            union = terms | evidence_terms
            score = len(terms & evidence_terms) / len(union) if union else 0.0
            ranked.append((score, unit))
        return sorted(ranked, key=lambda item: (-item[0], item[1].id))[:limit]


def _same_scope(claim: Claim, evidence: TextUnit) -> bool:
    if not claim.section and not evidence.section:
        return True
    return claim.section == evidence.section


def _materially_related(claim: Claim, unit: TextUnit) -> bool:
    """Conservative guard for candidate evidence that could change this claim."""
    claim_terms = set(claim.core_tokens)
    evidence_terms = set(_core(_tokens(unit.text)))
    shared = claim_terms & evidence_terms
    if not shared:
        return False
    if unit.is_exception:
        return True
    if claim_terms <= evidence_terms or evidence_terms <= claim_terms:
        return True
    union = claim_terms | evidence_terms
    similarity = len(shared) / len(union) if union else 0.0
    return len(shared) >= 2 and similarity >= 0.5


def _evidence(claim: Claim, unit: TextUnit, relation: str, checks: dict[str, str]) -> Evidence:
    return Evidence(unit.id, unit.text, unit.span, unit.section, relation, checks)


def _compare(claim: Claim, unit: TextUnit) -> tuple[str, dict[str, str], str]:
    """Compare one claim and candidate; return relation/checks/reason."""
    ev_tokens = _tokens(unit.text)
    ev_core = _core(ev_tokens)
    c_core, e_core = set(claim.core_tokens), set(ev_core)
    checks: dict[str, str] = {
        "topic_overlap": "match" if c_core & e_core else "no_match",
        "scope": "match" if _same_scope(claim, unit) else "uncertain",
        "polarity": "match",
        "modality": "match" if (claim.modality or "") == ((MODAL_RE.search(unit.text).group(1).casefold()) if MODAL_RE.search(unit.text) else "") else "uncertain",
        "quantity": "match" if claim.constraints == _constraints(unit.text) else "uncertain",
        "qualifiers": "match" if claim.qualifiers == _qualifiers(unit.text) else "uncertain",
    }
    if not c_core or not (c_core & e_core):
        return "unrelated", checks, "No material terms align with this evidence unit."

    ev_neg = bool(NEGATION_RE.search(unit.text))
    # A visible exception or a mismatched scope cannot be ignored as a lexical detail.
    if not _same_scope(claim, unit):
        return "unclear", checks, "Relevant evidence appears under a different policy scope."
    evidence_qualifiers = _qualifiers(unit.text)
    if unit.is_exception and claim.qualifiers != evidence_qualifiers:
        checks["exception"] = "unresolved"
        return "unclear", checks, "Candidate evidence contains an exception that the claim does not resolve."

    polarity_differs = claim.polarity != ("negative" if ev_neg else "positive")
    same_surface_except_negation = _without_explicit_negation(claim.text) == _without_explicit_negation(unit.text)
    same_constraints = claim.constraints == _constraints(unit.text)
    same_qualifiers = claim.qualifiers == _qualifiers(unit.text)
    same_modality = checks["modality"] == "match"
    if c_core == e_core and polarity_differs and same_surface_except_negation and same_constraints and same_qualifiers and same_modality:
        checks["polarity"] = "conflict"
        return "contradiction", checks, "The same surface proposition has opposite explicit polarity in the reference."

    if (
        c_core == e_core
        and claim.polarity == ("negative" if ev_neg else "positive")
        and claim.qualifiers == _qualifiers(unit.text)
        and _numeric_conflict(claim, unit.text)
    ):
        checks["quantity"] = "disjoint_explicit_bounds"
        return "contradiction", checks, "The same fact has disjoint explicit numeric bounds in the claim and reference."

    # A claim may be supported only by a surface-exact clause, with every
    # recognized constraint and qualifier preserved. This deliberately abstains
    # on paraphrases and incomplete fragments.
    claim_norm = " ".join(claim.tokens)
    evidence_norm = " ".join(ev_tokens)
    exact_or_contained = claim_norm == evidence_norm or f" {claim_norm} " in f" {evidence_norm} "
    same_modality = checks["modality"] == "match"
    same_constraints = checks["quantity"] == "match"
    same_qualifiers = checks["qualifiers"] == "match"
    evidence_has_qualifier = bool(_qualifiers(unit.text)) or unit.is_exception
    if exact_or_contained and same_modality and same_constraints and same_qualifiers and not (evidence_has_qualifier and not claim.qualifiers):
        checks["entailment_rule"] = "surface_exact_with_constraints"
        return "support", checks, "The claim matches one evidence unit and preserves its recognized constraints."

    # Changed numeric bounds are not automatically contradictions (e.g. within
    # five days is compatible with within seven); route them to review.
    if c_core == e_core and claim.constraints != _constraints(unit.text):
        checks["quantity"] = "different_not_proven_conflict"
        return "unclear", checks, "The quantity differs, but the bound semantics do not prove a contradiction."
    return "unclear", checks, "Related evidence exists, but the narrow support rule cannot establish entailment."


class GroundedChecker:
    def __init__(self, semantic_adapter: SemanticAdapter | None = None):
        self.semantic_adapter = semantic_adapter

    def check(self, reference: str, answer: str) -> list[ClaimResult]:
        if not reference.strip():
            raise ValueError("reference text must not be empty")
        if not answer.strip():
            raise ValueError("answer text must not be empty")
        policy_units = segment(reference, "P")
        if not policy_units:
            raise ValueError("reference did not contain any text evidence units")
        evidence_index = EvidenceIndex(policy_units)
        answer_units = segment(answer, "C")
        claims: list[Claim] = []
        for unit in answer_units:
            for child, status, parent in decompose_answer_unit(unit):
                claim = make_claim(child)
                claims.append(replace(claim, decomposition_status=status, parent_text=parent))
        results: list[ClaimResult] = []
        for claim in claims:
            if claim.decomposition_status == "compound_unresolved":
                results.append(ClaimResult(claim, "needs_review", "ambiguous", (), "This sentence appears to contain multiple claims; the checker preserves it intact rather than risk detaching a qualifier."))
                continue
            # Contradiction-first: inspect every relevant candidate before accepting support.
            candidates = evidence_index.retrieve(claim)
            comparisons = [(score, p, *_compare(claim, p)) for score, p in candidates]
            if self.semantic_adapter is not None:
                # Experimental NLI is diagnostic only. It may help find a passage,
                # but it never changes the rule-engine verdict.
                compared_ids = {unit.id for _, unit, *_ in comparisons}
                semantic_pool = comparisons[:3]
                for score, unit in evidence_index.top(claim, limit=3):
                    if unit.id not in compared_ids and len(semantic_pool) < 3:
                        semantic_pool.append((score, unit, *_compare(claim, unit)))
                for score, unit, relation, checks, reason in semantic_pool:
                    if relation in {"unclear", "unrelated"}:
                        label, confidence = self.semantic_adapter.compare(unit.text, claim.text)
                        if label.casefold() != "neutral":
                            checks = dict(checks)
                            checks["experimental_nli"] = f"{label}:{confidence:.3f} (diagnostic only)"
                            if relation == "unrelated":
                                relation = "unclear"
                                reason = "Experimental NLI found a possible relation; semantic output is diagnostic only."
                            comparisons.append((score, unit, relation, checks, reason))
            contradictions = [(p, checks, reason) for _, p, rel, checks, reason in comparisons if rel == "contradiction"]
            supports = [(p, checks, reason) for _, p, rel, checks, reason in comparisons if rel == "support"]
            unclear = [(p, checks, reason) for _, p, rel, checks, reason in comparisons if rel == "unclear"]
            if contradictions:
                ev = tuple(_evidence(claim, p, "conflicts", checks) for p, checks, _ in contradictions)
                results.append(ClaimResult(claim, "contradicted", "conflicting", ev, contradictions[0][2]))
            elif supports and not any(
                checks.get("exception") == "unresolved"
                or checks.get("scope") == "uncertain"
                or _materially_related(claim, unit)
                for unit, checks, _ in unclear
            ):
                ev = tuple(_evidence(claim, p, "supports", checks) for p, checks, _ in supports)
                results.append(ClaimResult(claim, "supported", "sufficient", ev, supports[0][2]))
            elif unclear:
                supporting_evidence = tuple(_evidence(claim, p, "supports", checks) for p, checks, _ in supports)
                unresolved_evidence = tuple(_evidence(claim, p, "inconclusive", checks) for p, checks, _ in unclear)
                reason = (
                    "A candidate passage matches, but other materially relevant evidence remains unresolved."
                    if supports
                    else unclear[0][2]
                )
                results.append(ClaimResult(claim, "needs_review", "ambiguous", supporting_evidence + unresolved_evidence, reason))
            else:
                results.append(ClaimResult(claim, "not_established", "insufficient", (), "No candidate evidence unit was found; the document does not establish this claim."))
        return results


def result_dict(result: ClaimResult) -> dict[str, Any]:
    claim = asdict(result.claim)
    claim["constraints"] = [asdict(c) for c in result.claim.constraints]
    return {
        "claim": claim,
        "verdict": result.verdict,
        "evidence_sufficiency": result.evidence_sufficiency,
        "evidence": [asdict(e) for e in result.evidence],
        "reason": result.reason,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Conservatively audit answer claims against a policy document.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--answer", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        reference = args.reference.read_text(encoding="utf-8")
        answer = args.answer.read_text(encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))
    try:
        results = GroundedChecker().check(reference, answer)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({
        "format_version": 1,
        "engine": "grounded-rule-v1",
        "results": [result_dict(r) for r in results],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
