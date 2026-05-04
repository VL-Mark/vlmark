import re
from typing import List, Optional, Tuple

from extraction.normalizer import normalize, normalize_number, tokenize
from extraction.types import AnswerSchema, CascadeStage, ParseResult, QuirkProfile, SchemaResult

neg_markers = frozenset({
    "not", "isn't", "isnt", "rather", "instead", "don't", "dont",
    "doesn't", "doesnt", "never", "no", "incorrect", "wrong",
})

alias_table: dict[str, list[str]] = {
    "yes": ["yeah", "yep", "correct", "true", "affirmative", "right"],
    "no": ["nope", "incorrect", "false", "negative", "wrong"],
    "true": ["yes", "correct", "affirmative"],
    "false": ["no", "incorrect", "negative"],
}

commitment_negative = re.compile(
    r"\b(is|are|answer is|answer:|chose|choosing|select|selecting|therefore|thus|hence|so|conclude|concludes)\b",
    re.IGNORECASE,
)
commitment_unsure = re.compile(
    r"\b(might|may|could|perhaps|possibly|probably|likely|unsure|unclear|not sure)\b",
    re.IGNORECASE,
)


def extract_cascade(
        response: str,
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
        quirk_profile: Optional[QuirkProfile] = None,
) -> ParseResult:
    stages: List[Tuple[CascadeStage, Optional[str]]] = [
        (CascadeStage.EXACT_MATCH, stage1_exact(response, ground_truth)),
    ]

    if quirk_profile:
        stages.append((CascadeStage.ANCHOR, stage2_anchor(response, ground_truth, schema, row_index, quirk_profile)))

    stages += [
        (CascadeStage.TYPE_COND, stage3_type_conditional(response, ground_truth, schema, row_index)),
        (CascadeStage.LAST_MENTION, stage4_last_mention(response, ground_truth, schema, row_index)),
        (CascadeStage.COMMITMENT, stage5_commitment(response, ground_truth, schema, row_index)),
    ]

    for stage_enum, candidate in stages:
        if candidate is not None:
            return ParseResult(
                candidate=candidate,
                source_stage=stage_enum,
                raw_response=response,
                ground_truth=ground_truth,
            )

    return ParseResult(
        candidate=None,
        source_stage=CascadeStage.NO_PARSE,
        raw_response=response,
        ground_truth=ground_truth,
    )


def stage1_exact(response: str, ground_truth: str) -> Optional[str]:
    resp_stripped = response.strip()
    gt_stripped = ground_truth.strip()
    if resp_stripped.lower() == gt_stripped.lower():
        return ground_truth
    norm_response = normalize(resp_stripped)
    norm_gt = normalize(gt_stripped)
    if norm_gt and norm_response == norm_gt:
        return ground_truth
    return None


def stage2_anchor(
        response: str,
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
        quirk_profile: QuirkProfile,
) -> Optional[str]:
    q_schema = schema.per_question.get(row_index, schema.global_schema)
    tokens = tokenize(response)

    for anchor in quirk_profile.anchor_ngrams:
        anchor_tokens = tokenize(anchor.lower())
        n = len(anchor_tokens)
        for i in range(len(tokens) - n):
            window = [t.lower() for t in tokens[i:i + n]]
            if window == anchor_tokens:
                captured_tokens = tokens[i + n: i + n + 3]
                captured = " ".join(captured_tokens).strip()
                candidate = extract_by_schema(captured, ground_truth, q_schema, schema)
                if candidate is not None:
                    return candidate
    return None


def stage3_type_conditional(
        response: str,
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
) -> Optional[str]:
    q_schema = schema.per_question.get(row_index, schema.global_schema)

    if q_schema == AnswerSchema.SINGLE_LETTER:
        return extract_single_letter(response, ground_truth)

    if q_schema in (AnswerSchema.INTEGER, AnswerSchema.FLOAT):
        return extract_numeric(response, ground_truth, schema.numeric_tolerance or 0.0)

    if q_schema == AnswerSchema.SHORT_STRING:
        return extract_short_string(response, ground_truth)

    return None


def stage4_last_mention(
        response: str,
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
        negation_window: int = 5,
) -> Optional[str]:
    answer_space = build_answer_space(ground_truth, schema, row_index)
    if not answer_space:
        return None

    raw_tokens = tokenize(response)
    norm_tokens = [re.sub(r"[^\w]", "", t).lower() for t in raw_tokens]
    last_match: Optional[str] = None

    for candidate in answer_space:
        cand_tokens = tokenize(normalize(candidate))
        if not cand_tokens:
            continue
        cand_lower = [re.sub(r"[^\w]", "", t).lower() for t in cand_tokens]
        n = len(cand_lower)
        if not any(c for c in cand_lower):
            continue

        for i in range(len(norm_tokens) - n + 1):
            window = norm_tokens[i:i + n]
            if window == cand_lower:
                pre_window = raw_tokens[max(0, i - negation_window):i]
                pre_lower = {t.lower().rstrip("'s").rstrip("'s") for t in pre_window}
                if not pre_lower.intersection(neg_markers):
                    last_match = candidate

    return last_match


def stage5_commitment(
        response: str,
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
) -> Optional[str]:
    answer_space = schema.answer_space
    if not answer_space:
        return None

    q_schema = schema.per_question.get(row_index, schema.global_schema)
    if q_schema not in (AnswerSchema.SINGLE_LETTER,):
        option_set = schema.option_sets.get(row_index)
        if not option_set:
            return None

    best_candidate: Optional[str] = None
    best_score = -1

    for candidate in answer_space:
        score = score_commitment(response, candidate)
        if score > best_score:
            best_score = score
            best_candidate = candidate

    if best_score <= 0:
        return None

    if normalize(best_candidate or "") == normalize(ground_truth):
        return ground_truth
    return best_candidate


def score_commitment(response: str, candidate: str) -> int:
    pattern = re.compile(r'\b' + re.escape(candidate) + r'\b', re.IGNORECASE)
    mentions = len(pattern.findall(response))
    if mentions == 0:
        return 0

    positive_ctx = len(commitment_negative.findall(response))
    hedge_ctx = len(commitment_unsure.findall(response))
    return mentions + positive_ctx - hedge_ctx


def extract_single_letter(response: str, ground_truth: str) -> Optional[str]:
    gt_upper = ground_truth.strip().upper()
    pattern = re.compile(rf"\b({re.escape(gt_upper)})\b")
    if pattern.search(response):
        return ground_truth
    answer_letters = re.findall(r"\b([A-E])\b", response)
    if answer_letters:
        return answer_letters[-1].upper()
    return None


def extract_numeric(response: str, ground_truth: str, tolerance: float) -> Optional[str]:
    gt_val = normalize_number(ground_truth.strip())
    if gt_val is None:
        return None

    numbers = re.findall(r"-?[\d,]*\.?\d+(?:[eE][+-]?\d+)?", response)
    for num_str in reversed(numbers):
        val = normalize_number(num_str)
        if val is None:
            continue
        if tolerance == 0.0:
            if val == gt_val:
                return ground_truth
        else:
            if gt_val == 0:
                if val == 0:
                    return ground_truth
            elif abs(val - gt_val) / abs(gt_val) <= tolerance:
                return ground_truth

    try:
        from sympy import sympify, simplify
        for num_str in numbers:
            try:
                expr = sympify(num_str.replace(",", ""))
                gt_expr = sympify(str(gt_val))
                if simplify(expr - gt_expr) == 0:
                    return ground_truth
            except Exception:
                continue
    except ImportError:
        pass

    return None


def extract_short_string(response: str, ground_truth: str) -> Optional[str]:
    norm_gt = normalize(ground_truth)
    norm_response = normalize(response)

    if norm_gt and norm_response == norm_gt:
        return ground_truth

    for canonical, aliases in alias_table.items():
        if norm_gt == canonical or norm_gt in aliases:
            all_forms = [canonical] + aliases
            for form in all_forms:
                if normalize(response) == form:
                    return ground_truth
    return None


def extract_by_schema(
        text: str,
        ground_truth: str,
        q_schema: AnswerSchema,
        schema: SchemaResult,
) -> Optional[str]:
    if q_schema == AnswerSchema.SINGLE_LETTER:
        letters = re.findall(r"\b([A-E])\b", text)
        if letters:
            return letters[0].upper()
    elif q_schema in (AnswerSchema.INTEGER, AnswerSchema.FLOAT):
        numbers = re.findall(r"-?[\d,]*\.?\d+", text)
        if numbers:
            return numbers[0]
    else:
        candidate = text.split()[0] if text.split() else None
        if candidate and normalize(candidate) == normalize(ground_truth):
            return ground_truth
    return None


def build_answer_space(ground_truth: str, schema: SchemaResult, row_index: int) -> List[str]:
    if schema.answer_space:
        return schema.answer_space
    q_schema = schema.per_question.get(row_index, schema.global_schema)
    if q_schema == AnswerSchema.SHORT_STRING:
        option_set = schema.option_sets.get(row_index)
        if option_set:
            return option_set
        return [ground_truth]
    return []
