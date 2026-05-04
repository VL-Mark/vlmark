import re
from collections import Counter
from typing import Dict, List, Optional

from extraction.normalizer import token_count
from extraction.types import AnswerSchema, SchemaResult

single_letter_re = re.compile(r"^[A-Za-z]$")
int_re = re.compile(r"^-?\d+$")
float_re = re.compile(r"^-?[\d,]*\.[\d]+([eE][+-]?\d+)?$")

short_strong_token_max = 5
long_form_min_token = 20
schema_mode_threshold = 0.80

relaxed_tolerance = 0.05

def infer_schema(
        ground_truths: List[str],
        option_sets: Optional[List[Optional[List[str]]]] = None,
        relaxed_numeric: bool = False,
) -> SchemaResult:
    per_question: Dict[int, AnswerSchema] = {}
    schema_option_sets: Dict[int, List[str]] = {}

    for i, gt in enumerate(ground_truths):
        per_question[i] = classify_single(gt.strip())

    if option_sets:
        for i, opts in enumerate(option_sets):
            if opts:
                schema_option_sets[i] = opts

    counts = Counter(per_question.values())
    total = len(ground_truths)
    most_common_schema, most_common_count = counts.most_common(1)[0]

    if most_common_count / total >= schema_mode_threshold:
        global_schema = most_common_schema
    else:
        global_schema = AnswerSchema.MIXED

    numeric_tolerance = numeric_tol(ground_truths, global_schema, relaxed_numeric)

    answer_space: Optional[List[str]] = None
    if global_schema == AnswerSchema.SINGLE_LETTER:
        letters = sorted({gt.strip().upper() for gt in ground_truths if gt.strip()})
        answer_space = letters

    simplified_per_question: Dict[int, AnswerSchema] = {
        i: s for i, s in per_question.items() if s != global_schema
    }

    return SchemaResult(
        global_schema=global_schema,
        per_question=simplified_per_question,
        option_sets=schema_option_sets,
        numeric_tolerance=numeric_tolerance,
        answer_space=answer_space,
    )


def classify_single(gt: str) -> AnswerSchema:
    if single_letter_re.match(gt):
        return AnswerSchema.SINGLE_LETTER
    if int_re.match(gt):
        return AnswerSchema.INTEGER
    if float_re.match(gt):
        return AnswerSchema.FLOAT
    tc = token_count(gt)
    if tc <= short_strong_token_max:
        return AnswerSchema.SHORT_STRING
    if tc > long_form_min_token:
        return AnswerSchema.LONG_FORM
    return AnswerSchema.SHORT_STRING


def numeric_tol(
        ground_truths: List[str],
        schema: AnswerSchema,
        relaxed: bool,
) -> Optional[float]:
    base = relaxed_tolerance if relaxed else 0.0

    if schema in (AnswerSchema.INTEGER, AnswerSchema.FLOAT):
        return base

    if schema == AnswerSchema.MIXED:
        has_numeric = any(
            int_re.match(gt.strip()) or float_re.match(gt.strip())
            for gt in ground_truths
        )
        return base if has_numeric else None

    return None
