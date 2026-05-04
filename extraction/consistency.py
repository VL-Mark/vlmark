from typing import Dict, List, Optional

from extraction import cascade
from extraction.types import (
    Confidence,
    CascadeStage,
    QuirkProfile,
    SchemaResult,
    VotedResult,
    AnswerSchema,
)


def vote(
        response: str,
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
        quirk_profile: Optional[QuirkProfile],
) -> VotedResult:
    candidates: Dict[str, Optional[str]] = {}

    exact = cascade.stage1_exact(response, ground_truth)
    candidates[CascadeStage.EXACT_MATCH.value] = exact
    if exact is not None:
        return VotedResult(
            candidate=exact,
            confidence=Confidence.HIGH,
            votes=candidates,
        )

    if quirk_profile:
        candidates[CascadeStage.ANCHOR.value] = cascade.stage2_anchor(
            response, ground_truth, schema, row_index, quirk_profile
        )
    else:
        candidates[CascadeStage.ANCHOR.value] = None

    q_schema = schema.per_question.get(row_index, schema.global_schema)
    if q_schema in (AnswerSchema.INTEGER, AnswerSchema.FLOAT, AnswerSchema.SHORT_STRING):
        candidates[CascadeStage.TYPE_COND.value] = cascade.stage3_type_conditional(
            response, ground_truth, schema, row_index
        )

    candidates[CascadeStage.LAST_MENTION.value] = cascade.stage4_last_mention(
        response, ground_truth, schema, row_index
    )
    candidates[CascadeStage.COMMITMENT.value] = cascade.stage5_commitment(
        response, ground_truth, schema, row_index
    )

    non_none = [v for v in candidates.values() if v is not None]

    if not non_none:
        return VotedResult(
            candidate=None,
            confidence=Confidence.NONE,
            votes=candidates,
        )

    value_counts: Dict[str, int] = {}
    for v in non_none:
        value_counts[v] = value_counts.get(v, 0) + 1

    best_candidate = max(value_counts, key=lambda k: value_counts[k])
    best_count = value_counts[best_candidate]

    if best_count == len(non_none) and len(non_none) > 1:
        confidence = Confidence.HIGH
    elif best_count >= 2:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW

    return VotedResult(
        candidate=best_candidate,
        confidence=confidence,
        votes=candidates,
    )
