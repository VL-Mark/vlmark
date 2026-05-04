from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class AnswerSchema(str, Enum):
    SINGLE_LETTER = "single_letter"
    INTEGER = "integer"
    FLOAT = "float"
    SHORT_STRING = "short_string"
    LONG_FORM = "long_form"
    MIXED = "mixed"


class CascadeStage(str, Enum):
    EXACT_MATCH = "exact_match"
    ANCHOR = "anchor"
    TYPE_COND = "type_conditional"
    LAST_MENTION = "last_mention"
    COMMITMENT = "commitment_search"
    NO_PARSE = "no_parse"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


@dataclass
class SchemaResult:
    global_schema: AnswerSchema
    per_question: Dict[int, AnswerSchema] = field(default_factory=dict)
    option_sets: Dict[int, List[str]] = field(default_factory=dict)
    numeric_tolerance: Optional[float] = None
    answer_space: Optional[List[str]] = None


@dataclass
class QuirkProfile:
    model_id: str
    dataset_name: str
    anchor_ngrams: List[str] = field(default_factory=list)


@dataclass
class ParseResult:
    candidate: Optional[str]
    source_stage: CascadeStage
    raw_response: str
    ground_truth: str
    is_correct: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate": self.candidate,
            "source_stage": self.source_stage.value,
            "is_correct": self.is_correct,
            "raw_response": self.raw_response,
            "ground_truth": self.ground_truth,
        }


@dataclass
class VotedResult:
    candidate: Optional[str]
    confidence: Confidence
    votes: Dict[str, Optional[str]]
    is_correct: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate": self.candidate,
            "confidence": self.confidence.value,
            "votes": self.votes,
            "is_correct": self.is_correct,
        }


@dataclass
class ExtractionRecord:
    row_index: int
    ground_truth: str
    parse_result: ParseResult
    voted_result: VotedResult
    embedding_used: bool = False
    question: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "row_index": self.row_index,
            "ground_truth": self.ground_truth,
            "parse_result": self.parse_result.to_dict(),
            "voted_result": self.voted_result.to_dict(),
            "embedding_used": self.embedding_used,
        }


@dataclass
class ExtractionSummary:
    schema: AnswerSchema
    accuracy: float
    parser_precision_estimate: float
    parser_recall_estimate: float
    per_stage_attribution: Dict[str, int]
    embedding_fallback_count: int
    total_questions: int
    circular_accuracy: Optional[float] = None
    total_groups: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        summary_dict: Dict[str, Any] = {
            "schema": self.schema.value,
            "accuracy": self.accuracy,
            "parser_precision_estimate": self.parser_precision_estimate,
            "parser_recall_estimate": self.parser_recall_estimate,
            "per_stage_attribution": self.per_stage_attribution,
            "embedding_fallback_count": self.embedding_fallback_count,
            "total_questions": self.total_questions,
        }
        if self.circular_accuracy is not None:
            summary_dict["circular_accuracy"] = self.circular_accuracy
            summary_dict["total_groups"] = self.total_groups
        return summary_dict


@dataclass
class ExtractionReport:
    model_id: str
    dataset_name: str
    timestamp: str
    summary: ExtractionSummary
    records: List[ExtractionRecord]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "dataset_name": self.dataset_name,
            "timestamp": self.timestamp,
            "summary": self.summary.to_dict(),
            "records": [r.to_dict() for r in self.records],
        }
