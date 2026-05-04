import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

from extraction import cascade
from extraction import consistency
from extraction import quirks
from extraction import schema
from extraction.file_reader import PredictionRow, find_prediction_files, read_prediction_file
from extraction.normalizer import normalize
from extraction.types import (
    AnswerSchema,
    Confidence,
    ExtractionRecord,
    ExtractionReport,
    ExtractionSummary,
    QuirkProfile,
    SchemaResult,
)

logger = logging.getLogger(__name__)


class ExtractionPipeline:
    def __init__(
            self,
            model_id: str,
            dataset_name: str,
            use_embedding_fallback: bool = True,
            verbose: bool = False,
            relaxed_numeric: bool = False,
            circular_eval: bool = False,
    ):
        self.model_id = model_id
        self.dataset_name = dataset_name
        self.use_embedding = use_embedding_fallback
        self.verbose = verbose
        self.relaxed_numeric = relaxed_numeric
        self.circular_eval = circular_eval
        self.schema: Optional[SchemaResult] = None
        self.quirks: Optional[QuirkProfile] = None

    def run(self, rows: List[PredictionRow]) -> ExtractionReport:
        ground_truths = [r.ground_truth for r in rows]
        predictions = [r.prediction for r in rows]
        option_sets = [r.options for r in rows]

        self.schema = schema.infer_schema(ground_truths, option_sets, relaxed_numeric=self.relaxed_numeric)

        if self.verbose:
            schema_counts = Counter(self.schema.per_question.values())
            global_count = len(rows) - len(self.schema.per_question)
            schema_counts[self.schema.global_schema] = schema_counts.get(self.schema.global_schema, 0) + global_count
            logger.debug(
                "[%s] Schema: global=%s | breakdown: %s",
                self.dataset_name,
                self.schema.global_schema.value,
                {k.value: v for k, v in schema_counts.items()},
            )
            if self.schema.answer_space:
                logger.debug("[%s] Answer space: %s", self.dataset_name, self.schema.answer_space)

        self.quirks = quirks.infer_quirks(
            predictions[:500], self.model_id, self.dataset_name, self.schema,
            ground_truths=ground_truths[:500],
        )

        if self.verbose:
            logger.debug(
                "[%s] Quirk profile: %d anchor n-gram(s): %s",
                self.dataset_name,
                len(self.quirks.anchor_ngrams),
                self.quirks.anchor_ngrams if self.quirks.anchor_ngrams else "(none)",
            )

        records: List[ExtractionRecord] = []
        total = len(rows)
        log_interval = max(1, total // 10)

        for i, row in enumerate(rows):
            record = self.extract_row(row, i)
            records.append(record)

            if self.verbose and (i + 1) % log_interval == 0:
                correct_so_far = sum(1 for r in records if r.voted_result.is_correct)
                logger.debug(
                    "[%s] Progress: %d/%d rows | running accuracy: %.1f%%",
                    self.dataset_name, i + 1, total, 100.0 * correct_so_far / (i + 1),
                )

        summary = self.summarize(records)

        if self.verbose:
            logger.debug(
                "[%s] Complete: accuracy=%.4f | precision_est=%.4f | recall_est=%.4f | embedding_fallbacks=%d",
                self.dataset_name,
                summary.accuracy,
                summary.parser_precision_estimate,
                summary.parser_recall_estimate,
                summary.embedding_fallback_count,
            )
            logger.debug("[%s] Stage attribution: %s", self.dataset_name, summary.per_stage_attribution)

        return ExtractionReport(
            model_id=self.model_id,
            dataset_name=self.dataset_name,
            timestamp=datetime.now().isoformat(),
            summary=summary,
            records=records,
        )

    def extract_row(self, row: PredictionRow, row_index: int) -> ExtractionRecord:
        assert self.schema is not None

        parse_result = cascade.extract_cascade(
            row.prediction, row.ground_truth, self.schema, row_index, self.quirks
        )

        voted_result = consistency.vote(
            row.prediction, row.ground_truth, self.schema, row_index, self.quirks
        )

        embedding_used = False
        q_schema = self.schema.per_question.get(row_index, self.schema.global_schema)

        if (
                self.use_embedding
                and q_schema == AnswerSchema.SHORT_STRING
                and voted_result.confidence in (Confidence.LOW, Confidence.NONE)
                and parse_result.candidate is not None
        ):
            threshold = 0.8
            try:
                from extraction.embedding import get_fallback
                fallback = get_fallback()
                if fallback.is_match(parse_result.candidate, row.ground_truth, threshold):
                    voted_result.confidence = Confidence.MEDIUM
                    voted_result.candidate = parse_result.candidate
                embedding_used = True
            except ImportError:
                pass

        parse_result.is_correct = evaluate_correct(
            parse_result.candidate, row.ground_truth, self.schema, row_index
        )
        voted_result.is_correct = evaluate_correct(
            voted_result.candidate, row.ground_truth, self.schema, row_index
        )

        if self.verbose:
            correct_marker = "+" if voted_result.is_correct else ("-" if voted_result.is_correct is False else "?")
            emb_tag = " [emb]" if embedding_used else ""
            logger.debug(
                "  [%s] row %4d | %-20s | conf=%-6s | %r -> gt=%r | %s%s",
                self.dataset_name,
                row_index,
                parse_result.source_stage.value,
                voted_result.confidence.value,
                parse_result.candidate,
                row.ground_truth,
                correct_marker,
                emb_tag,
            )

        return ExtractionRecord(
            row_index=row_index,
            ground_truth=row.ground_truth,
            parse_result=parse_result,
            voted_result=voted_result,
            embedding_used=embedding_used,
            question=row.question or None,
        )

    def summarize(self, records: List[ExtractionRecord]) -> ExtractionSummary:
        total = len(records)
        if total == 0:
            return ExtractionSummary(
                schema=self.schema.global_schema if self.schema else AnswerSchema.MIXED,
                accuracy=0.0,
                parser_precision_estimate=0.0,
                parser_recall_estimate=0.0,
                per_stage_attribution={},
                embedding_fallback_count=0,
                total_questions=0,
            )

        correct = sum(1 for r in records if r.voted_result.is_correct)
        accuracy = correct / total

        high_conf_records = [r for r in records if r.voted_result.confidence in (Confidence.HIGH, Confidence.MEDIUM)]
        if high_conf_records:
            precision_estimate = sum(1 for r in high_conf_records if r.voted_result.is_correct) / len(high_conf_records)
        else:
            precision_estimate = 0.0

        recall_estimate = sum(1 for r in records if r.voted_result.candidate is not None) / total

        embedding_count = sum(1 for r in records if r.embedding_used)

        stage_attr: Dict[str, int] = {}
        for r in records:
            if r.parse_result.is_correct:
                stage = r.parse_result.source_stage.value
                stage_attr[stage] = stage_attr.get(stage, 0) + 1

        circular_accuracy = None
        total_groups = None
        if self.circular_eval:
            from collections import defaultdict
            groups: dict = defaultdict(list)
            for r in records:
                gid = r.question if r.question else r.row_index
                groups[gid].append(r)
            total_groups = len(groups)
            circular_correct = sum(1 for g in groups.values() if all(r.voted_result.is_correct for r in g))
            circular_accuracy = circular_correct / total_groups if total_groups > 0 else 0.0

        return ExtractionSummary(
            schema=self.schema.global_schema,
            accuracy=accuracy,
            parser_precision_estimate=precision_estimate,
            parser_recall_estimate=recall_estimate,
            per_stage_attribution=stage_attr,
            embedding_fallback_count=embedding_count,
            total_questions=total,
            circular_accuracy=circular_accuracy,
            total_groups=total_groups,
        )


def detect_circular_eval(rows: List) -> bool:
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for row in rows:
        if row.question:
            groups[row.question].append(row)

    total_questions = len(groups)
    rotation_groups = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        option_lists = [tuple(r.options) for r in group if r.options]
        if len(option_lists) < 2:
            continue
        base = frozenset(option_lists[0])
        if all(frozenset(o) == base for o in option_lists[1:]) and len(set(option_lists)) > 1:
            rotation_groups += 1

    return total_questions > 0 and (rotation_groups / total_questions) >= 0.1


def extract_from_workdir(
        work_dir: Union[str, Path],
        model_id: str,
        datasets: Optional[List[str]] = None,
        use_embedding_fallback: bool = True,
        verbose: bool = False,
        relaxed_numeric: bool = False,
        circular_eval: Optional[bool] = None,
) -> List[ExtractionReport]:
    if verbose:
        import sys
        pkg_logger = logging.getLogger("extraction")
        if not pkg_logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(message)s"))
            pkg_logger.addHandler(handler)
            pkg_logger.propagate = False
        pkg_logger.setLevel(logging.DEBUG)

    work_dir = Path(work_dir)

    prediction_files = find_prediction_files(work_dir)

    if datasets:
        dataset_set = {d.lower() for d in datasets}
        prediction_files = [
            p for p in prediction_files
            if any(d in p.stem.lower() for d in dataset_set)
        ]

    if verbose:
        logger.debug("Found %d prediction file(s) in %s", len(prediction_files), work_dir)

    reports: List[ExtractionReport] = []
    for pred_file in prediction_files:
        dataset_name = pred_file.stem
        try:
            rows = read_prediction_file(pred_file)
        except Exception as e:
            print(f"Warning: could not read {pred_file}: {e}")
            continue

        if not rows:
            continue

        if verbose:
            logger.debug("Processing %s (%d rows)", pred_file.name, len(rows))

        resolved_circular = detect_circular_eval(rows) if circular_eval is None else circular_eval
        if circular_eval is None and resolved_circular:
            logger.info("[%s] Auto-detected circular evaluation layout", dataset_name)

        pipeline = ExtractionPipeline(
            model_id=model_id,
            dataset_name=dataset_name,
            use_embedding_fallback=use_embedding_fallback,
            verbose=verbose,
            relaxed_numeric=relaxed_numeric,
            circular_eval=resolved_circular,
        )
        report = pipeline.run(rows)
        reports.append(report)

    return reports


def evaluate_correct(
        candidate: Optional[str],
        ground_truth: str,
        schema: SchemaResult,
        row_index: int,
) -> Optional[bool]:
    if candidate is None:
        return None

    q_schema = schema.per_question.get(row_index, schema.global_schema)

    if q_schema == AnswerSchema.LONG_FORM:
        return None

    if q_schema == AnswerSchema.SINGLE_LETTER:
        return candidate.strip().upper() == ground_truth.strip().upper()

    if q_schema in (AnswerSchema.INTEGER, AnswerSchema.FLOAT):
        from extraction.normalizer import normalize_number
        cand_val = normalize_number(candidate)
        gt_val = normalize_number(ground_truth)
        if cand_val is None or gt_val is None:
            return normalize(candidate) == normalize(ground_truth)
        tol = schema.numeric_tolerance or 0.0
        if tol == 0.0:
            return cand_val == gt_val
        if gt_val == 0:
            return cand_val == 0
        return abs(cand_val - gt_val) / abs(gt_val) <= tol

    return normalize(candidate) == normalize(ground_truth)
