import re
from collections import Counter
from typing import List, Optional

from extraction.normalizer import tokenize
from extraction.types import AnswerSchema, QuirkProfile, SchemaResult

letter_re = re.compile(r"\b([A-E])\b")
number_re = re.compile(r"-?[\d,]*\.?\d+(?:[eE][+-]?\d+)?")


def infer_quirks(
        responses: List[str],
        model_id: str,
        dataset_name: str,
        schema: SchemaResult,
        max_ngram: int = 4,
        top_k: int = 20,
        ground_truths: Optional[List[str]] = None,
) -> QuirkProfile:
    all_ngrams: List[str] = []
    for i, response in enumerate(responses):
        gt = ground_truths[i] if ground_truths and i < len(ground_truths) else None
        candidates = find_candidates(response, schema, gt)
        for pos in candidates:
            ngrams = extract_preceding_ngrams(response, pos, max_ngram)
            all_ngrams.extend(ngrams)

    ngram_counts = Counter(all_ngrams)
    anchor_ngrams = [ngram for ngram, _ in ngram_counts.most_common(top_k) if ngram_counts[ngram] >= 2]

    return QuirkProfile(
        model_id=model_id,
        dataset_name=dataset_name,
        anchor_ngrams=anchor_ngrams,
    )


def find_candidates(response: str, schema: SchemaResult, ground_truth: Optional[str] = None) -> List[int]:
    positions: List[int] = []
    if schema.global_schema == AnswerSchema.SINGLE_LETTER:
        for m in letter_re.finditer(response):
            positions.append(m.start())
    elif schema.global_schema in (AnswerSchema.INTEGER, AnswerSchema.FLOAT):
        for m in number_re.finditer(response):
            positions.append(m.start())
    else:
        if ground_truth:
            pattern = re.compile(re.escape(ground_truth.strip()), re.IGNORECASE)
            for m in pattern.finditer(response):
                positions.append(m.start())
        if not positions:
            words = response.split()
            pos = 0
            for word in words:
                if len(word) > 2:
                    positions.append(pos)
                pos += len(word) + 1
    return positions


def extract_preceding_ngrams(response: str, char_pos: int, max_ngram: int) -> List[str]:
    preceding = response[:char_pos].strip()
    tokens = tokenize(preceding)
    ngrams: List[str] = []
    for n in range(1, max_ngram + 1):
        if len(tokens) >= n:
            ngram = " ".join(tokens[-n:]).lower()
            ngrams.append(ngram)
    return ngrams
