import re
from typing import List, Optional

import unicodedata

articles = frozenset({"a", "an", "the"})
punct_re = re.compile(r"[^\w\s]", re.UNICODE)
whirespace_re = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.lower()
    text = punct_re.sub(" ", text)
    tokens = whirespace_re.split(text.strip())
    tokens = [t for t in tokens if t and t not in articles]
    return " ".join(tokens)


def tokenize(text: str) -> List[str]:
    return whirespace_re.split(text.strip()) if text.strip() else []


def token_count(text: str) -> int:
    return len(tokenize(text))


def normalize_number(text: str) -> Optional[float]:
    cleaned = text.replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None
