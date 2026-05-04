import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

mcq_option_columns = ["A", "B", "C", "D", "E"]

vlmeval_temp_dir_re = re.compile(r'^T\d{8}_')

@dataclass
class PredictionRow:
    index: int
    question: str
    ground_truth: str
    prediction: str
    options: Optional[List[str]] = None


def find_prediction_files(work_dir: Union[str, Path]) -> List[Path]:
    work_dir = Path(work_dir)
    files = list(work_dir.glob("**/*.xlsx")) + list(work_dir.glob("**/*.tsv"))

    result = []
    for f in files:
        if any(vlmeval_temp_dir_re.match(part) for part in f.parts):
            continue
        if f.suffix == ".xlsx" and (f.stem.endswith("_results") or f.stem.endswith("_result")):
            continue
        result.append(f)

    return sorted(result)


def read_prediction_file(path: Path) -> List[PredictionRow]:
    import pandas as pd

    if path.suffix == ".xlsx":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep="\t")

    df.columns = [str(c).strip() for c in df.columns]

    answer_col = find_col(df.columns, ["answer", "gt", "ground_truth", "label"])
    prediction_col = find_col(df.columns, ["prediction", "pred", "output", "response"])
    question_col = find_col(df.columns, ["question", "query", "prompt"])
    index_col = find_col(df.columns, ["index", "id", "idx"])

    if answer_col is None or prediction_col is None:
        raise ValueError(
            f"Cannot find required columns in {path}. "
            f"Columns found: {list(df.columns)}"
        )

    option_cols = [c for c in mcq_option_columns if c in df.columns]

    rows: List[PredictionRow] = []
    for i, row in df.iterrows():
        gt = str(row[answer_col])
        pred = str(row[prediction_col])
        question = str(row[question_col]) if question_col else ""
        idx = int(row[index_col]) if index_col and not pd.isna(row[index_col]) else i

        if gt in ("nan", "None") or pred in ("nan", "None"):
            continue

        options: Optional[List[str]] = None
        if option_cols:
            opts = [str(row[c]) for c in option_cols if c in row and str(row[c]) not in ("nan", "None", "")]
            if opts:
                options = opts

        rows.append(PredictionRow(
            index=idx,
            question=question,
            ground_truth=gt,
            prediction=pred,
            options=options,
        ))

    return rows


def find_col(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_cols = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_cols:
            return lower_cols[candidate.lower()]
    return None
