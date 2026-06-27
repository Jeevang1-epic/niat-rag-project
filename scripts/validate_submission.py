from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


STREAMLIT_PATTERN = re.compile(r"^https://.+\.streamlit\.app(/.*)?$", re.IGNORECASE)
LANGSMITH_PATTERN = re.compile(r"^https://smith\.langchain\.com/.+", re.IGNORECASE)
REQUIRED_FIELDS = ["question_id", "question_enc", "answer_enc", "streamlit_link", "langsmith_link"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate submission.csv shape and public links.")
    parser.add_argument("csv_path", nargs="?", default="outputs/submission.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise SystemExit(f"File not found: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    errors = []
    if len(rows) != 15:
        errors.append(f"Expected 15 rows, found {len(rows)}")

    if rows and list(rows[0].keys()) != REQUIRED_FIELDS:
        errors.append(f"Columns must be exactly: {', '.join(REQUIRED_FIELDS)}")

    expected_ids = [f"Q{i:02d}" for i in range(1, 16)]
    actual_ids = [row.get("question_id") for row in rows]
    if actual_ids != expected_ids:
        errors.append(f"question_id values must be Q01 through Q15 in order; got {actual_ids}")

    for row in rows:
        qid = row.get("question_id", "<missing>")
        if not row.get("question_enc", "").startswith("gAAAA"):
            errors.append(f"{qid}: question_enc does not look encrypted")
        if not row.get("answer_enc", "").startswith("gAAAA"):
            errors.append(f"{qid}: answer_enc does not look encrypted")
        streamlit_link = row.get("streamlit_link", "").strip()
        langsmith_link = row.get("langsmith_link", "").strip()
        if not STREAMLIT_PATTERN.match(streamlit_link):
            errors.append(f"{qid}: invalid Streamlit link")
        if not LANGSMITH_PATTERN.match(langsmith_link):
            errors.append(f"{qid}: invalid LangSmith link")
        if any(part in (streamlit_link + langsmith_link).lower() for part in ["your-app", "your-trace", "placeholder"]):
            errors.append(f"{qid}: link still looks like a placeholder")

    if errors:
        print("Submission validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print(f"Submission validation passed: {csv_path}")


if __name__ == "__main__":
    main()
