from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zyro_rag.rag_core import RagEngine, documents_from_pdf_dir, load_corpus


STREAMLIT_PATTERN = re.compile(r"^https://.+\.streamlit\.app(/.*)?$", re.IGNORECASE)
LANGSMITH_PATTERN = re.compile(r"^https://smith\.langchain\.com/.+", re.IGNORECASE)

LOCAL_DATASET_CANDIDATES = [
    Path(os.getenv("ZYRO_DATASET_DIR", "")),
    Path("datasets") / "zyro-dynamics-hr-corpus",
    Path("..") / "datasets" / "zyro-dynamics-hr-corpus",
    Path(r"C:\Users\Jeevan kumar\Desktop\kaggle-niat-rag-project\datasets\zyro-dynamics-hr-corpus"),
]


def resolve_dataset_dir(value: str | None) -> Path:
    candidates = [Path(value)] if value else []
    candidates.extend(path for path in LOCAL_DATASET_CANDIDATES if str(path))
    for candidate in candidates:
        if (candidate / "Starter_Notebook.ipynb").exists() and any(candidate.glob("*.pdf")):
            return candidate
    searched = "\n".join(f"- {path}" for path in candidates)
    raise SystemExit(f"No complete competition dataset found. Checked:\n{searched}")


def load_eval_questions(starter_notebook: Path) -> tuple[Fernet, list[dict]]:
    notebook = json.loads(starter_notebook.read_text(encoding="utf-8"))
    notebook_text = "\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))

    secret_match = re.search(r'SUBMISSION_SECRET\s*=\s*b"([^"]+)"', notebook_text)
    if not secret_match:
        raise SystemExit("Could not find SUBMISSION_SECRET in Starter_Notebook.ipynb")

    encrypted_pairs = re.findall(r'\("(Q\d{2})",\s*"([^"]+)"\)', notebook_text)
    if len(encrypted_pairs) != 15:
        raise SystemExit(f"Expected 15 encrypted questions, found {len(encrypted_pairs)}.")

    fernet = Fernet(secret_match.group(1).encode("utf-8"))
    questions = [
        {"question_id": qid, "question": fernet.decrypt(enc.encode("utf-8")).decode("utf-8")}
        for qid, enc in encrypted_pairs
    ]
    return fernet, questions


def validate_links(streamlit_link: str, langsmith_link: str) -> None:
    errors = []
    if not STREAMLIT_PATTERN.match(streamlit_link):
        errors.append("Streamlit URL must look like https://your-app.streamlit.app")
    if not LANGSMITH_PATTERN.match(langsmith_link):
        errors.append("LangSmith trace URL must start with https://smith.langchain.com/")
    placeholders = ["your-app", "your-trace", "example", "placeholder"]
    if any(part in streamlit_link.lower() for part in placeholders):
        errors.append("Streamlit URL still looks like a placeholder.")
    if any(part in langsmith_link.lower() for part in placeholders):
        errors.append("LangSmith URL still looks like a placeholder.")
    if errors:
        raise SystemExit("\n".join(errors))


def build_engine(dataset_dir: Path, corpus_path: str | None) -> RagEngine:
    documents = load_corpus(corpus_path) if corpus_path else []
    if not documents:
        documents = documents_from_pdf_dir(dataset_dir)
    if not documents:
        raise SystemExit("No corpus documents loaded.")
    return RagEngine(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Kaggle submission.csv.")
    parser.add_argument("--dataset-dir", help="Competition dataset directory.")
    parser.add_argument("--corpus", help="Prepared corpus JSON path. Defaults to PDFs in dataset dir.")
    parser.add_argument("--streamlit-link", required=True, help="Deployed Streamlit app URL.")
    parser.add_argument("--langsmith-link", required=True, help="Public LangSmith trace URL.")
    parser.add_argument("--out", default="outputs/submission.csv", help="Encrypted submission CSV path.")
    parser.add_argument(
        "--preview-out",
        default="outputs/submission_preview.csv",
        help="Plaintext audit preview path. This is ignored by git and must not be uploaded.",
    )
    parser.add_argument("--sleep", type=float, default=0.25, help="Pause between questions.")
    parser.add_argument("--use-llm", action="store_true", help="Allow Groq fallback for non-template answers.")
    args = parser.parse_args()

    validate_links(args.streamlit_link.strip(), args.langsmith_link.strip())
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    fernet, questions = load_eval_questions(dataset_dir / "Starter_Notebook.ipynb")
    engine = build_engine(dataset_dir, args.corpus)

    out_path = Path(args.out)
    preview_path = Path(args.preview_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    preview_rows = []
    for index, item in enumerate(questions, 1):
        result = engine.answer(item["question"], use_llm=args.use_llm)
        answer = result["answer"]
        rows.append(
            {
                "question_id": item["question_id"],
                "question_enc": fernet.encrypt(item["question"].encode("utf-8")).decode("utf-8"),
                "answer_enc": fernet.encrypt(answer.encode("utf-8")).decode("utf-8"),
                "streamlit_link": args.streamlit_link.strip(),
                "langsmith_link": args.langsmith_link.strip(),
            }
        )
        preview_rows.append(
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "answer": answer,
                "refused": result["refused"],
            }
        )
        print(f"[{index:02d}/15] {item['question_id']} answered")
        if index < len(questions) and args.sleep:
            time.sleep(args.sleep)

    fieldnames = ["question_id", "question_enc", "answer_enc", "streamlit_link", "langsmith_link"]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with preview_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question", "answer", "refused"])
        writer.writeheader()
        writer.writerows(preview_rows)

    print(f"\nEncrypted submission written to: {out_path}")
    print(f"Plaintext audit preview written to: {preview_path}")
    print("Upload only the encrypted submission.csv to Kaggle.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
