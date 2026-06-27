from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zyro_rag.rag_core import (
    corpus_stats,
    corpus_to_json,
    documents_from_pdf_dir,
    encode_corpus_secret,
)


LOCAL_DATASET_CANDIDATES = [
    Path(os.getenv("ZYRO_DATASET_DIR", "")),
    Path("datasets") / "zyro-dynamics-hr-corpus",
    Path("..") / "datasets" / "zyro-dynamics-hr-corpus",
    Path(r"C:\Users\Jeevan kumar\Desktop\kaggle-niat-rag-project\datasets\zyro-dynamics-hr-corpus"),
]


def resolve_pdf_dir(value: str | None) -> Path:
    candidates = [Path(value)] if value else []
    candidates.extend(path for path in LOCAL_DATASET_CANDIDATES if str(path))
    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("*.pdf")):
            return candidate
    searched = "\n".join(f"- {path}" for path in candidates)
    raise SystemExit(f"No PDF corpus found. Checked:\n{searched}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the HR policy corpus for Streamlit.")
    parser.add_argument("--pdf-dir", help="Directory containing the 11 competition PDF files.")
    parser.add_argument("--out", default="data/policy_corpus.json", help="JSON corpus output path.")
    parser.add_argument(
        "--secret-out",
        default="data/policy_corpus.secret.txt",
        help="Ignored file containing POLICY_CORPUS_JSON_B64 for Streamlit secrets.",
    )
    parser.add_argument(
        "--print-secret",
        action="store_true",
        help="Print the base64-gzip corpus payload to stdout.",
    )
    args = parser.parse_args()

    pdf_dir = resolve_pdf_dir(args.pdf_dir)
    documents = documents_from_pdf_dir(pdf_dir)
    if len({doc.source for doc in documents}) < 11:
        raise SystemExit("Expected all 11 policy PDFs. Please check the dataset directory.")

    corpus = corpus_to_json(documents)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(corpus, ensure_ascii=True, indent=2), encoding="utf-8")

    secret = encode_corpus_secret(corpus)
    secret_path = Path(args.secret_out)
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    secret_path.write_text(secret + "\n", encoding="utf-8")

    stats = corpus_stats(documents)
    print(f"Corpus prepared from: {pdf_dir}")
    print(f"JSON written to: {out_path}")
    print(f"Streamlit secret payload written to: {secret_path}")
    print(f"Pages: {stats['documents']} | Chunks: {stats['chunks']} | Characters: {stats['characters']:,}")
    print("\nAdd this to Streamlit secrets:")
    print('POLICY_CORPUS_JSON_B64 = "<contents of data/policy_corpus.secret.txt>"')

    if args.print_secret:
        print("\nPOLICY_CORPUS_JSON_B64")
        print(secret)


if __name__ == "__main__":
    main()
