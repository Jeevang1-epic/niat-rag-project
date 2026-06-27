# NIAT RAG Challenge - HR Help Desk

Streamlit RAG app and submission tooling for the NIAT Masterclass HR Help Desk challenge.

This repo intentionally does not commit the raw Kaggle PDFs or generated corpus payload. Build the corpus locally from the official dataset, then add the compressed corpus as a Streamlit secret.

## What Is Included

- `app.py` - Streamlit chatbot with source citations.
- `zyro_rag/rag_core.py` - retrieval, guardrails, grounded policy answers, and optional Groq fallback.
- `scripts/prepare_corpus.py` - converts the local PDF corpus into an ignored JSON file and Streamlit secret payload.
- `scripts/generate_submission.py` - generates the encrypted Kaggle `submission.csv` using real Streamlit and LangSmith links.
- `scripts/validate_submission.py` - validates the final CSV shape and links before upload.

## Local Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Prepare the policy corpus from your Kaggle dataset:

```powershell
python scripts\prepare_corpus.py --pdf-dir "C:\Users\Jeevan kumar\Desktop\kaggle-niat-rag-project\datasets\zyro-dynamics-hr-corpus"
```

Run the app locally:

```powershell
streamlit run app.py
```

## Streamlit Deployment

In Streamlit Community Cloud, add these secrets:

```toml
GROQ_API_KEY = "your-real-groq-key"
GROQ_MODEL = "llama-3.3-70b-versatile"
LANGCHAIN_API_KEY = "your-real-langsmith-key"
LANGCHAIN_TRACING_V2 = "true"
LANGCHAIN_PROJECT = "zyro-rag-challenge"
POLICY_CORPUS_JSON_B64 = "paste contents of data/policy_corpus.secret.txt"
```

After deployment, ask the bot at least one HR policy question. Open LangSmith, make the trace public, and copy that public trace URL.

## Generate Kaggle Submission

Use real hosted links only. Missing or fake links can invalidate the submission.

```powershell
python scripts\generate_submission.py `
  --dataset-dir "C:\Users\Jeevan kumar\Desktop\kaggle-niat-rag-project\datasets\zyro-dynamics-hr-corpus" `
  --streamlit-link "https://your-real-app.streamlit.app" `
  --langsmith-link "https://smith.langchain.com/public/your-real-trace/r"

python scripts\validate_submission.py outputs\submission.csv
```

Upload only `outputs/submission.csv` to Kaggle. Do not upload `outputs/submission_preview.csv`.

## Rule-Safe Notes

- Do not commit API keys, Streamlit secrets, raw PDFs, generated corpus files, or generated submissions.
- The app refuses out-of-scope questions instead of guessing.
- The submission generator requires real-looking Streamlit and LangSmith URLs and rejects obvious placeholders.
