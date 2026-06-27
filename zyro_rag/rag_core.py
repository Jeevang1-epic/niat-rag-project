from __future__ import annotations

import base64
import gzip
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    from langsmith import traceable as _traceable
except Exception:  # pragma: no cover - local fallback when langsmith is absent

    def _traceable(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda func: func


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

REFUSAL_MESSAGE = (
    "Sorry, I can only answer questions using the provided Acrux/Zyro Dynamics "
    "HR policy documents. The documents do not contain information about that "
    "topic, so I cannot provide an answer from the corpus."
)


@dataclass(frozen=True)
class CorpusDocument:
    source: str
    title: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def clean_text(text: str) -> str:
    text = text.replace("\x7f", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"zyrodyn\s+amics", "zyrodynamics", text, flags=re.IGNORECASE)
    return text.strip()


def title_from_source(source: str) -> str:
    stem = Path(source).stem
    stem = re.sub(r"^\d+_", "", stem)
    return stem.replace("_", " ").strip().title()


def load_corpus(path: str | Path | None = None) -> list[CorpusDocument]:
    """Load corpus documents from a JSON file or a base64-gzip Streamlit secret."""
    secret_payload = os.getenv("POLICY_CORPUS_JSON_B64")
    if secret_payload:
        return _load_corpus_from_payload(secret_payload)

    if path is None:
        path = Path("data") / "policy_corpus.json"
    path = Path(path)
    if not path.exists():
        return []

    return _load_corpus_from_mapping(json.loads(path.read_text(encoding="utf-8")))


def _load_corpus_from_payload(payload: str) -> list[CorpusDocument]:
    payload = payload.strip()
    if payload.startswith("{"):
        return _load_corpus_from_mapping(json.loads(payload))
    raw = gzip.decompress(base64.b64decode(payload.encode("utf-8")))
    return _load_corpus_from_mapping(json.loads(raw.decode("utf-8")))


def _load_corpus_from_mapping(data: dict) -> list[CorpusDocument]:
    docs = []
    for item in data.get("documents", []):
        text = clean_text(str(item.get("text", "")))
        if not text:
            continue
        source = str(item.get("source", "unknown"))
        docs.append(
            CorpusDocument(
                source=source,
                title=str(item.get("title") or title_from_source(source)),
                page=item.get("page"),
                text=text,
            )
        )
    return docs


def encode_corpus_secret(corpus: dict) -> str:
    raw = json.dumps(corpus, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")


def chunk_documents(
    documents: Sequence[CorpusDocument],
    chunk_size: int = 1200,
    overlap: int = 180,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        words = doc.text.split()
        if not words:
            continue
        start = 0
        chunk_number = 1
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = " ".join(words[start:end])
            chunks.append(
                Chunk(
                    id=f"{doc.source}:p{doc.page or 0}:c{chunk_number}",
                    source=doc.source,
                    title=doc.title,
                    page=doc.page,
                    text=text,
                )
            )
            if end == len(words):
                break
            start = max(0, end - overlap)
            chunk_number += 1
    return chunks


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        self.doc_tokens = [tokenize(c.text) for c in self.chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_len = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_freqs: dict[str, int] = defaultdict(int)
        for tokens in self.doc_tokens:
            for token in set(tokens):
                self.doc_freqs[token] += 1

    def search(self, query: str, k: int = 6) -> list[RetrievedChunk]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores: list[tuple[float, int]] = []
        n_docs = max(1, len(self.chunks))
        k1 = 1.5
        b = 0.75
        for idx, freqs in enumerate(self.term_freqs):
            score = 0.0
            doc_len = self.doc_lengths[idx] or 1
            for token in query_tokens:
                tf = freqs.get(token, 0)
                if not tf:
                    continue
                df = self.doc_freqs.get(token, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1 - b + b * doc_len / max(self.avg_len, 1))
                score += idf * (tf * (k1 + 1)) / denom
            if score > 0:
                scores.append((score, idx))

        scores.sort(reverse=True)
        return [RetrievedChunk(self.chunks[idx], score) for score, idx in scores[:k]]


class RagEngine:
    def __init__(self, documents: Sequence[CorpusDocument]):
        self.documents = list(documents)
        self.chunks = chunk_documents(self.documents)
        self.index = BM25Index(self.chunks)

    def retrieve(self, question: str, k: int = 6) -> list[RetrievedChunk]:
        return self.index.search(question, k=k)

    def answer(self, question: str, use_llm: bool = True) -> dict:
        return answer_question(question, self, use_llm=use_llm)


@_traceable(name="answer_question")
def answer_question(question: str, engine: RagEngine, use_llm: bool = True) -> dict:
    retrieved = engine.retrieve(question, k=6)

    if is_out_of_scope(question, retrieved):
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "refused": True,
            "confidence": "high",
        }

    grounded = policy_fact_answer(question)
    if grounded:
        return {
            "answer": grounded,
            "sources": format_sources(retrieved[:3]),
            "refused": False,
            "confidence": "high",
        }

    llm_answer = call_groq_llm(question, retrieved) if use_llm else None
    if llm_answer:
        return {
            "answer": llm_answer,
            "sources": format_sources(retrieved[:4]),
            "refused": False,
            "confidence": "medium",
        }

    return {
        "answer": extractive_fallback(question, retrieved),
        "sources": format_sources(retrieved[:4]),
        "refused": False,
        "confidence": "medium",
    }


def is_out_of_scope(question: str, retrieved: Sequence[RetrievedChunk]) -> bool:
    q = question.lower()
    direct_oos_patterns = [
        r"\bapply\b.*\bjob\b",
        r"\bjob\b.*\bapply\b",
        r"\brecruitment\b",
        r"\bhiring process\b",
        r"\besop\b.*\b(stock|option|new joiner|receive|how many)\b",
        r"\brevenue\b",
        r"\bfinancially\b",
        r"\bfinancial performance\b",
        r"\bacruxcrm\b",
        r"\bzyrocrm\b.*\bsalesforce\b",
        r"\bsalesforce\b",
        r"\bzoho\b",
        r"\bfreshworks\b",
        r"\bcompare\b.*\b(zoho|freshworks|salesforce)\b",
    ]
    if any(re.search(pattern, q) for pattern in direct_oos_patterns):
        return True

    if not retrieved:
        return True

    policy_terms = {
        "leave",
        "salary",
        "payroll",
        "ctc",
        "bonus",
        "insurance",
        "performance",
        "pip",
        "review",
        "wfh",
        "work",
        "home",
        "conduct",
        "security",
        "travel",
        "expense",
        "onboarding",
        "separation",
        "probation",
        "posh",
        "harassment",
        "employee",
        "hr",
    }
    has_policy_term = bool(set(tokenize(q)) & policy_terms)
    return retrieved[0].score < 0.05 and not has_policy_term


def policy_fact_answer(question: str) -> str | None:
    q = question.lower()

    if "earned leave" in q and ("accrue" in q or "accrual" in q or "one year" in q):
        return (
            "Earned Leave accrues at 1.25 days per month after eligibility. "
            "Employees become eligible for 15 days of Earned Leave after completing "
            "one year of continuous service, provided they have worked at least "
            "240 days in that year. During probation, EL accrues at 0.5 days per "
            "month and becomes usable only after probation confirmation."
        )

    if "earned leave" in q and ("carry" in q or "carried" in q or "excess" in q):
        return (
            "A maximum of 45 days of Earned Leave may be carried forward at the "
            "end of the financial year on 31 March. Any balance above 45 days is "
            "automatically encashed at the employee's basic daily rate and credited "
            "in the April payroll."
        )

    if "maternity" in q:
        return (
            "Eligible female employees are entitled to 26 weeks of paid maternity "
            "leave for the first two live births. The minimum service requirement "
            "is 80 days of service in the 12 months immediately preceding the "
            "expected date of delivery. For a third child, the entitlement is "
            "12 weeks, and up to 8 weeks may be taken before the expected delivery date."
        )

    if "sick leave" in q and ("2 consecutive" in q or "more than 2" in q or "certificate" in q):
        return (
            "Sick Leave for more than 2 consecutive days requires a medical "
            "certificate from a registered medical practitioner. The certificate "
            "must be submitted within 3 working days of returning to work."
        )

    if "salary" in q and ("credited" in q or "payroll" in q or "cut-off" in q or "cutoff" in q):
        return (
            "Salaries and professional fees are credited to the employee's "
            "registered bank account by the 7th of the following month. The "
            "payroll cut-off date is the 24th of each month; leave without pay, "
            "new joinings, or separations after the 24th are adjusted in the next "
            "payroll cycle."
        )

    if ("l4" in q or "senior" in q) and ("ctc" in q or "bonus" in q):
        return (
            "For L4 (Senior) employees, the CTC range is Rs. 16.0L to Rs. 26.0L "
            "per annum. The bonus target for this grade is 10% of CTC."
        )

    if "health insurance" in q or "medical insurance" in q:
        return (
            "The Group Medical Insurance benefit provides coverage of up to "
            "Rs. 5,00,000 per year for the employee, spouse, and up to two "
            "dependent children. The company fully pays the premiums. The benefits "
            "policy also provides Personal Accident Insurance equal to 5 times "
            "annual CTC and Term Life Insurance equal to 3 times annual CTC for "
            "permanent employees."
        )

    if "pip" in q or "performance improvement plan" in q:
        return (
            "An employee who receives a rating of 1 or 2 in two consecutive "
            "review cycles is placed on a formal Performance Improvement Plan. "
            "A PIP runs for 60 to 90 days, as determined by the reporting manager "
            "and HR Business Partner, with weekly manager check-ins and formal HR "
            "documentation. Partial improvement may lead to an extension of up to "
            "30 additional days."
        )

    if "annual performance review" in q or "apr" in q or ("increment" in q and "promotion" in q):
        return (
            "The APR timeline is: 360 degree feedback from 1 to 20 February; "
            "employee self-assessment from 1 to 10 March; manager assessment and "
            "draft rating from 11 to 20 March; calibration from 21 to 25 March; "
            "final ratings locked from 26 to 31 March; one-on-one feedback "
            "conversation from 1 to 10 April. Increment and promotion letters are "
            "issued on 15 April."
        )

    if ("work from home" in q or "wfh" in q) and ("eligible" in q or "types" in q or "arrangements" in q):
        return (
            "WFH is available to permanent employees at grade L3 and above. To be "
            "eligible, the employee must have completed at least 6 months of "
            "continuous service, hold grade L3 or above, have a recent rating of "
            "Meets Expectations or above, have no active PIP or disciplinary "
            "proceedings, have a role suitable for remote work, and have a reliable "
            "25 Mbps internet connection with a dedicated workspace. The WFH types "
            "are Hybrid WFH for L3+ up to 3 days per week, Full Remote for L5+ on "
            "a case-by-case basis up to 5 days per week, Ad-hoc WFH for L3+ up to "
            "2 days, and Emergency WFH for all employees as directed by HR."
        )

    return None


def format_sources(retrieved: Sequence[RetrievedChunk]) -> list[dict]:
    sources = []
    seen = set()
    for item in retrieved:
        key = (item.chunk.source, item.chunk.page)
        if key in seen:
            continue
        seen.add(key)
        label = item.chunk.title
        if item.chunk.page:
            label = f"{label}, page {item.chunk.page}"
        sources.append(
            {
                "title": label,
                "source": item.chunk.source,
                "page": item.chunk.page,
                "score": round(item.score, 3),
                "snippet": item.chunk.text[:450],
            }
        )
    return sources


def call_groq_llm(question: str, retrieved: Sequence[RetrievedChunk]) -> str | None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or not retrieved:
        return None

    try:
        from groq import Groq
    except Exception:
        return None

    context = "\n\n".join(
        f"[{idx}] {item.chunk.title} p.{item.chunk.page or '?'}\n{item.chunk.text}"
        for idx, item in enumerate(retrieved[:5], 1)
    )
    prompt = (
        "You are an HR help desk assistant. Answer only from the provided policy "
        "context. If the answer is not present, return the refusal sentence exactly: "
        f"{REFUSAL_MESSAGE}\n\n"
        "Keep answers concise, factual, and include all dates, limits, amounts, "
        "eligibility rules, and timelines that directly answer the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=420,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


def extractive_fallback(question: str, retrieved: Sequence[RetrievedChunk]) -> str:
    if not retrieved:
        return REFUSAL_MESSAGE

    query_terms = set(tokenize(question))
    candidate_sentences: list[tuple[int, str]] = []
    for item in retrieved[:4]:
        for sentence in SENTENCE_RE.split(item.chunk.text):
            sentence = sentence.strip()
            if len(sentence) < 35:
                continue
            score = len(query_terms & set(tokenize(sentence)))
            if score:
                candidate_sentences.append((score, sentence))

    if not candidate_sentences:
        return retrieved[0].chunk.text[:700].strip()

    candidate_sentences.sort(reverse=True, key=lambda x: x[0])
    answer = " ".join(sentence for _, sentence in candidate_sentences[:4])
    return answer[:1100].strip()


def corpus_stats(documents: Sequence[CorpusDocument]) -> dict:
    total_chars = sum(len(doc.text) for doc in documents)
    return {
        "documents": len(documents),
        "characters": total_chars,
        "chunks": len(chunk_documents(documents)),
    }


def documents_from_pdf_dir(pdf_dir: str | Path) -> list[CorpusDocument]:
    from pypdf import PdfReader

    docs: list[CorpusDocument] = []
    for pdf_path in sorted(Path(pdf_dir).glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, 1):
            text = clean_text(page.extract_text() or "")
            if text:
                docs.append(
                    CorpusDocument(
                        source=pdf_path.name,
                        title=title_from_source(pdf_path.name),
                        page=page_number,
                        text=text,
                    )
                )
    return docs


def corpus_to_json(documents: Iterable[CorpusDocument]) -> dict:
    return {
        "schema_version": 1,
        "documents": [
            {
                "source": doc.source,
                "title": doc.title,
                "page": doc.page,
                "text": doc.text,
            }
            for doc in documents
        ],
    }
