from __future__ import annotations

import os

import streamlit as st

from zyro_rag import RagEngine, load_corpus
from zyro_rag.rag_core import corpus_stats


def sync_streamlit_secrets() -> None:
    for key in [
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_TRACING",
        "POLICY_CORPUS_JSON_B64",
    ]:
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value and not os.getenv(key):
            os.environ[key] = str(value)

    if os.getenv("LANGCHAIN_API_KEY") and not os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_API_KEY"] = os.environ["LANGCHAIN_API_KEY"]
    if os.getenv("LANGCHAIN_PROJECT") and not os.getenv("LANGSMITH_PROJECT"):
        os.environ["LANGSMITH_PROJECT"] = os.environ["LANGCHAIN_PROJECT"]
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGSMITH_TRACING", "true")


@st.cache_resource(show_spinner=False)
def get_engine() -> RagEngine | None:
    documents = load_corpus()
    if not documents:
        return None
    return RagEngine(documents)


def render_source(source: dict) -> None:
    with st.expander(source["title"]):
        st.caption(f"{source['source']} | retrieval score {source['score']}")
        st.write(source["snippet"])


def main() -> None:
    st.set_page_config(page_title="Acrux/Zyro HR Help Desk", page_icon="HR", layout="wide")
    sync_streamlit_secrets()

    st.title("Acrux/Zyro Dynamics HR Help Desk")
    st.caption("Grounded answers from the official HR policy corpus with LangSmith tracing enabled.")

    engine = get_engine()
    if engine is None:
        st.error("Policy corpus not found.")
        st.write(
            "Deploy with `POLICY_CORPUS_JSON_B64` in Streamlit secrets, or run "
            "`python scripts/prepare_corpus.py --pdf-dir <dataset folder>` locally "
            "to create `data/policy_corpus.json`."
        )
        return

    stats = corpus_stats(engine.documents)
    with st.sidebar:
        st.header("Corpus")
        st.metric("Pages loaded", stats["documents"])
        st.metric("Retrieval chunks", stats["chunks"])
        st.metric("Characters", f"{stats['characters']:,}")
        st.header("Runtime")
        st.write("LLM:", "Groq enabled" if os.getenv("GROQ_API_KEY") else "Extractive fallback")
        st.write("Tracing:", "enabled" if os.getenv("LANGSMITH_API_KEY") else "missing API key")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Ask me about leave, payroll, WFH, performance reviews, benefits, conduct, IT security, travel, onboarding, or separation policies.",
                "sources": [],
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            for source in message.get("sources", []):
                render_source(source)

    prompt = st.chat_input("Ask an HR policy question")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching policies..."):
            result = engine.answer(prompt)
        st.write(result["answer"])
        for source in result.get("sources", []):
            render_source(source)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
        }
    )


if __name__ == "__main__":
    main()
