import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st
from dotenv import load_dotenv

from src.rag.index import Retriever
from src.rag.llm import LLM
from src.rag.pipeline import answer
from src.rag.rerank import Reranker

load_dotenv()


@st.cache_resource
def load_components():
    """Load the models once, not on every click."""
    model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    retriever = Retriever(
        "data/processed/chunks_800_100.jsonl",
        f"data/processed/index_chunks_800_100_{model.split('/')[-1]}.faiss",
        model,
    )
    return retriever, Reranker(), LLM()


st.set_page_config(page_title="RAG Document Q&A", page_icon="📄")
st.title("📄 RAG Document Q&A")
st.caption("Ask questions about 10 research papers on retrieval and RAG. Every answer cites its sources.")

retriever, reranker, llm = load_components()

with st.sidebar:
    st.header("Settings")
    candidates = st.slider("Chunks retrieved", 5, 50, 20)
    top_n = st.slider("Chunks given to the LLM", 1, 10, 5)
    st.caption(f"LLM: {llm.model}")
    st.caption("Embeddings: all-MiniLM-L6-v2")
    st.caption("Reranker: ms-marco-MiniLM-L-6-v2")
    st.markdown("**Try:**")
    st.markdown("- How does ColBERT late interaction work?\n- What is the Lost in the Middle problem?\n- Who won the 2022 World Cup? *(not in the documents)*")

with st.form("ask_form"):
    question = st.text_input("Your question")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    top_n = min(top_n, candidates)
    try:
        with st.spinner("Searching, reranking, and generating..."):
            result = answer(question.strip(), retriever, reranker, llm, candidates=candidates, top_n=top_n)
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    if not result["cited"]:
        st.info("No passages were cited.")
    for n in result["cited"]:
        p = result["passages"][n - 1]
        with st.expander(f"[{n}] {p['source']}, page {p['page']}", expanded=True):
            st.write(p["text"])
            st.caption(f"rerank score: {p['rerank_score']:.2f}")

    with st.expander("All retrieved passages (including ones not cited)"):
        for n, p in enumerate(result["passages"], start=1):
            st.markdown(f"**[{n}] {p['source']}, page {p['page']}** (rerank {p['rerank_score']:.2f})")
            st.write(p["text"])