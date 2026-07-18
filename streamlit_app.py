from __future__ import annotations

import os
import time

import httpx
import streamlit as st

API = os.getenv("PAPER_LIGHTRAG_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="PaperLightRAG", page_icon="📚", layout="wide")
st.title("PaperLightRAG")
st.caption("Abstract/Introduction text RAG with Neo4j and Qdrant")


def api(method: str, path: str, **kwargs):
    response = httpx.request(method, f"{API}{path}", timeout=180, **kwargs)
    response.raise_for_status()
    return response.json() if response.content else None


with st.sidebar:
    st.header("Knowledge base")
    uploaded = st.file_uploader(
        "Upload an English paper (only Abstract and Introduction are indexed)", type=["pdf"]
    )
    if uploaded and st.button("Index paper", type="primary"):
        result = api(
            "POST",
            "/api/documents",
            files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
        )
        st.session_state["job_id"] = result.get("job_id")
        st.success("Document accepted" if not result["duplicate"] else "Document already exists")
    job_id = st.session_state.get("job_id")
    if job_id:
        job = api("GET", f"/api/jobs/{job_id}")
        st.progress(float(job["progress"]), text=job["status"])
        if job["status"] not in {"ready", "failed"}:
            time.sleep(1)
            st.rerun()
        if job["error"]:
            st.error(job["error"])
    documents = api("GET", "/api/documents")
    ready = [item for item in documents if item["status"] == "ready"]
    selected = st.multiselect(
        "Papers",
        options=[item["id"] for item in ready],
        format_func=lambda value: next(item["title"] for item in ready if item["id"] == value),
    )
    mode = st.selectbox("Retrieval mode", ["mix", "hybrid", "local", "global", "naive"])
    with st.expander("Service health"):
        if st.button("Refresh health"):
            st.json(api("GET", "/health"))

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the indexed papers")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    payload = {
        "question": question,
        "document_ids": selected,
        "mode": mode,
        "history": st.session_state.messages[-10:],
    }
    with st.chat_message("assistant"):
        with st.spinner("Retrieving graph and paper evidence..."):
            result = api("POST", "/api/query", json=payload)
        st.markdown(result["answer"])
        for citation in result["citations"]:
            with st.expander(
                f"{citation['title']} — p.{citation['page']} — {citation['modality']}"
            ):
                st.write(citation["quote"])
                if citation["asset_url"]:
                    st.image(f"{API}{citation['asset_url']}")
        with st.expander("Retrieval debug"):
            st.json(
                {
                    "entities": result["entities"],
                    "relations": result["relations"],
                    "chunks": result["retrieved_chunks"],
                }
            )
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
