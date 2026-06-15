from pathlib import Path

import streamlit as st

from src.config import get_settings
from src.ingest import ingest_directory
from src.logging_config import setup_logging
from src.query import ask_question, clear_query_cache
from src.chat_history import load_chat_history, save_chat_history, delete_chat_history

setup_logging()
settings = get_settings()

st.set_page_config(
    page_title="LlamaIndex + Qdrant RAG",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Production RAG: LlamaIndex + Qdrant")
st.caption("Answers only from uploaded documents.")

if "messages" not in st.session_state:
    st.session_state.messages = load_chat_history()


# ─────────────────────────────────────────────────────────────
# SIDEBAR: UPLOAD + INDEX
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, MD, CSV, HTML",
        type=["pdf", "docx", "txt", "md", "csv", "html", "htm"],
        accept_multiple_files=True,
    )

    reset_collection = st.checkbox(
        "Reset Qdrant collection before indexing",
        value=False,
    )

    if st.button("Save & Index Documents", type="primary"):
        data_dir = Path(settings.DATA_DIR)
        data_dir.mkdir(parents=True, exist_ok=True)

        if uploaded_files:
            for file in uploaded_files:
                file_path = data_dir / file.name
                file_path.write_bytes(file.getbuffer())

            st.success(f"Saved {len(uploaded_files)} file(s) to {data_dir}")

        with st.spinner("Indexing documents..."):
            result = ingest_directory(
                data_dir=str(data_dir),
                reset=reset_collection,
            )

        # Important: refresh cached index/retriever/synthesizer after ingestion
        clear_query_cache()

        st.success("Documents indexed successfully.")
        st.write(result)

    st.divider()

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        delete_chat_history()
        st.rerun()

    st.subheader("Current Settings")
    st.write(f"Top K: `{settings.SIMILARITY_TOP_K}`")
    st.write(f"Response mode: `{settings.RESPONSE_MODE}`")
    st.write(f"Chunk size: `{settings.CHUNK_SIZE}`")
    st.write(f"Chunk overlap: `{settings.CHUNK_OVERLAP}`")


# ─────────────────────────────────────────────────────────────
# DISPLAY CHAT HISTORY
# ─────────────────────────────────────────────────────────────

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# ─────────────────────────────────────────────────────────────
# CHAT INPUT
# ─────────────────────────────────────────────────────────────

question = st.chat_input("Ask a question from your documents...")

if question:
    # Keep old messages separately so current question is not duplicated in history
    previous_messages = st.session_state.messages.copy()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )
    save_chat_history(st.session_state.messages)

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = ask_question(
                question=question,
                chat_history=previous_messages,
                show_rewrite=False,
            )

        answer = result["answer"]

        st.write(answer)

        # Keep only timing display
        st.caption(
            f"Retrieval: {result['retrieval_time_seconds']} sec | "
            f"Total: {result['total_time_seconds']} sec"
        )

        # st.markdown("**Did this answer solve your question?**")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )
    save_chat_history(st.session_state.messages)