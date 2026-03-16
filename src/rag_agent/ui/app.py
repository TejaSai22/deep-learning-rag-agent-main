"""
app.py
======
Streamlit user interface for the Deep Learning RAG Interview Prep Agent.

Three-panel layout:
  - Left sidebar: Document ingestion and corpus browser
  - Centre: Document viewer
  - Right: Chat interface

API contract with the backend (agree this with Pipeline Engineer
before building anything):

  ingest(file_paths: list[Path]) -> IngestionResult
  list_documents() -> list[dict]
  get_document_chunks(source: str) -> list[DocumentChunk]
  chat(query: str, history: list[dict], filters: dict) -> AgentResponse

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage

from rag_agent.agent.graph import AgentGraphBuilder
from rag_agent.agent.state import AgentResponse
from rag_agent.config import get_settings
from rag_agent.corpus.chunker import DocumentChunker
from rag_agent.vectorstore.store import VectorStoreManager


# ---------------------------------------------------------------------------
# Cached Resources
# ---------------------------------------------------------------------------
# Use st.cache_resource for objects that should persist across reruns
# and be shared across all user sessions. This prevents re-initialising
# ChromaDB and reloading the embedding model on every button click.


@st.cache_resource
def get_vector_store() -> VectorStoreManager:
    """
    Return the singleton VectorStoreManager.

    Cached so ChromaDB connection is initialised once per application
    session, not on every Streamlit rerun.
    """
    return VectorStoreManager()


@st.cache_resource
def get_chunker() -> DocumentChunker:
    """Return the singleton DocumentChunker."""
    return DocumentChunker()


@st.cache_resource
def get_graph():
    """Return the compiled LangGraph agent."""
    builder = AgentGraphBuilder()
    return builder.build()


# ---------------------------------------------------------------------------
# Session State Initialisation
# ---------------------------------------------------------------------------


def initialise_session_state() -> None:
    """
    Initialise all st.session_state keys on first run.

    Must be called at the top of main() before any UI is rendered.
    Without this, state keys referenced in callbacks will raise KeyError.

    Interview talking point: Streamlit reruns the entire script on every
    user interaction. session_state is the mechanism for persisting data
    (chat history, ingestion results) across reruns.
    """
    defaults: dict[str, Any] = {
        "chat_history": [],
        "ingested_documents": [],
        "selected_document": None,
        "last_ingestion_result": None,
        "thread_id": "default-session",
        "topic_filter": None,
        "difficulty_filter": None,
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ---------------------------------------------------------------------------
# Ingestion Panel (Sidebar)
# ---------------------------------------------------------------------------


def render_ingestion_panel(
    store: VectorStoreManager,
    chunker: DocumentChunker,
) -> None:
    """
    Render the document ingestion panel in the sidebar.

    Allows multi-file upload of PDF and Markdown files. Displays
    ingestion results (chunks added, duplicates skipped, errors).
    Updates the ingested documents list after successful ingestion.

    Parameters
    ----------
    store : VectorStoreManager
    chunker : DocumentChunker
    """
    st.sidebar.header("📂 Corpus Ingestion")

    uploaded_files = st.sidebar.file_uploader(
        "Upload study materials",
        type=["pdf", "md"],
        accept_multiple_files=True,
    )

    ingest_clicked = st.sidebar.button(
        "Ingest Documents",
        disabled=not uploaded_files,
        type="primary",
    )

    if ingest_clicked and uploaded_files:
        with st.sidebar.status("Processing documents...", expanded=False):
            with tempfile.TemporaryDirectory() as temp_dir:
                file_paths: list[Path] = []
                for uploaded in uploaded_files:
                    temp_path = Path(temp_dir) / uploaded.name
                    temp_path.write_bytes(uploaded.getbuffer())
                    file_paths.append(temp_path)

                chunks = chunker.chunk_files(file_paths)
                result = store.ingest(chunks)
                st.session_state.last_ingestion_result = result

        st.session_state.ingested_documents = store.list_documents()

        if result.errors:
            st.sidebar.error(f"{len(result.errors)} chunks failed to ingest.")
            with st.sidebar.expander("Error Details"):
                for err in result.errors:
                    st.caption(err)
        elif result.ingested > 0:
            st.sidebar.success(
                f"{result.ingested} chunks added, {result.skipped} duplicates skipped"
            )
        else:
            st.sidebar.warning("No new chunks were ingested.")

    st.session_state.ingested_documents = store.list_documents()

    st.sidebar.markdown("### Ingested Documents")
    if not st.session_state.ingested_documents:
        st.sidebar.info("Upload .pdf or .md files to populate the corpus.")
        return

    for document in st.session_state.ingested_documents:
        col_text, col_delete = st.sidebar.columns([5, 1])
        with col_text:
            st.caption(
                f"{document['source']} · {document['topic']} · "
                f"{document['chunk_count']} chunks"
            )
        with col_delete:
            if st.button("🗑", key=f"delete-{document['source']}"):
                deleted = store.delete_document(document["source"])
                if deleted > 0:
                    st.sidebar.success(f"Removed {document['source']}")
                st.session_state.ingested_documents = store.list_documents()
                st.rerun()


def render_corpus_stats(store: VectorStoreManager) -> None:
    """
    Render a compact corpus health summary in the sidebar.

    Shows total chunks, topics covered, and whether bonus topics
    are present. Used during Hour 3 to demonstrate corpus completeness.

    Parameters
    ----------
    store : VectorStoreManager
    """
    stats = store.get_collection_stats()
    st.sidebar.markdown("### Corpus Health")
    st.sidebar.metric("Total Chunks", stats["total_chunks"])
    topics_text = ", ".join(stats["topics"]) if stats["topics"] else "None"
    st.sidebar.caption(f"Topics: {topics_text}")
    if stats["bonus_topics_present"]:
        st.sidebar.success("✅ Bonus topics present")
    else:
        st.sidebar.warning("⚠️ No bonus topics yet")


# ---------------------------------------------------------------------------
# Document Viewer Panel (Centre)
# ---------------------------------------------------------------------------


def render_document_viewer(store: VectorStoreManager) -> None:
    """
    Render the document viewer in the main centre column.

    Displays a selectable list of ingested documents. When a document
    is selected, renders its chunk content in a scrollable pane.

    Parameters
    ----------
    store : VectorStoreManager
    """
    st.subheader("📄 Document Viewer")

    documents = st.session_state.ingested_documents
    if not documents:
        st.info("Ingest documents using the sidebar to view content here.")
        return

    options = [document["source"] for document in documents]
    selected_source = st.selectbox(
        "Select document",
        options=options,
        index=(
            0
            if st.session_state.selected_document not in options
            else options.index(st.session_state.selected_document)
        ),
    )
    st.session_state.selected_document = selected_source

    chunks = store.get_document_chunks(selected_source)
    with st.container(height=600):
        for index, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**Chunk {index}** · `{chunk.metadata.topic}` | "
                f"`{chunk.metadata.difficulty}`"
            )
            st.info(chunk.chunk_text)
            st.divider()

    st.caption(f"Loaded {len(chunks)} chunks from {selected_source}")


# ---------------------------------------------------------------------------
# Chat Interface Panel (Right)
# ---------------------------------------------------------------------------


def render_chat_interface(graph: Any) -> None:
    """
    Render the chat interface in the right column.

    Supports multi-turn conversation with the LangGraph agent.
    Displays source citations with every response.
    Shows a clear "no relevant context" indicator when the
    hallucination guard fires.

    Parameters
    ----------
    graph : CompiledStateGraph
        The compiled LangGraph agent from get_compiled_graph().
    """
    st.subheader("💬 Interview Prep Chat")

    # Filters
    col_topic, col_diff = st.columns(2)
    with col_topic:
        topic_options = [
            "All",
            "ANN",
            "CNN",
            "RNN",
            "LSTM",
            "Seq2Seq",
            "Autoencoder",
            "GAN",
            "SOM",
            "BoltzmannMachine",
        ]
        selected_topic = st.selectbox("Topic", topic_options)
        st.session_state.topic_filter = (
            None if selected_topic == "All" else selected_topic
        )
    with col_diff:
        difficulty_options = ["All", "beginner", "intermediate", "advanced"]
        selected_difficulty = st.selectbox("Difficulty", difficulty_options)
        st.session_state.difficulty_filter = (
            None if selected_difficulty == "All" else selected_difficulty
        )

    # Chat history display
    chat_container = st.container(height=600)
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown(
                "<div style='text-align: center; color: gray; margin-top: 50%'>"
                "Select a topic and difficulty, then start chatting!"
                "</div>",
                unsafe_allow_html=True,
            )
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("📎 Sources"):
                        for source in message["sources"]:
                            st.caption(source)
                if message.get("no_context_found"):
                    st.warning("⚠️ No relevant content found in corpus.")

    query = st.chat_input("Ask about a deep learning topic...")
    if not query:
        return

    st.session_state.chat_history.append({"role": "user", "content": query})

    graph_input = {
        "messages": [HumanMessage(content=query)],
        "topic_filter": st.session_state.topic_filter,
        "difficulty_filter": st.session_state.difficulty_filter,
    }
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    try:
        result = graph.invoke(graph_input, config=config)
        response: AgentResponse = result["final_response"]
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": response.answer,
                "sources": response.sources,
                "no_context_found": response.no_context_found,
            }
        )
    except Exception as exc:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": f"Error while processing query: {exc}",
                "sources": [],
                "no_context_found": False,
            }
        )

    st.rerun()


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------


def main() -> None:
    """
    Application entry point.

    Sets page config, initialises session state, instantiates shared
    resources, and renders all UI panels.

    Run with: uv run streamlit run src/rag_agent/ui/app.py
    """
    settings = get_settings()

    st.set_page_config(
        page_title=settings.app_title,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title(f"🧠 {settings.app_title}")
    st.caption(
        "RAG-powered interview preparation — built with LangChain, LangGraph, and ChromaDB"
    )

    initialise_session_state()

    # Instantiate shared backend resources
    store = get_vector_store()
    chunker = get_chunker()
    graph = get_graph()

    # Sidebar
    render_ingestion_panel(store, chunker)
    render_corpus_stats(store)

    # Main content area — two columns
    viewer_col, chat_col = st.columns([1, 1], gap="large")

    with viewer_col:
        render_document_viewer(store)

    with chat_col:
        render_chat_interface(graph)


if __name__ == "__main__":
    main()
