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

    # Filters have been cleanly relocated to the sidebar to maximize chat space!

    # Chat history display
    chat_container = st.container(height=600)
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown(
                """
                <div style='text-align: center; margin-top: 15vh;'>
                    <h2 style='color: #8b5cf6; margin-bottom: 0.5rem; font-weight: 700;'>Welcome to Neural Nexus</h2>
                    <p style='color: #94a3b8; font-size: 1.1rem;'>Your AI-powered Deep Learning prep assistant.</p>
                    <div style='margin-top: 2.5rem; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;'>
                        <span style='background: rgba(139, 92, 246, 0.1); border: 1px solid rgba(139, 92, 246, 0.3); padding: 10px 18px; border-radius: 20px; color: #c4b5fd; font-weight: 500;'>✨ Explain LSTMs</span>
                        <span style='background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); padding: 10px 18px; border-radius: 20px; color: #93c5fd; font-weight: 500;'>🚀 Test me on CNNs</span>
                        <span style='background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); padding: 10px 18px; border-radius: 20px; color: #6ee7b7; font-weight: 500;'>🧠 Backprop deep dive</span>
                    </div>
                </div>
                """,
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
        with st.chat_message("assistant"):
            # UX Stretch Goal: Simulate word-by-word streaming for the Demo
            def stream_text(text: str):
                import time
                for word in text.split(" "):
                    yield word + " "
                    time.sleep(0.03)

            result = graph.invoke(graph_input, config=config)
            response: AgentResponse = result["final_response"]

            # Stream the text onto the screen natively
            st.write_stream(stream_text(response.answer))
            
            if response.sources:
                with st.expander("📎 Sources"):
                    for source in response.sources:
                        st.caption(source)
                        
            if response.no_context_found:
                st.warning("⚠️ No relevant content found in corpus.")

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": response.answer,
                "sources": response.sources,
                "no_context_found": response.no_context_found,
            }
        )
    except Exception as exc:
        st.error(f"Error while processing query: {exc}")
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
    """
    settings = get_settings()

    st.set_page_config(
        page_title=settings.app_title,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    initialise_session_state()

    # Inject Custom Premium CSS 
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }
        
        /* Premium Vibrant Animated Mesh Background */
        .stApp {
            background-color: #0f172a !important;
            background-image: 
                radial-gradient(at 0% 0%, hsla(253,16%,7%,1) 0, transparent 50%), 
                radial-gradient(at 50% 0%, hsla(225,39%,30%,1) 0, transparent 50%), 
                radial-gradient(at 100% 0%, hsla(339,49%,30%,1) 0, transparent 50%) !important;
            background-size: cover !important;
        }

        /* Elevating the Columns into Floating Glass Cards */
        [data-testid="column"] {
            background: rgba(15, 23, 42, 0.4) !important;
            backdrop-filter: blur(24px) !important;
            -webkit-backdrop-filter: blur(24px) !important;
            border-radius: 24px !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            padding: 2rem !important;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5) !important;
            transition: transform 0.4s ease, box-shadow 0.4s ease !important;
            margin-bottom: 2rem !important;
        }
        
        [data-testid="column"]:hover {
            transform: translateY(-5px) !important;
            box-shadow: 0 30px 60px -15px rgba(0, 0, 0, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
        }

        /* Sidebar Glassmorphism */
        [data-testid="stSidebar"] {
            background-color: rgba(15, 23, 42, 0.4) !important;
            backdrop-filter: blur(24px) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
        }

        /* Button hover & active states */
        .stButton > button {
            background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2) !important;
        }

        .stButton > button:hover {
            transform: translateY(-3px) scale(1.02) !important;
            box-shadow: 0 10px 15px -3px rgba(139, 92, 246, 0.4) !important;
            background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%) !important;
        }
        
        .stButton > button:active {
            transform: translateY(1px) scale(0.98) !important;
            box-shadow: 0 2px 4px -1px rgba(139, 92, 246, 0.3) !important;
        }
        
        /* Glassmorphism for expanders and chat bubbles */
        div[data-testid="stExpander"], [data-testid="stChatMessage"] {
            background-color: rgba(255, 255, 255, 0.03) !important;
            backdrop-filter: blur(10px) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
            word-wrap: break-word !important;
            overflow-wrap: break-word !important;
            overflow-x: hidden !important;
            max-width: 100% !important;
        }
        
        /* Selectbox inputs */
        div[data-baseweb="select"] > div, .stTextInput > div > div > input {
            transition: all 0.3s ease !important;
            border-radius: 12px !important;
            background-color: rgba(0, 0, 0, 0.2) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
        }
        div[data-baseweb="select"] > div:hover, .stTextInput > div > div > input:focus {
            border-color: #8b5cf6 !important;
            box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.2) !important;
        }

        /* Titles with gradient */
        h1, h2, h3 {
            background: -webkit-linear-gradient(45deg, #60a5fa, #c084fc);
            -webkit-background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
            font-weight: 700 !important;
            letter-spacing: -0.025em;
        }

        /* Custom Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.2);
            border-radius: 10px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.3);
        }
        </style>
    """, unsafe_allow_html=True)

    # Instantiate shared backend resources
    store = get_vector_store()
    chunker = get_chunker()
    graph = get_graph()

    st.title(f"🧠 {settings.app_title}")
    st.caption("RAG-powered interview preparation — built with LangChain, LangGraph, and ChromaDB")

    # Sidebar
    render_ingestion_panel(store, chunker)
    render_corpus_stats(store)
    
    st.sidebar.divider()
    st.sidebar.subheader("🎯 Chat Filters")
    topic_options = ["All", "ANN", "CNN", "RNN", "LSTM", "Seq2Seq", "Autoencoder", "GAN", "SOM", "BoltzmannMachine"]
    selected_topic = st.sidebar.selectbox("Topic", topic_options)
    st.session_state.topic_filter = None if selected_topic == "All" else selected_topic
    
    difficulty_options = ["All", "beginner", "intermediate", "advanced"]
    selected_difficulty = st.sidebar.selectbox("Difficulty", difficulty_options)
    st.session_state.difficulty_filter = None if selected_difficulty == "All" else selected_difficulty

    # Main content area — unequal columns for new perspective
    viewer_col, chat_col = st.columns([1, 2], gap="large")

    with viewer_col:
        render_document_viewer(store)

    with chat_col:
        render_chat_interface(graph)


if __name__ == "__main__":
    main()
