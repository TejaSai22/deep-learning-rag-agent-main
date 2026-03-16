"""
nodes.py
========
LangGraph node functions for the RAG interview preparation agent.

Each function in this module is a node in the agent state graph.
Nodes receive the current AgentState, perform their operation,
and return a dict of state fields to update.

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)

from rag_agent.agent.prompts import (
    QUERY_REWRITE_PROMPT,
    SYSTEM_PROMPT,
)
from rag_agent.agent.state import AgentResponse, AgentState
from rag_agent.config import LLMFactory, get_settings
from rag_agent.vectorstore.store import VectorStoreManager


# ---------------------------------------------------------------------------
# Node: Query Rewriter
# ---------------------------------------------------------------------------


def query_rewrite_node(state: AgentState) -> dict[str, Any]:
    """
    Rewrite the user's query to maximise retrieval effectiveness.

    Natural language questions are often poorly suited for vector
    similarity search. This node rephrases the query into a form
    that produces better embedding matches against the corpus.

    Example
    -------
    Input:  "I'm confused about how LSTMs remember things long-term"
    Output: "LSTM long-term memory cell state forget gate mechanism"

    Interview talking point: query rewriting is a production RAG pattern
    that significantly improves retrieval recall. It acknowledges that
    users do not phrase queries the way documents are written.

    Parameters
    ----------
    state : AgentState
        Current graph state. Reads: messages (for context).

    Returns
    -------
    dict
        Updates: original_query, rewritten_query.
    """
    original_query = ""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            original_query = str(message.content).strip()
            break

    if not original_query:
        return {"original_query": "", "rewritten_query": ""}

    settings = get_settings()
    llm = LLMFactory(settings).create()

    try:
        rewrite_prompt = QUERY_REWRITE_PROMPT.format(original_query=original_query)
        rewritten = llm.invoke([HumanMessage(content=rewrite_prompt)])
        rewritten_query = str(rewritten.content).strip()
        return {
            "original_query": original_query,
            "rewritten_query": rewritten_query or original_query,
        }
    except Exception:
        return {
            "original_query": original_query,
            "rewritten_query": original_query,
        }


# ---------------------------------------------------------------------------
# Node: Retriever
# ---------------------------------------------------------------------------


def retrieval_node(state: AgentState) -> dict[str, Any]:
    """
    Retrieve relevant chunks from ChromaDB based on the rewritten query.

    Sets the no_context_found flag if no chunks meet the similarity
    threshold. This flag is checked by generation_node to trigger
    the hallucination guard.

    Interview talking point: separating retrieval into its own node
    makes it independently testable and replaceable — you could swap
    ChromaDB for Pinecone or Weaviate by changing only this node.

    Parameters
    ----------
    state : AgentState
        Current graph state.
        Reads: rewritten_query, topic_filter, difficulty_filter.

    Returns
    -------
    dict
        Updates: retrieved_chunks, no_context_found.
    """
    manager = VectorStoreManager()
    query_text = state.get("rewritten_query") or state.get("original_query", "")
    chunks = manager.query(
        query_text=query_text,
        topic_filter=state.get("topic_filter"),
        difficulty_filter=state.get("difficulty_filter"),
    )

    if not chunks:
        return {"retrieved_chunks": [], "no_context_found": True}

    return {"retrieved_chunks": chunks, "no_context_found": False}


# ---------------------------------------------------------------------------
# Node: Generator
# ---------------------------------------------------------------------------


def generation_node(state: AgentState) -> dict[str, Any]:
    """
    Generate the final response using retrieved chunks as context.

    Implements the hallucination guard: if no_context_found is True,
    returns a clear "no relevant context" message rather than allowing
    the LLM to answer from parametric memory.

    Implements token-aware conversation memory trimming: when the
    message history approaches max_context_tokens, the oldest
    non-system messages are removed.

    Interview talking point: the hallucination guard is the most
    commonly asked about production RAG pattern. Interviewers want
    to know how you prevent the model from confidently making up
    information when the retrieval step finds nothing relevant.

    Parameters
    ----------
    state : AgentState
        Current graph state.
        Reads: retrieved_chunks, no_context_found, messages,
               original_query, topic_filter.

    Returns
    -------
    dict
        Updates: final_response, messages (with new AIMessage appended).
    """
    settings = get_settings()
    llm = LLMFactory(settings).create()

    # ---- Hallucination Guard -----------------------------------------------
    if state.get("no_context_found", False):
        no_context_message = (
            "I was unable to find relevant information in the corpus for your query. "
            "This may mean the topic is not yet covered in the study material, or "
            "your query may need to be rephrased. Please try a more specific "
            "deep learning topic such as 'LSTM forget gate' or 'CNN pooling layers'."
        )
        response = AgentResponse(
            answer=no_context_message,
            sources=[],
            confidence=0.0,
            no_context_found=True,
            rewritten_query=state.get("rewritten_query", ""),
        )
        return {
            "final_response": response,
            "messages": [AIMessage(content=no_context_message)],
        }

    # ---- Build Context from Retrieved Chunks --------------------------------
    context_blocks = []
    source_citations = []
    retrieved_chunks = state.get("retrieved_chunks", [])
    for chunk in retrieved_chunks:
        citation = f"[SOURCE: {chunk.metadata.topic} | {chunk.metadata.source}]"
        source_citations.append(citation)
        context_blocks.append(f"{citation}\n{chunk.chunk_text}")

    context_text = "\n\n".join(context_blocks)
    avg_confidence = (
        sum(chunk.score for chunk in retrieved_chunks)
        / len(retrieved_chunks)
        if retrieved_chunks
        else 0.0
    )

    trimmed_history = trim_messages(
        state.get("messages", []),
        max_tokens=settings.max_context_tokens,
        token_counter=llm,
        strategy="last",
        allow_partial=False,
    )

    prompt_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Retrieved context:\n\n{context_text}"),
        *trimmed_history,
    ]

    original_query = state.get("original_query", "")
    if original_query:
        prompt_messages.append(HumanMessage(content=original_query))

    llm_response = llm.invoke(prompt_messages)
    answer = str(llm_response.content)

    response = AgentResponse(
        answer=answer,
        sources=sorted(set(source_citations)),
        confidence=avg_confidence,
        no_context_found=False,
        rewritten_query=state.get("rewritten_query", ""),
    )
    new_ai_message = AIMessage(content=answer)
    return {
        "final_response": response,
        "messages": [new_ai_message],
    }


# ---------------------------------------------------------------------------
# Routing Function
# ---------------------------------------------------------------------------


def should_retry_retrieval(state: AgentState) -> str:
    # Always route to generation.
    # The generation_node itself handles the 'no_context_found' flag cleanly 
    # to return the Hallucination Guard blocked response.
    # We do NOT skip to END because the UI expects a 'final_response' object.
    return "generate"
