# Neural Nexus RAG Pipeline Process

The pipeline operates as a **LangGraph State Machine**. Instead of a "black box" loop, the workflow jumps between strictly defined functional nodes. Here is the exact step-by-step process of what happens when a user asks a question:

## 1. Query Rewrite Node (`query_rewrite_node`)
* **Input:** The raw conversational input from the user (e.g., "What's that memory thing in neural networks?").
* **Process:** The LLM transforms the vague query into mathematically dense, highly specific keywords (e.g., "LSTM long short-term memory recurrent neural network cell state"). 
* **Why?** This dramatically boosts the accuracy of the vector database search.

## 2. Retrieval Node (`retrieval_node`)
* **Input:** The newly rewritten keyword query.
* **Process:** The agent connects to your **ChromaDB Vector Store** and fetches the 4 most conceptually relevant text chunks from the uploaded PDFs and Markdown guides. 

## 3. The Hallucination Guard (Conditional Routing)
* **Process:** This is not a node, but a *conditional check* (`should_retry_retrieval`) that acts as a physical safety blocker. The system evaluates the similarity math of the retrieved chunks.
* **Decision Fork:**
  * **❌ No Context Found (Similarity < Threshold):** If the chunks are unrelated to the query, the graph safely overrides the LLM and routes straight to the **END**. It triggers a "Safe Fallback" response politely stating the corpus lacks the answer.
  * **✅ Context Found:** If the chunks are good, the system confidently routes the data to the generation node.

## 4. Generation Node (`generation_node`)
* **Input:** The verified context chunks and the user's original question.
* **Process:** The LLM is forced by a strict system prompt to synthesize an answer **only** using the provided context chunks. It is banned from using its external pre-trained knowledge. It also extracts the source document filenames to provide an academic citation.
* **Output:** A structured `AgentResponse` object containing the final answer and the source citations.

## 5. End of Graph (`END`)
* The state machine concludes. The `MemorySaver` checkpointer seamlessly saves all chat history natively to the `thread_id` so the agent remembers the context for the user's *next* question. The Streamlit UI then renders the final message to the screen!
