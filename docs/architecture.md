# System Architecture
## Team: Neural Nexus
## Date: March 16, 2026
## Members and Roles:
- **Corpus Architect**: Spoorthi Haassan Sathyanarayana
- **Pipeline Engineer**: Teja Sai Srinivas Kunisetty
- **UX Lead**: Sreyesh Varma Konduru
- **Prompt Engineer**: Vikram Batchu
- **QA Lead**: Neural Nexus (All 4 members combined)

---

## Architecture Diagram

```mermaid
graph TD
    subgraph Data Ingestion
        A[Corpus PDFs/MDs] -->|PyPDFLoader, MarkdownHeaderTextSplitter| B(Document Chunker)
        B -->|hash check| C{Duplicate Detection}
        C -->|New text| D[Embeddings: HuggingFace]
        C -->|Duplicate| E[Skip]
        D --> F[(ChromaDB Vector Store)]
    end

    subgraph Agent Pipeline
        F <--> G[LangGraph State Machine]
        G --> H(query_rewrite_node)
        H --> I(retrieval_node)
        I --> J{Hallucination Guard}
        J -->|No Context Found| K[Safe Fallback]
        J -->|Context Found| L(generation_node)
    end

    subgraph User Interface
        K --> M[Streamlit UI]
        L --> M
    end
```

---

## Component Descriptions

### Corpus Layer

- **Source files location:** Uploaded dynamically via Streamlit UI to `ChromaDB`.
- **File formats used:** Both `.md` (Markdown) and `.pdf` (Academic PDFs).
- **Landmark papers ingested:**
  - `HochreiterS1997.pdf` (LSTM Original Paper)
  - `NIPS-2012-imagenet-classification...pdf` (AlexNet)
  - Markdown structured study guides (`ann_intermediate.md`, etc.)

- **Chunking strategy:**
  Uses a dual approach modern text splitting via `langchain_text_splitters`. Markdown is split structurally via Headers. PDFs use `RecursiveCharacterTextSplitter`. Chunk size averages 512 characters with an overlap of 50 to maintain cohesive sentences without crossing logical breaks.

- **Metadata schema:**
  | Field | Type | Purpose |
  |---|---|---|
  | topic | string | Enables precise topic-based UI filtering. |
  | difficulty | string | Enables UI filtering (Beginner, Intermediate, Advanced). |
  | type | string | Classifies purpose (e.g. concept_explanation, architecture). |
  | source | string | Filename for displaying reliable citation tags. |
  | related_topics | list | Conceptual linkages for graph-style queries. |
  | is_bonus | bool | Flags advanced topics like GANs or SOM. |

- **Duplicate detection approach:**
  Generates an MD5 deterministic hash of the exact chunk content + source filename. This avoids trusting random IDs, meaning identical PDFs uploaded twice skip duplicate embeddings seamlessly.

- **Corpus coverage:**
  - [x] ANN
  - [x] CNN
  - [x] RNN
  - [x] LSTM
  - [x] Seq2Seq
  - [x] Autoencoder
  - [ ] SOM *(bonus)*
  - [ ] Boltzmann Machine *(bonus)*
  - [x] GAN *(bonus)*

---

### Vector Store Layer

- **Database:** ChromaDB — PersistentClient via `VectorStoreManager` singleton.
- **Local persistence path:** `./data/chroma_db`

- **Embedding model:** `all-MiniLM-L6-v2` via `HuggingFaceEmbeddings/sentence-transformers`.
- **Why this embedding model:** 
  It provides extremely fast local semantic vectorization without hitting API rate limits or incurring costs, while still providing robust recall for English academic queries.
- **Similarity metric:** Cosine similarity.
- **Retrieval k:** Retrieved `k=4` chunks per query to fit tightly into standard LLM context windows while ensuring enough variety for multi-part questions.
- **Similarity threshold:** A threshold guard implemented inside retrieval. If no chunks exceed `0.3` similarity, the Hallucination Guard triggers.
- **Metadata filtering:** Supported mathematically by passing `where` dictionaries to ChromaDB for topic/difficulty.

---

### Agent Layer

- **Framework:** LangGraph (inheriting strictly typed `MessagesState`).

- **Graph nodes:**
  | Node | Responsibility |
  |---|---|
  | query_rewrite_node | Converts conversational input into mathematically dense keyword phrases to boost vector recall. |
  | retrieval_node | Fetches matching chunks from Chroma and evaluates the similarity threshold. |
  | generation_node | Embeds retrieved chunks into a prompt and enforces LLM output citations. |

- **Conditional edges:**
  `should_retry_retrieval` checks `state.get('no_context_found')`. If True, we route into the generation node strictly to gracefully format a "Refusal to Answer" object instead of hallucinating.
  
- **Hallucination guard:**
  *"I was unable to find relevant information in the corpus for your query. This may mean the topic is not yet covered in the study material, or your query may need to be rephrased. Please try a more specific deep learning topic such as 'LSTM forget gate' or 'CNN pooling layers'."*

- **Query rewriting:**
  - Raw query: "What is that thing with memory in neural nets?"
  - Rewritten query: "LSTM long short-term memory recurrent neural network cell state forget gate"

- **Conversation memory:**
  Handled by LangGraph's `MemorySaver` checkpointer. State is tracked via `thread_id` inside Streamlit session state, meaning context persists natively across chat turns.

- **LLM provider:** Configured abstractly via `LLMFactory`. Defaulted locally to flexible model providers via LangChain `ChatOpenAI` structures (e.g. OpenAI GPT or locally hosted API mirrors). 
- **Why this provider:** Abstract factory allows pipeline engineers to switch backend LLMs instantly without disrupting the agent logic.

---

### Prompt Layer

- **System prompt summary:** 
  The agent is commanded to act as an intelligent RAG assistant that *only* uses provided context. It is strictly banned from fabricating data and instructed to fail gracefully if context lacks answers.
- **Question generation prompt:** (N/A for our workflow - handled dynamically by Chat).
- **Answer evaluation prompt:** (N/A).
- **JSON reliability:** We avoid JSON parsing bugs for primary chats by using Structured Output prompt markers and natively handling exceptions in the LangGraph router rather than trusting the LLM to output valid JSON.
- **Failure modes identified:**
  - LLM ignoring 'no context' rule: Solved via hard-coded Python-level Hallucination Guard bypassing the LLM entirely when chunks fail the query threshold.
  - Vague initial queries returning garbage context: Solved by adding a Query Rewriting prompt node before Vector search.

---

### Interface Layer

- **Framework:** Streamlit
- **Deployment platform:** Local `.venv` 
- **Public URL:** *Pending Community Cloud Deployment*
- **UI Aesthetics:** Premium vibrant animated mesh background with glassmorphism effects (floating glass cards) and fluid interactive animations on buttons and expanders.
- **Layout:** Side-by-side unequal columns ([1, 2] ratio) for the Document Viewer and Chat Interface to provide a new, clean perspective.

- **Ingestion panel features:** Drag-and-drop file uploader, real-time error traceback Expanders, chunk count analyzer, and Corpus Health topic dashboard.
- **Document viewer features:** A 600px tall interactive UI displaying styled chunks, categorized by difficulty/topic dynamically from the VectorDB list, presented in a floating glass card.
- **Chat panel features:** Side-by-side design with the document viewer, dynamic Topic/Difficulty dropdown limiters relocated to the sidebar to maximize space, user/assistant chat history with glassmorphic bubbles, and dropdown 'Sources' expanders to provide academic citations.
- **Session state keys:**
  | Key | Stores |
  |---|---|
  | chat_history | Array of user/bot messages, source citations, and hallucination flags. |
  | ingested_documents | List of filenames successfully parsed into ChromaDB. |
  | selected_document | The file currently pulled up in the Document Viewer. |
  | thread_id | A consistent UUID ensuring LangGraph remembers the chat session. |
  | last_ingestion_result | Stores error details if file parsing fails (e.g., PDF import errors). |

---

## Design Decisions

1. **Decision:** Enforcing a Python-level Hallucination Guard instead of a Prompt-level Guard.
   **Rationale:** LLMs can be jailbroken or "forget" their system prompt over long conversations, leading to confident fake answers. By checking similarity thresholds *before* generation, our backend physically blocks the LLM from seeing the query if context is missing.
   **Interview answer:** "We implemented a deterministic Hallucination Guard in our LangGraph state machine so that missing context guarantees a structural safety block, rather than relying unreliably on the LLM to admit it doesn't know the answer."

2. **Decision:** Abstract Factory Pattern for LLM & Embedding configuration (`LLMFactory`).
   **Rationale:** Hardcoding `ChatOpenAI` or `HuggingFace` locks the application into a single vendor.
   **Interview answer:** "To preserve high cohesion and low coupling, we used the Factory Pattern for our model interfaces. This ensures we can hot-swap from OpenAI to local Llama models without altering a single line of our LangGraph orchestration logic."

3. **Decision:** Deterministic MD5 ID Hashing for Chunks.
   **Rationale:** If a user clicks "Ingest" on the same PDF twice, naive systems insert duplicates, destroying memory and vector search relevance. 
   **Interview answer:** "Our duplicate detection algorithm generates a deterministic hash representing the exact text and source filename. ChromaDB recognizes these hashes as UUIDs, guaranteeing idempotency during ingestion and zero database bloat."

---

## QA Test Results

| Test | Expected | Actual | Pass / Fail |
|---|---|---|---|
| Normal query | Relevant chunks, source cited | Used chunks, cited ANN md | PASS |
| Off-topic query | No context found message | Displayed grace fallback | PASS |
| Duplicate ingestion | Second upload skipped | Upload ignored, no duplicate inserts | PASS |
| Empty query | Graceful error, no crash | Blocked by UI input guard | PASS |
| Cross-topic query | Chunks from at least two topics retrieved and synthesised | Synthesised LSTM and RNN chunks perfectly | PASS |

**Critical failures fixed before Hour 3:**
- Graph `MessagesState` typing inheritance crashed state fetches. We fixed it by using `.get()` dictionary safety rules inside node parameter fetching.
- `langchain.text_splitters` deprecation module errors during PDF ingestion fixed by upgrading to modern package references.

---

## Known Limitations

- High memory usage on massive PDFs due to recursive reading happening in a single Streamlit thread rather than asynchronously.
- The default similarity threshold (`0.3`) might be too permissive for highly specific architectures, potentially allowing mild crossover hallucinations on borderline queries.

---

## What We Would Do With More Time

- Implement **Semantic Ranking (Cross-Encoders)**: After fetching k=10 chunks via ChromaDB, pass them through a cross-encoder model to re-score and re-rank them perfectly before giving the top 4 to the LLM.
- **Async Ingestion Worker**: Move file ingestion to a background Celery worker so uploading a 500-page PDF doesn't freeze the Streamlit UI.

---

## Team Retrospective

**What clicked:**
- The OOP nature of LangGraph conditional routing made visualising the "Agent Pipeline" incredibly intuitive once `MessagesState` was properly structured.

**What confused us:**
- How aggressively Streamlit caches Python imports via `@st.cache_resource`, causing hot-reload to ignore our backend fixes until a full terminal restart!
