# The Neural Nexus: 5-Minute Demo Script

> **Goal**: This is our Part 3 presentation. No slides—just the live app. 
> We must show: ingestion, duplicate detection, successful query with citations, and the hallucination guard. Each team member presents their piece of the system architecture!

---

### Segment 1: Introduction & The Data Layer (1 Minute)
**Presenter**: Spoorthi (Corpus Architect)
* **Action:** (*Have the Streamlit UI open and clear of any documents*)
* **Script:** 
  "Hello, we are team Neural Nexus. Today we're presenting our Agentic Deep Learning Interview Prep RAG application. I am the Corpus Architect, and my focus was ensuring our models only learn from high-quality, verified academic literature. We ingested both Markdown summaries and major research papers—like the original 1997 LSTM paper by Hochreiter and Schmidhuber. 
* **Action:** (*Drag and drop the Markdown and PDF files into the File Uploader and click Ingest*)
* **Script:** "Notice the ingestion on the sidebar. Our chunking strategy uses recursive character splitting for PDFs to maintain sentence context, creating chunk sizes of 512 with a 50-character overlap."

---

### Segment 2: Pipeline idempontency & UX (1 Minute)
**Presenter**: Sreyesh (UX Lead)
* **Action:** (*Click the 'Ingest Documents' button a second time with the SAME files*)
* **Script:** 
  "As the UX Lead, I want a fast, resilient UI. Notice what happens when we try to ingest the same exact files again... it processes instantly. Our Pipeline Engineer built a deterministic MD5 hash for every chunk. ChromaDB recognizes these hashes and immediately skipped the duplicate inserts, protecting our vector space from bloat and preserving the user experience." 
* **Action:** (*Point to the Document Viewer on the left*)
* **Script:** "Here in the viewer, you can see how our chunks are loaded with clean metadata tagging difficulty and topic to help students isolate their studies."

---

### Segment 3: The Prompt Engine & Query Execution (1.5 Minutes)
**Presenter**: Vikram (Prompt Engineer)
* **Action:** (*Type "What is Backpropagation?" into the chat input and hit enter.*)
* **Script:** 
  "As the Prompt Engineer, my responsibility is the AI's reasoning logic. We implemented a 'Query Rewriting Node' in LangGraph behind the scenes. When a user asks a simple question like 'What is Backpropagation?', our agent reformats it using dense, mathematically rich search terms to pull the absolute best vectors from ChromaDB."
* **Action:** (*Open the 📎 Sources dropdown when the AI answers*)
* **Script:** 
  "You'll see the AI generated an excellent, mathematically accurate answer—but equally important, look at the sources. Our system prompt strictly commands the LLM to output exactly where it found the data using the metadata tags, giving the interviewer complete trust in the agent's response."

---

### Segment 4: System Guardrails & QA (1.5 Minutes)
**Presenter**: Teja (Pipeline Engineer) / Neural Nexus QA Team
* **Action:** (*Type "How do I bake a chocolate cake?" into the chat box*)
* **Script:** 
  "As QA Leads and Pipeline Engineers, our biggest priority was ensuring zero hallucinations. In a senior-level architecture, we don't just rely on the LLM to 'be honest'. We built a deterministic, Python-level Hallucination Guard into our LangGraph routing.
* **Action:** (*Wait for the 'I was unable to find relevant information' message to appear.*)
* **Script:**
  "When the retriever found no chunks exceeding our cosine similarity threshold, the Langgraph state machine bypassed generation entirely and cleanly refused to answer. This proves our pipeline is enterprise-ready and fail-safe. Thank you!"

---

## Part 3: QA Interview Questions to Ask the Other Teams!

*(Keep these ready on your phone/screen for the Q&A phase)*

**Question 1: The Vector Threshold Test (Cross-Topic)**
> **Question to ask:** "If a user asks an extremely vague question like '*What is the difference between how memory is handled in an RNN vs a CNN?*' How does your system guarantee that it fetches chunks from *both* topics instead of just returning results for the one it found first?"
> **Model Answer We Expect:** They should mention their `k` retrieval size being large enough (e.g., k >= 4) and talk about query rewriting or hybrid search ensuring both "RNN state" and "CNN pooling" keywords hit the vector store.

**Question 2: Idempotency Validation (Pipeline Architecture)**
> **Question to ask:** "If I accidentally upload the exact same 30-page PDF to your interface three times in a row, what exactly happens in your vector database, and how does your architecture prevent performance degradation?"
> **Model Answer We Expect:** They need to mention chunk hashing or document unique ID tracking (duplicate detection). If they admit their vector DB just duplicates the chunks 3 times, let the judges notice the flaw!

**Question 3: Hallucination Guarantee (Prompting vs Logic)**
> **Question to ask:** "If your vector search completely fails to find any chunks for a question, does your system rely on the LLM's system prompt to say 'I don't know', or do you have a hard-coded programming logic to block the LLM from trying?"
> **Model Answer We Expect:** The strongest answer is having a hard-coded threshold break (like our LangGraph conditional edge) rather than blindly trusting the LLM Prompt, which is prone to jailbreaking.