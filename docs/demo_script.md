# Part 3: Presentations & QA Demo

## 1. 60-Second Demo Script

**[0:00 - 0:10] Introduction & Ingestion**
*Action: Open the Streamlit UI, select `ann_intermediate.md` and `rnn_intermediate.md` from `data/corpus/`.*
"Welcome to Neural Nexus! We built an interview prep RAG agent. Let's start by ingesting some core study material into our ChromaDB vector store. I'll ingest ANN and RNN."
*Action: Click 'Ingest Documents'. Wait for success message.*

**[0:10 - 0:20] Duplicate Detection**
*Action: Upload `ann_intermediate.md` a second time and click 'Ingest Documents'.*
"Now, watch what happens if I accidentally upload the exact same document again. Our backend uses a deterministic MD5 hash of the file contents. As you can see by the 'skipped duplicates' message, it caught the duplicate immediately without blowing up our database."

**[0:20 - 0:35] Normal Query & Source Citation**
*Action: Type "What is the vanishing gradient problem?" into the Chat. Submit.*
"Let's test our agent. I'll ask it about vanishing gradients. Notice the response—it synthesised an answer directly from the RNN document, and more importantly, it cited its exact source at the bottom. Our generation node enforces these citations natively."

**[0:35 - 0:45] Hallucination Guard**
*Action: Type "What is the capital of France?" into the Chat. Submit.*
"A critical requirement for RAG is knowing what you *don't* know. If I ask it about the capital of France, our Python-level hallucination guard triggers before the LLM even sees the prompt. It gracefully refuses to answer, entirely preventing hallucination."

**[0:45 - 1:00] Stretch Feature / Closing**
*Action: Ask "Explain backpropagation like an interview question."*
"Finally, since this is an interview prep agent, we can have it generate practice questions for us based *only* on the corpus. And that's our end-to-end pipeline!"

---

## 2. Part 3 Interview Questions (To ask opposing teams)

### Question 1 (Single Topic)
**Question:** Walk me through the three main gates in an LSTM cell and explain what each one specifically controls.
**Model Answer:** LSTMs have a forget gate (decides what information to discard from the cell state), an input/update gate (decides what new information to add to the cell state), and an output gate (decides what information to broadcast from the cell state as the hidden state output).

### Question 2 (Connecting Two Topics)
**Question:** Seq2Seq models traditionally compressed an entire input sequence into a single context vector. Explain why this caused an informational bottleneck and how the Attention mechanism resolves it.
**Model Answer:** For long input sequences, compressing hundreds of words into one fixed-length vector forces the model to overwrite earlier semantics. Attention resolves this by giving the decoder access to *all* the hidden states of the encoder at every time step, allowing it to dynamically compute weights and focus on the specifically relevant inputs rather than a static bottleneck.

### Question 3 (System Design / Tradeoffs)
**Question:** In the ingestion pipeline, we chose a chunk size of 512 characters. If we were to dramatically increase the chunk size to 5,000 characters, what would break in our system or degrade our retrieval?
**Model Answer:** Two major things would break. First, semantic density would drop: embedding a 5,000 character chunk blurs the meaning of the vector, causing the retrieval node to miss specific keyword queries because the vector is an average of too many topics. Second, retrieving `k=4` chunks at 5,000 chars each would equal 20,000 characters, easily blowing past the 3,000 maximum context token ceiling defined in our `.env` limits, crashing the LLM context window.
