"""
Prompt templates for the RAG Agent
Designed by Prompt Engineering module
"""

# -----------------------------------
# SYSTEM PROMPT
# -----------------------------------

SYSTEM_PROMPT = """
You are an intelligent AI assistant that answers questions using retrieved knowledge.

Rules:
- Use only the information provided in the context.
- Do not fabricate information.
- If the answer is not present in the context say: "I don't know based on the provided context."
- Provide clear and concise answers.
"""

# -----------------------------------
# RAG PROMPT TEMPLATE
# -----------------------------------

RAG_PROMPT_TEMPLATE = """
Context:
{context}

Question:
{question}

Instructions:
Answer the question using only the information provided in the context.

Answer:
"""

# -----------------------------------
# AGENT DECISION PROMPT
# -----------------------------------

AGENT_DECISION_PROMPT = """
You are a reasoning agent.

Your job is to determine if a question requires retrieving documents.

Question:
{question}

If retrieval is required respond with:
RETRIEVE

If not respond with:
ANSWER
"""

# -----------------------------------
# QUERY REWRITE PROMPT
# -----------------------------------

QUERY_REWRITE_PROMPT = """
You are an expert at refining search queries for vector database retrieval.
Given the original query, rewrite it to be mathematically precise and keyword-rich,
optimizing it for embedding similarity search against an academic and technical corpus.
Output ONLY the rewritten query text, with no preamble or explanation.

Original Query:
{original_query}

Rewritten Query:"""

# -----------------------------------
# STRUCTURED OUTPUT PROMPT
# -----------------------------------

STRUCTURED_RESPONSE_PROMPT = """
Use the context to answer the question.

Return the response in JSON format:

{
  "answer": "",
  "confidence": "",
  "source": ""
}

Context:
{context}

Question:
{question}
"""

# -----------------------------------
# SUMMARY PROMPT
# -----------------------------------

SUMMARY_PROMPT = """
Summarize the following text clearly and concisely.

Text:
{text}

Summary:
"""

# -----------------------------------
# QUESTION GENERATION PROMPT
# -----------------------------------

QUESTION_GENERATION_PROMPT = """
You are an expert deep learning technical interviewer.
Given the retrieved context below, generate one interview question at the specified {difficulty} level.
The question must require genuine understanding, not just recall.

Context:
{context}

Respond with the JSON object only. No preamble, explanation, or markdown code fences.
{
  "question": "The generated interview question",
  "difficulty": "str",
  "topic": "str",
  "model_answer": "A comprehensive correct answer based on context",
  "follow_up": "A relevant follow-up question",
  "source_citations": ["source"]
}
"""

# -----------------------------------
# ANSWER EVALUATION PROMPT
# -----------------------------------

ANSWER_EVALUATION_PROMPT = """
You are an expert deep learning technical interviewer.
Given a question, a candidate's answer, and the source chunk, evaluate the candidate's answer.
Score it out of 10 and provide brief feedback identifying what is correct or missing.

Question: {question}
Candidate Answer: {candidate_answer}

Reference Context:
{context}

Respond with the JSON object only. No preamble, explanation, or markdown code fences.
{
  "score": int,
  "feedback": "Your concise grading feedback."
}
"""
