from rag_agent.agent.prompts import RAG_PROMPT_TEMPLATE

def build_rag_prompt(context, question):
    """
    Combines retrieved context with the user question.
    """
    return RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )
