from rag_agent.utils.prompt_builder import build_rag_prompt

def test_prompt():
    context = "Retrieval-Augmented Generation combines document retrieval with language models."
    question = "What is Retrieval-Augmented Generation?"

    prompt = build_rag_prompt(context, question)

    print(prompt)

if __name__ == "__main__":
    test_prompt()
