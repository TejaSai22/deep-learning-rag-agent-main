"""
Guardrails to reduce hallucination in responses
"""

HALLUCINATION_GUARD = """
Before answering, verify that the information exists in the provided context.

If the answer is not present in the context respond with:
"I don't know based on the provided context."

Never fabricate information.
"""
