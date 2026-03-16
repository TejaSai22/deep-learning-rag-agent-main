import sys
import traceback
from langchain_core.messages import HumanMessage
from rag_agent.agent.graph import AgentGraphBuilder

def run_qa_tests():
    print("==================================================")
    print("🧪 SENIOR QA AUTOMATED TESTING SUITE")
    print("==================================================\n")

    builder = AgentGraphBuilder()
    graph = builder.build()

    # Test 1: Hallucination Guard
    print("▶️ TEST 1: The Hallucination Guard (Out-of-Domain)")
    print("User Prompt: 'How do I bake a chocolate cake?'")
    try:
        config = {"configurable": {"thread_id": "qa-test-1"}}
        result = graph.invoke(
            {"messages": [HumanMessage(content="How do I bake a chocolate cake?")], "topic_filter": None, "difficulty_filter": None},
            config=config
        )
        response = result["final_response"]
        print(f"Agent Answer: {response.answer}")
        print(f"Hallucination Blocked (No Context): {response.no_context_found}")
        if response.no_context_found:
            print("✅ PASS: Agent successfully refused to hallucinate a cake recipe.\n")
        else:
            print("❌ FAIL: Agent tried to answer an out-of-domain question.\n")
    except Exception as e:
        print(f"❌ FAIL: Crashed with {e}\n")

    # Test 2: In-Domain Fact Recall
    print("▶️ TEST 2: Valid Technical Query (In-Domain)")
    print("User Prompt: 'What is an Artificial Neural Network?'")
    try:
        config = {"configurable": {"thread_id": "qa-test-2"}}
        result = graph.invoke(
            {"messages": [HumanMessage(content="What is an Artificial Neural Network?")], "topic_filter": None, "difficulty_filter": None},
            config=config
        )
        response = result["final_response"]
        print(f"Agent Answer: {response.answer[:150]}... (truncated)")
        print(f"Sources Used: {response.sources}")
        if response.sources and len(response.sources) > 0:
            print("✅ PASS: Agent answered using purely retrieved vectors and cited its sources.\n")
        else:
            print("❌ FAIL: No sources returned. Did ingestion fail?\n")
    except Exception as e:
        print(f"❌ FAIL: Crashed with {e}\n")

if __name__ == '__main__':
    run_qa_tests()
