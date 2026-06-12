from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from agent_reader import AgentReader
from agent_analyst import AgentAnalyst
from agent_critic import AgentCritic
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


class AgentState(TypedDict):
    """
    State shared between all agents in the graph.
    """
    query: str
    chunks: List[dict]
    answer: str
    score: float
    verdict: str
    feedback: str
    approved: bool
    sources: List[str]
    confidence: float
    iteration: int


def build_agent_graph(model: SentenceTransformer, client: QdrantClient) -> StateGraph:
    """
    Build the LangGraph multi-agent pipeline.
    Reader → Analyst → Critic → END
    """
    reader = AgentReader(model, client)
    analyst = AgentAnalyst()
    critic = AgentCritic()

    def reader_node(state: AgentState) -> AgentState:
        """Agent Reader node — retrieves relevant chunks."""
        reading = reader.read(state["query"], top_k=5)
        return {
            **state,
            "chunks": reading.get("chunks", []),
            "confidence": reading.get("avg_score", 0.0)
        }

    def analyst_node(state: AgentState) -> AgentState:
        """Agent Analyst node — generates answer from chunks."""
        analysis = analyst.analyze(state["query"], state["chunks"])
        return {
            **state,
            "answer": analysis["answer"],
            "sources": analysis.get("sources", [])
        }

    def critic_node(state: AgentState) -> AgentState:
        """Agent Critic node — evaluates answer quality."""
        critique = critic.critique(
            state["query"],
            state["answer"],
            state["chunks"]
        )
        return {
            **state,
            "score": critique["score"],
            "verdict": critique["verdict"],
            "feedback": critique["feedback"],
            "approved": critique["approved"],
            "iteration": state.get("iteration", 0) + 1
        }

    def should_retry(state: AgentState) -> str:
        """
        Decide if we should retry or end.
        Retry if not approved and iteration < 2.
        """
        if not state["approved"] and state.get("iteration", 0) < 2:
            print(f"\n[Graph] Answer not approved — retrying (iteration {state['iteration']})...")
            return "analyst"
        return "end"

    graph = StateGraph(AgentState)

    graph.add_node("reader", reader_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("reader")
    graph.add_edge("reader", "analyst")
    graph.add_edge("analyst", "critic")
    graph.add_conditional_edges(
        "critic",
        should_retry,
        {
            "analyst": "analyst",
            "end": END
        }
    )

    return graph.compile()


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents
    from embeddings import load_embedding_model, generate_embeddings
    from vector_store import get_qdrant_client, reset_collection, store_embeddings

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks = generate_embeddings(chunks, model)

    client = get_qdrant_client()
    reset_collection(client)
    store_embeddings(client, chunks)

    app = build_agent_graph(model, client)

    questions = [
        "Qu'est-ce que le codage de Huffman ?",
        "Comment fonctionne le code de Hamming ?",
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")

        result = app.invoke({
            "query": question,
            "chunks": [],
            "answer": "",
            "score": 0.0,
            "verdict": "",
            "feedback": "",
            "approved": False,
            "sources": [],
            "confidence": 0.0,
            "iteration": 0
        })

        print(f"\nFinal Answer : {result['answer']}")
        print(f"Score        : {result['score']}")
        print(f"Verdict      : {result['verdict']}")
        print(f"Approved     : {result['approved']}")
        print(f"Iterations   : {result['iteration']}")
        print("-"*60)