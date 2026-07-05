import sys
import os
sys.path.insert(0, ".")
sys.path.insert(0, "src")

from embeddings import load_embedding_model, generate_embeddings
from vector_store import get_qdrant_client, create_collection, store_embeddings, reset_collection
from ingestion import load_all_pdfs
from chunking import chunk_documents
from agent_graph import build_agent_graph


model = None
client = None
agent_app = None


def initialize_pipeline(data_folder: str = "data") -> None:
    """
    Initialize the full AgentForge pipeline.
    Load documents, embeddings, vector store and agent graph.
    """
    global model, client, agent_app

    print("Initializing AgentForge pipeline...")

    model = load_embedding_model()
    client = get_qdrant_client()

    try:
        reset_collection(client)
    except Exception:
        create_collection(client)

    if os.path.exists(data_folder) and os.listdir(data_folder):
        pdfs = [f for f in os.listdir(data_folder) if f.endswith(".pdf")]
        if pdfs:
            documents = load_all_pdfs(data_folder)
            chunks = chunk_documents(documents)
            chunks = generate_embeddings(chunks, model)
            store_embeddings(client, chunks)
            print(f"Pipeline ready — {len(chunks)} chunks loaded")
        else:
            print("No PDF found — pipeline ready for new documents")
    else:
        print("No documents found — pipeline ready for new documents")

    agent_app = build_agent_graph(model, client)
    print("Agent graph ready")


def run_pipeline(
    query: str,
    use_case: str = "general",
    system_prompt: str = "",
    top_k: int = 3
) -> dict:
    """
    Run the full multi-agent pipeline for a query.
    Initializes pipeline if not already done.
    Returns answer, sources, score, verdict.
    """
    global model, client, agent_app

    if agent_app is None:
        initialize_pipeline()

    initial_state = {
        "query": query,
        "chunks": [],
        "answer": "",
        "score": 0.0,
        "verdict": "",
        "feedback": "",
        "approved": False,
        "sources": [],
        "confidence": 0.0,
        "iteration": 0
    }

    result = agent_app.invoke(initial_state)

    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "score": result.get("score", 0.0),
        "verdict": result.get("verdict", ""),
        "approved": result.get("approved", False),
        "confidence": result.get("confidence", 0.0),
        "use_case": use_case
    }


if __name__ == "__main__":
    initialize_pipeline()

    print("\nTest query:")
    result = run_pipeline("Qu'est-ce que le codage de Huffman ?", "general")
    print(f"Answer  : {result['answer'][:100]}...")
    print(f"Score   : {result['score']}")
    print(f"Approved: {result['approved']}")