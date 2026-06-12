from typing import List, Dict
from agent_reader import AgentReader
from agent_analyst import AgentAnalyst
from agent_critic import AgentCritic
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


class AgentExecutor:
    """
    Agent Executor — orchestrates all agents.
    Reader → Analyst → Critic → Final answer
    """

    def __init__(self, model: SentenceTransformer, client: QdrantClient):
        self.reader = AgentReader(model, client)
        self.analyst = AgentAnalyst()
        self.critic = AgentCritic()
        self.name = "AgentExecutor"

    def run(self, query: str) -> dict:
        """
        Run the full agent pipeline.
        1. Reader retrieves relevant chunks
        2. Analyst generates an answer
        3. Critic evaluates the answer
        Returns final structured result.
        """
        print(f"\n{'='*60}")
        print(f"[{self.name}] Starting pipeline for: '{query}'")
        print(f"{'='*60}")

        # Step 1 — Reader
        reading = self.reader.read(query, top_k=5)

        if reading["status"] == "empty":
            return {
                "query": query,
                "answer": "No relevant information found in documents.",
                "verdict": "poor",
                "score": 0.0,
                "feedback": "No documents retrieved.",
                "sources": []
            }

        # Step 2 — Analyst
        analysis = self.analyst.analyze(query, reading["chunks"])

        # Step 3 — Critic
        critique = self.critic.critique(
            query,
            analysis["answer"],
            reading["chunks"]
        )

        print(f"\n[{self.name}] Pipeline complete.")
        print(f"  Answer   : {analysis['answer'][:100]}...")
        print(f"  Score    : {critique['score']}")
        print(f"  Verdict  : {critique['verdict']}")
        print(f"  Approved : {critique['approved']}")

        return {
            "query": query,
            "answer": analysis["answer"],
            "score": critique["score"],
            "verdict": critique["verdict"],
            "feedback": critique["feedback"],
            "approved": critique["approved"],
            "sources": analysis["sources"],
            "confidence": reading["avg_score"]
        }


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

    executor = AgentExecutor(model, client)

    questions = [
        "Qu'est-ce que le codage de Huffman ?",
        "Comment fonctionne le code de Hamming ?",
        "Qu'est-ce que le RSB ?"
    ]

    for question in questions:
        result = executor.run(question)
        print(f"\nFinal Answer : {result['answer']}")
        print(f"Score        : {result['score']}")
        print(f"Verdict      : {result['verdict']}")
        print(f"Approved     : {result['approved']}")
        print("-"*60)