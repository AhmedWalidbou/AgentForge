from typing import List
from retrieval import retrieve
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


class AgentReader:
    """
    Agent Reader — reads and understands documents.
    Retrieves relevant chunks based on a query.
    """

    def __init__(self, model: SentenceTransformer, client: QdrantClient):
        self.model = model
        self.client = client
        self.name = "AgentReader"

    def read(self, query: str, top_k: int = 5) -> dict:
        """
        Read documents and retrieve relevant chunks.
        Returns structured reading result.
        """
        print(f"\n[{self.name}] Reading documents for: '{query}'")

        results = retrieve(query, self.model, self.client, top_k=top_k)

        if not results:
            print(f"[{self.name}] No relevant documents found.")
            return {
                "query": query,
                "chunks": [],
                "status": "empty",
                "message": "No relevant documents found."
            }

        avg_score = sum(r["score"] for r in results) / len(results)

        print(f"[{self.name}] Found {len(results)} chunks (avg score: {avg_score:.4f})")

        return {
            "query": query,
            "chunks": results,
            "status": "success",
            "avg_score": round(avg_score, 4),
            "num_chunks": len(results)
        }