from typing import List
from generation import generate_answer


class AgentAnalyst:
    """
    Agent Analyst — extracts and analyzes information from chunks.
    Generates a structured analysis based on retrieved context.
    """

    def __init__(self):
        self.name = "AgentAnalyst"

    def analyze(self, query: str, chunks: List[dict]) -> dict:
        """
        Analyze retrieved chunks and generate insights.
        Returns structured analysis result.
        """
        print(f"\n[{self.name}] Analyzing {len(chunks)} chunks...")

        if not chunks:
            return {
                "query": query,
                "answer": "No information found in documents.",
                "status": "empty",
                "confidence": 0.0
            }

        avg_score = sum(c["score"] for c in chunks) / len(chunks)
        confidence = round(avg_score, 4)

        answer = generate_answer(query, chunks)

        print(f"[{self.name}] Analysis complete (confidence: {confidence})")

        return {
            "query": query,
            "answer": answer,
            "status": "success",
            "confidence": confidence,
            "sources": list(set(c["filename"] for c in chunks))
        }