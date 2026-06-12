import json
import os
from typing import List
from datetime import datetime


MEMORY_FILE = "data/agent_memory.json"


class AgentMemory:
    """
    Conversational memory for AgentForge.
    Stores conversation history and allows context retrieval.
    """

    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.history = []
        self._load()

    def _load(self) -> None:
        """
        Load memory from disk if exists.
        """
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                self.history = json.load(f)
            print(f"[Memory] Loaded {len(self.history)} past interactions")
        else:
            self.history = []

    def _save(self) -> None:
        """
        Save memory to disk.
        """
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

    def add(self, query: str, answer: str, score: float, verdict: str) -> None:
        """
        Add a new interaction to memory.
        Keeps only the last max_history interactions.
        """
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "answer": answer,
            "score": score,
            "verdict": verdict
        }

        self.history.append(interaction)

        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

        self._save()
        print(f"[Memory] Saved interaction ({len(self.history)}/{self.max_history})")

    def get_context(self, last_n: int = 3) -> str:
        """
        Get last N interactions as context string.
        Used to give the agent conversation history.
        """
        if not self.history:
            return ""

        recent = self.history[-last_n:]
        context = "Previous interactions:\n"

        for i, item in enumerate(recent):
            context += f"\nQ{i+1}: {item['query']}\n"
            context += f"A{i+1}: {item['answer'][:200]}\n"

        return context

    def clear(self) -> None:
        """
        Clear all memory.
        """
        self.history = []
        if os.path.exists(MEMORY_FILE):
            os.remove(MEMORY_FILE)
        print("[Memory] Memory cleared")

    def summary(self) -> dict:
        """
        Return memory statistics.
        """
        if not self.history:
            return {"total": 0, "avg_score": 0.0}

        avg_score = sum(i["score"] for i in self.history) / len(self.history)

        return {
            "total": len(self.history),
            "avg_score": round(avg_score, 4),
            "last_query": self.history[-1]["query"] if self.history else None
        }


if __name__ == "__main__":
    memory = AgentMemory()

    memory.add("Qu'est-ce que le codage de Huffman ?", "Le codage de Huffman est...", 0.8, "good")
    memory.add("Comment fonctionne Hamming ?", "Le code de Hamming est...", 0.9, "good")
    memory.add("Qu'est-ce que le RSB ?", "I cannot find...", 0.0, "poor")

    print(f"\nMemory summary: {memory.summary()}")
    print(f"\nContext:\n{memory.get_context(last_n=2)}")