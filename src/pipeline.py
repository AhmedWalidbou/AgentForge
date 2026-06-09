import time
from ingestion import load_all_pdfs
from chunking import chunk_documents
from embeddings import load_embedding_model, generate_embeddings
from vector_store import get_qdrant_client, create_collection, store_embeddings, get_collection_stats
from retrieval import retrieve
from generation import generate_answer


class AgentForge:
    """
    Main pipeline — connects all modules together.
    RAG system : ingestion → chunking → embeddings → retrieval → generation
    """

    def __init__(self, data_folder: str = "data"):
        self.data_folder = data_folder
        self.model = None
        self.client = None
        self.is_ready = False
        self.build_time_ms = None
        self.qa_log = []

    def build(self) -> None:
        """
        Load documents, generate embeddings, store in Qdrant.
        Measures total build time.
        """
        print("Building AgentForge pipeline...")
        start = time.time()

        documents = load_all_pdfs(self.data_folder)
        chunks = chunk_documents(documents)

        self.model = load_embedding_model()
        chunks = generate_embeddings(chunks, self.model)

        self.client = get_qdrant_client()
        create_collection(self.client)
        store_embeddings(self.client, chunks)

        self.build_time_ms = (time.time() - start) * 1000
        self.is_ready = True

        print(f"\nPipeline ready in {self.build_time_ms:.2f} ms")
        get_collection_stats(self.client)

    def ask(self, query: str, top_k: int = 3, score_threshold: float = 0.4) -> dict:
        """
        Ask a question and get an answer with sources.
        Raises RuntimeError if pipeline is not built yet.
        Skips Mistral if all scores are below threshold.
        """
        if not self.is_ready:
            raise RuntimeError("Pipeline not ready. Call build() first.")

        start = time.time()
        results = retrieve(query, self.model, self.client, top_k)

        avg_score = sum(r["score"] for r in results) / len(results) if results else 0

        if avg_score < score_threshold:
            answer = "Cette question est hors sujet par rapport aux documents disponibles."
            print(f"Low scores (avg={avg_score:.4f}) — Mistral not called")
        else:
            answer = generate_answer(query, results)

        elapsed = (time.time() - start) * 1000

        found = avg_score >= score_threshold
        self.qa_log.append({
            "query": query,
            "elapsed_ms": round(elapsed, 2),
            "found": found
        })

        return {
            "query": query,
            "answer": answer,
            "elapsed_ms": round(elapsed, 2),
            "avg_score": round(avg_score, 4),
            "sources": [
                {
                    "filename": r["filename"],
                    "score": r["score"],
                    "text": r["text"][:200]
                }
                for r in results
            ]
        }

    def report(self) -> None:
        """
        Print global summary of all questions asked.
        """
        if not self.qa_log:
            print("No questions asked yet.")
            return

        total = len(self.qa_log)
        found = sum(1 for q in self.qa_log if q["found"])
        avg_time = sum(q["elapsed_ms"] for q in self.qa_log) / total

        print("\n" + "="*60)
        print("AGENTFORGE — GLOBAL REPORT")
        print("="*60)
        print(f"Build time     : {self.build_time_ms:.2f} ms")
        print(f"Total questions: {total}")
        print(f"Answers found  : {found}/{total}")
        print(f"Success rate   : {(found/total)*100:.1f}%")
        print(f"Avg response   : {avg_time:.2f} ms")
        print("="*60)


if __name__ == "__main__":
    agent = AgentForge(data_folder="data")
    agent.build()

    questions = [
        "Qu'est-ce que le codage de Huffman ?",
        "Comment fonctionne le code de Hamming ?",
        "Qu'est-ce que le RSB ?"
    ]

    for question in questions:
        print(f"\nQuestion : {question}")
        response = agent.ask(question)
        print(f"Answer   : {response['answer']}")
        print(f"Time     : {response['elapsed_ms']} ms")
        print(f"Sources  : {len(response['sources'])} found")
        print("-"*60)

    agent.report()