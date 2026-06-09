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

    def ask(self, query: str, top_k: int = 3) -> dict:
        """
        Ask a question and get an answer with sources.
        Raises RuntimeError if pipeline is not built yet.
        """
        if not self.is_ready:
            raise RuntimeError("Pipeline not ready. Call build() first.")

        start = time.time()
        results = retrieve(query, self.model, self.client, top_k)
        answer = generate_answer(query, results)
        elapsed = (time.time() - start) * 1000

        return {
            "query": query,
            "answer": answer,
            "elapsed_ms": round(elapsed, 2),
            "sources": [
                {
                    "filename": r["filename"],
                    "score": r["score"],
                    "text": r["text"][:200]
                }
                for r in results
            ]
        }


if __name__ == "__main__":
    agent = AgentForge(data_folder="data")
    agent.build()

    questions = [
        "Qu'est-ce que le codage de Huffman ?",
        "Comment fonctionne le code de Hamming ?",
        "Qu'est-ce que le RSB ?"
    ]

    print("\n" + "="*60)
    print("AGENTFORGE — RAPPORT FINAL")
    print("="*60)

    for question in questions:
        print(f"\nQuestion : {question}")
        response = agent.ask(question)
        print(f"Answer   : {response['answer']}")
        print(f"Time     : {response['elapsed_ms']} ms")
        print(f"Sources  : {len(response['sources'])} found")
        print("-"*60)