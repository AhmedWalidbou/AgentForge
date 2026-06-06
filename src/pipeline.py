from ingestion import load_all_pdfs
from chunking import chunk_documents
from embeddings import load_embedding_model, generate_embeddings
from vector_store import get_qdrant_client, create_collection, store_embeddings
from retrieval import retrieve
from generation import generate_answer


class AgentForge:
    """
    Main pipeline — connects all modules together.
    """

    def __init__(self, data_folder: str = "../data"):
        self.data_folder = data_folder
        self.model = None
        self.client = None

    def build(self):
        """
        Load documents, generate embeddings, store in Qdrant.
        """
        print("Building AgentForge pipeline...")

        documents = load_all_pdfs(self.data_folder)
        chunks = chunk_documents(documents)

        self.model = load_embedding_model()
        chunks = generate_embeddings(chunks, self.model)

        self.client = get_qdrant_client()
        create_collection(self.client)
        store_embeddings(self.client, chunks)

        print("Pipeline ready.")

    def ask(self, query: str, top_k: int = 3) -> dict:
        """
        Ask a question and get an answer with sources.
        """
        results = retrieve(query, self.model, self.client, top_k)
        answer = generate_answer(query, results)

        return {
            "query": query,
            "answer": answer,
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
    agent = AgentForge(data_folder="../data")
    agent.build()

    questions = [
        "Qu'est-ce que le codage de Huffman ?",
        "Comment fonctionne le code de Hamming ?",
        "Qu'est-ce que le RSB ?"
    ]

    for question in questions:
        print(f"\nQuestion: {question}")
        response = agent.ask(question)
        print(f"Answer: {response['answer']}")
        print(f"Sources: {len(response['sources'])} found")