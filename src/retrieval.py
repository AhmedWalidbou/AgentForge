from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from vector_store import search
from typing import List


def retrieve(
    query: str,
    model: SentenceTransformer,
    client: QdrantClient,
    top_k: int = 3
) -> List[dict]:
    """
    Encode the query and retrieve the most relevant chunks.
    """
    query_embedding = model.encode([query])[0].tolist()
    results = search(client, query_embedding, top_k=top_k)
    return results


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents
    from embeddings import load_embedding_model, generate_embeddings
    from vector_store import get_qdrant_client, create_collection, store_embeddings

    documents = load_all_pdfs("../data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks = generate_embeddings(chunks, model)

    client = get_qdrant_client()
    create_collection(client)
    store_embeddings(client, chunks)

    query = "Qu'est-ce que le code de Hamming ?"
    results = retrieve(query, model, client)

    print(f"Query: {query}")
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} (score: {result['score']:.4f}) ---")
        print(result["text"][:200])