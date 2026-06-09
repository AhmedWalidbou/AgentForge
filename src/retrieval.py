from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from vector_store import search
from typing import List
import time
import re


def clean_query(query: str) -> str:
    """
    Clean and normalize the query text.
    Removes extra spaces and special characters.
    """
    query = query.strip()
    query = re.sub(r' +', ' ', query)
    return query


def retrieve(
    query: str,
    model: SentenceTransformer,
    client: QdrantClient,
    top_k: int = 3,
    min_score: float = 0.3
) -> List[dict]:
    """
    Encode the query and retrieve the most relevant chunks.
    Measures retrieval time and logs results with rank.
    """
    cleaned_query = clean_query(query)

    start_time = time.time()
    query_embedding = model.encode([cleaned_query])[0].tolist()
    results = search(client, query_embedding, top_k=top_k, min_score=min_score)
    elapsed = (time.time() - start_time) * 1000

    print(f"Query     : {cleaned_query}")
    print(f"Time      : {elapsed:.2f} ms")
    print(f"Results   : {len(results)} found")

    for i, result in enumerate(results):
        print(f"  Rank {i+1} : score={result['score']:.4f} | {result['filename']}")

    return results


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents
    from embeddings import load_embedding_model, generate_embeddings
    from vector_store import get_qdrant_client, create_collection, store_embeddings

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks = generate_embeddings(chunks, model)

    client = get_qdrant_client()
    create_collection(client)
    store_embeddings(client, chunks)

    queries = [
        "Qu'est-ce que le code de Hamming ?",
        "Comment fonctionne le codage de Huffman ?",
        "Qu'est-ce que le RSB ?"
    ]

    for query in queries:
        print(f"\n{'='*50}")
        results = retrieve(query, model, client)
        for i, result in enumerate(results):
            print(f"\n--- Result {i+1} ---")
            print(result["text"][:150])