from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typing import List
import uuid
import os


COLLECTION_NAME = "agentforge"
VECTOR_SIZE = 384
#VECTOR_SIZE = 768

MIN_SCORE = 0.3


def get_qdrant_client() -> QdrantClient:
    """
    Initialize Qdrant client with persistent storage.
    Data is saved to disk and survives restarts.
    """
    storage_path = "data/qdrant_storage"
    os.makedirs(storage_path, exist_ok=True)
    client = QdrantClient(path=storage_path)
    return client


def collection_exists(client: QdrantClient) -> bool:
    """
    Check if the collection already exists.
    """
    collections = client.get_collections().collections
    return any(c.name == COLLECTION_NAME for c in collections)


def create_collection(client: QdrantClient) -> None:
    """
    Create a Qdrant collection for storing embeddings.
    Skips creation if collection already exists.
    """
    if collection_exists(client):
        print(f"Collection already exists: {COLLECTION_NAME}")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )
    print(f"Collection created: {COLLECTION_NAME}")


def get_collection_stats(client: QdrantClient) -> dict:
    """
    Get statistics about the collection.
    Returns number of points and vector size.
    """
    info = client.get_collection(COLLECTION_NAME)
    stats = {
        "points_count": info.points_count,
        "vector_size": VECTOR_SIZE,
        "collection_name": COLLECTION_NAME
    }
    print(f"Collection stats:")
    print(f"  Points   : {stats['points_count']}")
    print(f"  Vec size : {stats['vector_size']}")
    return stats


def reset_collection(client: QdrantClient) -> None:
    """
    Delete and recreate the collection.
    Useful when reloading documents.
    """
    if collection_exists(client):
        client.delete_collection(COLLECTION_NAME)
    create_collection(client)
    print(f"Collection reset: {COLLECTION_NAME}")


def store_embeddings(client: QdrantClient, chunks: List[dict]) -> None:
    """
    Store chunks with embeddings into Qdrant.
    """
    points = []

    for chunk in chunks:
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=chunk["embedding"],
            payload={
                "chunk_id": chunk["chunk_id"],
                "filename": chunk["filename"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"]
            }
        )
        points.append(point)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print(f"Stored: {len(points)} chunks in Qdrant")


def search(client: QdrantClient, query_embedding: List[float], top_k: int = 3, min_score: float = MIN_SCORE) -> List[dict]:
    """
    Search for the most similar chunks.
    Filters results below min_score threshold.
    """
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )

    filtered = [
        {
            "text": hit.payload["text"],
            "filename": hit.payload["filename"],
            "score": hit.score
        }
        for hit in results.points
        if hit.score >= min_score
    ]

    print(f"Results found: {len(filtered)} (min_score={min_score})")
    return filtered


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents
    from embeddings import load_embedding_model, generate_embeddings

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks = generate_embeddings(chunks, model)

    client = get_qdrant_client()
    reset_collection(client)
    store_embeddings(client, chunks)
    get_collection_stats(client)

    query = "Qu'est-ce que le codage de Huffman ?"
    query_embedding = model.encode([query])[0].tolist()
    results = search(client, query_embedding, top_k=3)

    print(f"\nQuery: {query}")
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} (score: {result['score']:.4f}) ---")
        print(result["text"][:200])