from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typing import List
import uuid


COLLECTION_NAME = "agentforge"
VECTOR_SIZE = 384


def get_qdrant_client() -> QdrantClient:
    """
    Initialize Qdrant client (local in-memory).
    """
    client = QdrantClient(":memory:")
    return client


def create_collection(client: QdrantClient) -> None:
    """
    Create a Qdrant collection for storing embeddings.
    """
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )
    print(f"Collection created: {COLLECTION_NAME}")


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


def search(client: QdrantClient, query_embedding: List[float], top_k: int = 3) -> List[dict]:
    """
    Search for the most similar chunks.
    """
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )

    return [
        {
            "text": hit.payload["text"],
            "filename": hit.payload["filename"],
            "score": hit.score
        }
        for hit in results.points
    ]


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents
    from embeddings import load_embedding_model, generate_embeddings

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks = generate_embeddings(chunks, model)

    client = get_qdrant_client()
    create_collection(client)
    store_embeddings(client, chunks)

    query = "Qu'est-ce que le codage de Huffman ?"
    query_embedding = model.encode([query])[0].tolist()

    results = search(client, query_embedding, top_k=3)

    print(f"\nQuery: {query}")
    print(f"\nTop 3 results:")
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} (score: {result['score']:.4f}) ---")
        print(result["text"][:200])