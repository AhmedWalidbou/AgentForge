from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
import json
import os


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_FILE = "data/embeddings_cache.json"


def load_embedding_model() -> SentenceTransformer:
    """
    Load the sentence transformer model.
    """
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded successfully")
    return model


def save_embeddings_cache(chunks: List[dict]) -> None:
    """
    Save embeddings to JSON cache file.
    Avoids recomputing embeddings on next run.
    """
    cache = [
        {
            "chunk_id": chunk["chunk_id"],
            "filename": chunk["filename"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "chunk_size": chunk.get("chunk_size", len(chunk["text"])),
            "embedding": chunk["embedding"]
        }
        for chunk in chunks
    ]
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    print(f"Embeddings cache saved: {CACHE_FILE}")


def load_embeddings_cache() -> List[dict]:
    """
    Load embeddings from JSON cache file if it exists.
    Returns empty list if cache does not exist.
    """
    if not os.path.exists(CACHE_FILE):
        return []
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)
    print(f"Embeddings loaded from cache: {len(cache)} chunks")
    return cache


def generate_embeddings(chunks: List[dict], model: SentenceTransformer, use_cache: bool = True) -> List[dict]:
    """
    Generate normalized embeddings for each chunk.
    Uses cache if available to avoid recomputation.
    Adds 'embedding' key to each chunk dict.
    """
    if use_cache:
        cached = load_embeddings_cache()
        if cached:
            return cached

    texts = [chunk["text"] for chunk in chunks]
    print(f"Generating embeddings for {len(texts)} chunks...")

    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    norms = np.linalg.norm(embeddings, axis=1)
    print(f"Embedding stats:")
    print(f"  Min norm : {norms.min():.4f}")
    print(f"  Max norm : {norms.max():.4f}")
    print(f"  Avg norm : {norms.mean():.4f}")

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i].tolist()

    save_embeddings_cache(chunks)

    print(f"Done: {len(chunks)} embeddings generated")
    return chunks


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks_with_embeddings = generate_embeddings(chunks, model)

    first = chunks_with_embeddings[0]
    print(f"\nChunk    : {first['text'][:100]}...")
    print(f"Embedding: {len(first['embedding'])} dimensions")
    print(f"Preview  : {first['embedding'][:5]}")