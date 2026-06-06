from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model() -> SentenceTransformer:
    """
    Load the sentence transformer model.
    """
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded successfully")
    return model


def generate_embeddings(chunks: List[dict], model: SentenceTransformer) -> List[dict]:
    """
    Generate embeddings for each chunk.
    Adds 'embedding' key to each chunk dict.
    """
    texts = [chunk["text"] for chunk in chunks]

    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i].tolist()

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