import os
import time
import json
from mistralai import Mistral
from typing import List
from dotenv import load_dotenv

load_dotenv()

HISTORY_FILE = "data/qa_history.json"


def get_mistral_client() -> Mistral:
    """
    Initialize Mistral client using API key from .env
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not found in .env file")
    return Mistral(api_key=api_key)


def save_qa_history(query: str, answer: str, sources: List[dict], elapsed_ms: float) -> None:
    """
    Save question and answer to history file.
    """
    history = []

    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)

    history.append({
        "query": query,
        "answer": answer,
        "sources": [s["filename"] for s in sources],
        "elapsed_ms": round(elapsed_ms, 2)
    })

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def generate_answer(query: str, context_chunks: List[dict]) -> str:
    """
    Generate an answer using Mistral based on retrieved chunks.
    Forces response in French.
    Measures generation time and saves to history.
    """
    client = get_mistral_client()

    context = "\n\n".join([
        f"Source: {chunk['filename']} (score: {chunk['score']:.4f})\n{chunk['text']}"
        for chunk in context_chunks
    ])

    prompt = f"""You are an expert assistant. Answer the question based ONLY on the context provided.
Always answer in the same language as the question.
If the answer is not in the context, answer in the question's language: "I cannot find this information in the documents."
    
Contexte :
{context}

Question : {query}

Réponse en français :"""

    start_time = time.time()

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    elapsed = (time.time() - start_time) * 1000
    answer = response.choices[0].message.content

    print(f"Generation time : {elapsed:.2f} ms")
    save_qa_history(query, answer, context_chunks, elapsed)

    return answer


if __name__ == "__main__":
    try:
        from ingestion import load_all_pdfs
        from chunking import chunk_documents
        from embeddings import load_embedding_model, generate_embeddings
        from vector_store import get_qdrant_client, create_collection, store_embeddings, search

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

        print(f"Query: {query}")
        print(f"\nGenerating answer with Mistral...")
        answer = generate_answer(query, results)
        print(f"\nAnswer:\n{answer}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()