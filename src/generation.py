import os
from mistralai import Mistral
from typing import List
from dotenv import load_dotenv

load_dotenv()


def get_mistral_client() -> Mistral:
    """
    Initialize Mistral client using API key from .env
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not found in .env file")
    return Mistral(api_key=api_key)


def generate_answer(query: str, context_chunks: List[dict]) -> str:
    """
    Generate an answer using Mistral based on retrieved chunks.
    """
    client = get_mistral_client()

    context = "\n\n".join([
        f"Source: {chunk['filename']} (score: {chunk['score']:.4f})\n{chunk['text']}"
        for chunk in context_chunks
    ])

    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the context provided.
If the answer is not in the context, say "I cannot find this information in the documents."

Context:
{context}

Question: {query}

Answer:"""

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    try:
        from ingestion import load_all_pdfs
        from chunking import chunk_documents
        from embeddings import load_embedding_model, generate_embeddings
        from vector_store import get_qdrant_client, create_collection, store_embeddings, search

        documents = load_all_pdfs("../data")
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