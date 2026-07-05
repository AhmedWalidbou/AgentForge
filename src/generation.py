import os
import time
import json
from mistralai import Mistral
from typing import List
from dotenv import load_dotenv

load_dotenv()

HISTORY_FILE = "data/qa_history.json"
MAX_HISTORY = 1000


def get_mistral_client() -> Mistral:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not found in .env file")
    return Mistral(api_key=api_key)


def save_qa_history(query: str, answer: str, sources: List[dict], elapsed_ms: float, strategy: str) -> None:
    history = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)

    history.append({
        "query": query,
        "answer": answer,
        "sources": [s["filename"] for s in sources],
        "elapsed_ms": round(elapsed_ms, 2),
        "strategy": strategy
    })

    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def build_context(chunks: List[dict]) -> str:
    """
    Build a rich context string from retrieved chunks.
    Deduplicates content and formats clearly.
    """
    seen = set()
    parts = []
    for i, chunk in enumerate(chunks):
        text = chunk["text"].strip()
        if text in seen:
            continue
        seen.add(text)
        parts.append(
            f"[Source {i+1}] {chunk['filename']} (relevance: {chunk['score']:.2f})\n{text}"
        )
    return "\n\n---\n\n".join(parts)


def detect_language(text: str) -> str:
    """
    Simple language detection based on common French words.
    Returns 'fr' or 'en'.
    """
    french_words = {"qu", "est", "ce", "que", "le", "la", "les", "un", "une",
                    "comment", "pourquoi", "quel", "quelle", "dans", "avec", "pour"}
    words = set(text.lower().split())
    overlap = words & french_words
    return "fr" if len(overlap) >= 2 else "en"


def build_prompt(query: str, context: str, avg_score: float, language: str) -> str:
    """
    Build an adaptive prompt based on context quality and language.
    3 strategies:
    - HIGH (score >= 0.6): strict RAG — answer only from context
    - MEDIUM (score >= 0.35): hybrid — context + knowledge
    - LOW (score < 0.35): knowledge-based with context as hint
    """
    lang_instruction = "Reponds en francais." if language == "fr" else "Answer in English."

    if avg_score >= 0.6:
        strategy = "strict_rag"
        prompt = f"""Tu es un assistant expert en analyse de documents.
{lang_instruction}
Reponds UNIQUEMENT en te basant sur le contexte fourni.
Si l information n est pas dans le contexte, dis-le clairement.
Cite les sources pertinentes dans ta reponse.

CONTEXTE:
{context}

QUESTION: {query}

REPONSE (basee sur le contexte):"""

    elif avg_score >= 0.35:
        strategy = "hybrid_rag"
        prompt = f"""Tu es un assistant expert.
{lang_instruction}
Utilise le contexte fourni en priorite. Tu peux completer avec tes connaissances si necessaire.
Indique clairement ce qui vient du contexte et ce qui vient de tes connaissances generales.

CONTEXTE (pertinence moyenne):
{context}

QUESTION: {query}

REPONSE:"""

    else:
        strategy = "knowledge_fallback"
        prompt = f"""Tu es un assistant expert.
{lang_instruction}
Le contexte disponible a une faible pertinence. Reponds avec tes connaissances en NLP et IA.
Mentionne si possible des concepts lies au contexte fourni.

CONTEXTE (faible pertinence — utilise comme indice):
{context}

QUESTION: {query}

REPONSE (connaissances generales):"""

    return prompt, strategy


def generate_answer(query: str, context_chunks: List[dict]) -> str:
    """
    Generate an answer using Mistral with adaptive RAG strategy.
    - Detects language automatically
    - Adapts prompt based on context quality score
    - Logs strategy used for analysis
    - Handles errors gracefully
    """
    client = get_mistral_client()

    avg_score = sum(c["score"] for c in context_chunks) / len(context_chunks) if context_chunks else 0
    context = build_context(context_chunks)
    language = detect_language(query)
    prompt, strategy = build_prompt(query, context, avg_score, language)

    print(f"  Strategy : {strategy} (avg_score={avg_score:.3f}, lang={language})")

    start_time = time.time()

    try:
        response = client.chat.complete(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Erreur de generation : {str(e)}"
        strategy = "error"

    elapsed = (time.time() - start_time) * 1000
    print(f"  Generation : {elapsed:.0f} ms")

    save_qa_history(query, answer, context_chunks, elapsed, strategy)

    return answer