import os
import json
import re
from mistralai import Mistral
from typing import List
from dotenv import load_dotenv

load_dotenv()

EVAL_RESULTS_FILE = "data/ragas_results.json"


def get_mistral_client() -> Mistral:
    api_key = os.getenv("MISTRAL_API_KEY")
    return Mistral(api_key=api_key)


def parse_score(text: str) -> float:
    """
    Robust parser for score extraction.
    Handles: "0.85", "Score: 0.85", "0.85\n", "The score is 0.85"
    Raises ValueError if no valid score found.
    """
    text = text.strip()

    matches = re.findall(r'\b(0\.\d+|1\.0+|0|1)\b', text)

    if not matches:
        raise ValueError(f"No valid score found in: '{text}'")

    score = float(matches[0])
    return min(max(score, 0.0), 1.0)


def evaluate_faithfulness(question: str, answer: str, contexts: List[str]) -> float:
    """
    Measure if the answer is grounded in the context.
    Score: 0.0 to 1.0
    """
    client = get_mistral_client()
    context_text = "\n".join(contexts)

    prompt = f"""Given the following context and answer, rate how faithful the answer is to the context.
Return ONLY a number between 0.0 and 1.0.
1.0 = answer is completely based on context
0.0 = answer contains information not in context

Context: {context_text}
Answer: {answer}

Score (only the number):"""

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.choices[0].message.content
    print(f"  Raw faithfulness: '{raw[:50]}'")
    try:
        score = parse_score(raw)
        return score
    except ValueError as e:
        print(f"  Warning: could not parse faithfulness score: {e}")
        print(f"  Raw response: '{raw}'")
        return 0.0


def evaluate_relevancy(question: str, answer: str) -> float:
    """
    Measure if the answer is relevant to the question.
    Score: 0.0 to 1.0
    """
    client = get_mistral_client()

    prompt = f"""Given the following question and answer, rate how relevant the answer is to the question.
Return ONLY a number between 0.0 and 1.0.
1.0 = answer directly and completely answers the question
0.0 = answer is completely irrelevant to the question

Question: {question}
Answer: {answer}

Score (only the number):"""

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.choices[0].message.content
    try:
        score = parse_score(raw)
        return score
    except ValueError as e:
        print(f"  Warning: could not parse relevancy score: {e}")
        print(f"  Raw response: '{raw}'")
        return 0.0


def run_evaluation(questions: List[str], answers: List[str], contexts: List[List[str]]) -> dict:
    """
    Run manual RAGAS-style evaluation.
    Measures faithfulness and answer relevancy.
    """
    print("\nRunning evaluation...")

    faithfulness_scores = []
    relevancy_scores = []

    for i, (question, answer, context) in enumerate(zip(questions, answers, contexts)):
        print(f"\nEvaluating question {i+1}/{len(questions)}...")

        f_score = evaluate_faithfulness(question, answer, context)
        r_score = evaluate_relevancy(question, answer)

        faithfulness_scores.append(f_score)
        relevancy_scores.append(r_score)

        print(f"  Faithfulness     : {f_score:.4f}")
        print(f"  Answer Relevancy : {r_score:.4f}")

    scores = {
        "faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 4),
        "answer_relevancy": round(sum(relevancy_scores) / len(relevancy_scores), 4),
        "num_questions": len(questions)
    }

    print(f"\nFinal RAGAS-style scores:")
    print(f"  Faithfulness     : {scores['faithfulness']}")
    print(f"  Answer Relevancy : {scores['answer_relevancy']}")

    with open(EVAL_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(f"\nResults saved: {EVAL_RESULTS_FILE}")

    return scores


if __name__ == "__main__":
    from ingestion import load_all_pdfs
    from chunking import chunk_documents
    from embeddings import load_embedding_model, generate_embeddings
    from vector_store import get_qdrant_client, reset_collection, store_embeddings
    from retrieval import retrieve
    from generation import generate_answer

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    model = load_embedding_model()
    chunks = generate_embeddings(chunks, model)

    client = get_qdrant_client()
    reset_collection(client)
    store_embeddings(client, chunks)

    questions = [
        "Qu'est-ce que le codage de Huffman ?",
        "Comment fonctionne le code de Hamming ?",
    ]

    answers = []
    contexts = []

    for question in questions:
        results = retrieve(question, model, client)
        answer = generate_answer(question, results)
        answers.append(answer)
        contexts.append([r["text"] for r in results])

    scores = run_evaluation(questions, answers, contexts)
    print(f"\nFinal scores: {scores}")