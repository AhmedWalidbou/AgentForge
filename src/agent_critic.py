import os
import re
from mistralai import Mistral
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()


class AgentCritic:
    """
    Agent Critic — evaluates and validates the analyst's answer.
    Uses LLM-as-Judge to score quality and detect issues.
    """

    def __init__(self):
        self.name = "AgentCritic"
        api_key = os.getenv("MISTRAL_API_KEY")
        self.client = Mistral(api_key=api_key)

    def _parse_score(self, text: str) -> float:
        """
        Robust parser for score extraction.
        """
        matches = re.findall(r'\b(0\.\d+|1\.0+|0|1)\b', text)
        if not matches:
            return 0.5
        return min(max(float(matches[0]), 0.0), 1.0)

    def critique(self, query: str, answer: str, chunks: List[dict]) -> dict:
        """
        Evaluate the quality of the analyst's answer.
        Returns score, verdict and feedback.
        """
        print(f"\n[{self.name}] Evaluating answer quality...")

        context = "\n".join([c["text"] for c in chunks])

        prompt = f"""Evaluate the quality of this answer based on the question and context.
Return a JSON with exactly this format:
{{
  "score": <number between 0.0 and 1.0>,
  "verdict": "<good|acceptable|poor>",
  "feedback": "<one sentence feedback>"
}}

Question: {query}
Context: {context[:500]}
Answer: {answer}

JSON:"""

        response = self.client.chat.complete(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": prompt}]
        )

        raw = response.choices[0].message.content.strip()

        try:
            import json
            json_match = re.search(r'\{.*\}', raw, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("score", 0.5))
                verdict = result.get("verdict", "acceptable")
                feedback = result.get("feedback", "No feedback.")
            else:
                raise ValueError("No JSON found")
        except Exception:
            score = self._parse_score(raw)
            verdict = "acceptable" if score >= 0.5 else "poor"
            feedback = "Could not parse structured feedback."

        print(f"[{self.name}] Score: {score:.4f} | Verdict: {verdict}")

        return {
            "score": round(score, 4),
            "verdict": verdict,
            "feedback": feedback,
            "approved": score >= 0.7
        }