import sys
import os
sys.path.insert(0, "..")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import time
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="AgentForge API",
    description="Multi-agent LLM platform — RAG + LangGraph + Mistral",
    version="1.0.0"
)

class AskRequest(BaseModel):
    query: str
    use_case: Optional[str] = "general"
    top_k: Optional[int] = 3

class AskResponse(BaseModel):
    query: str
    answer: str
    use_case: str
    sources: list
    score: float
    verdict: str
    approved: bool
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    version: str
    use_cases: list

@app.get("/health", response_model=HealthResponse)
def health():
    """
    Health check endpoint.
    """
    return {
        "status": "ok",
        "version": "1.0.0",
        "use_cases": ["general", "juridique", "finance", "technique"]
    }

@app.get("/info")
def info():
    """
    System information endpoint.
    """
    return {
        "name": "AgentForge",
        "description": "Multi-agent LLM platform with RAG, LangGraph orchestration and Mistral fine-tuning",
        "agents": ["Reader", "Analyst", "Critic"],
        "models": {
            "embedding": "paraphrase-multilingual-MiniLM-L12-v2",
            "generation": "mistral-small-latest",
            "fine_tuned": "Walid692/agentforge-mistral-7b-qlora"
        },
        "use_cases": ["general", "juridique", "finance", "technique"],
        "rag_metrics": {
            "faithfulness": 1.0,
            "answer_relevancy": 1.0
        }
    }

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Ask a question to the multi-agent system.
    Runs Reader -> Analyst -> Critic pipeline.
    """
    #from use_cases import get_system_prompt
    #from pipeline_wrapper import run_pipeline
    from api.use_cases import get_system_prompt
    from api.pipeline_wrapper import run_pipeline
    start = time.time()

    system_prompt = get_system_prompt(request.use_case)

    try:
        result = run_pipeline(
            query=request.query,
            use_case=request.use_case,
            system_prompt=system_prompt,
            top_k=request.top_k
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = (time.time() - start) * 1000

    return {
        "query": request.query,
        "answer": result.get("answer", ""),
        "use_case": request.use_case,
        "sources": result.get("sources", []),
        "score": result.get("score", 0.0),
        "verdict": result.get("verdict", ""),
        "approved": result.get("approved", False),
        "latency_ms": round(latency, 2)
    }

@app.post("/ask/juridique")
def ask_juridique(request: AskRequest):
    """
    Legal document analysis use case.
    """
    request.use_case = "juridique"
    return ask(request)

@app.post("/ask/finance")
def ask_finance(request: AskRequest):
    """
    Financial document analysis use case.
    """
    request.use_case = "finance"
    return ask(request)

@app.post("/ask/technique")
def ask_technique(request: AskRequest):
    """
    Technical documentation analysis use case.
    """
    request.use_case = "technique"
    return ask(request)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)