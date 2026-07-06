# AgentForge

Production-grade multi-agent LLM platform with RAG, LangGraph orchestration, QLoRA fine-tuning and sectorial API deployment.

---

## Overview

AgentForge is a complete end-to-end LLM system built across 4 progressive modules. It combines retrieval-augmented generation, multi-agent orchestration with LangGraph, and a fine-tuned Mistral 7B model, exposed through a production FastAPI with 3 domain-specific use cases.

---

## Architecture
PDF Documents
|
v
[Module 1] RAG Engine
Semantic chunking -> Multilingual embeddings -> Qdrant vector store -> Scored retrieval
|
v
[Module 2] Multi-Agent Layer (LangGraph)
AgentReader  ->  AgentAnalyst  ->  AgentCritic
|                                  |
Document retrieval            LLM-as-Judge scoring

confidence scoring          + auto-retry if score < 0.7
|
v
[Module 3] Fine-tuned LLM
Mistral-7B-Instruct + QLoRA (4-bit) -> Walid692/agentforge-mistral-7b-qlora
|
v
[Module 4] FastAPI Production Layer
/ask/juridique  ->  Legal document analysis
/ask/finance    ->  Financial report analysis
/ask/technique  ->  Technical documentation Q&A
Adaptive RAG: strict_rag / hybrid_rag / knowledge_fallback
Docker containerization

---

## Modules

| Module | Description | Stack |
|--------|-------------|-------|
| 1 - RAG Engine | PDF ingestion, adaptive chunking, multilingual embeddings, Qdrant persistent storage, scored retrieval | sentence-transformers, Qdrant, pypdf |
| 2 - Agent Layer | LangGraph state graph, 4 specialized agents, LLM-as-Judge auto-evaluation, persistent memory | LangGraph, LangChain, Mistral AI |
| 3 - Fine-tuning | QLoRA fine-tuning on Mistral 7B, PEFT adapters, published on HuggingFace Hub | QLoRA, PEFT, HuggingFace, Google Colab T4 |
| 4 - Product Layer | FastAPI REST API, 3 sectorial use cases, adaptive RAG strategy, Docker deployment | FastAPI, Docker, uvicorn |

---

## Results

| Metric | Value |
|--------|-------|
| Agent Critic score | 0.95 / 1.0 |
| Verdict | good |
| Approved | true |
| Retrieval latency | ~275 ms |
| Generation latency | ~3.7 s |

---

## Fine-tuned Model

- Published: Walid692/agentforge-mistral-7b-qlora
- Base model: mistralai/Mistral-7B-Instruct-v0.2
- Method: QLoRA (4-bit quantization + LoRA rank 8, alpha 16)
- Target modules: q_proj, v_proj
- Training: 3 epochs on Google Colab T4
- Eval loss: 1.4584

---

## Adaptive RAG Strategy

| Strategy | Trigger | Behavior |
|----------|---------|----------|
| strict_rag | score >= 0.6 | Answer strictly from retrieved context, cite sources |
| hybrid_rag | score >= 0.35 | Context-first, complement with general knowledge |
| knowledge_fallback | score < 0.35 | General knowledge with context as semantic hint |

---

## Setup

git clone https://github.com/AhmedWalidbou/AgentForge
cd AgentForge
conda create -n agentforge python=3.11 -y
conda activate agentforge
pip install -r requirements.txt

Create a .env file:

MISTRAL_API_KEY=your_mistral_api_key
HF_TOKEN=your_huggingface_token

Place PDF documents in data/ folder then run:

uvicorn api.main:app --reload --port 8001

---

## Docker

docker build -f api/Dockerfile -t agentforge-api .
docker run -p 8001:8001 --env-file .env agentforge-api

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.11 |
| LLM | Mistral AI (mistral-small-latest) |
| Fine-tuning | QLoRA, PEFT, HuggingFace Trainer |
| Agents | LangGraph, LangChain |
| Embeddings | sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2) |
| Vector Store | Qdrant (persistent local storage) |
| API | FastAPI, uvicorn |
| Containerization | Docker |
| Experiment Tracking | MLflow |
| Evaluation | LLM-as-Judge (RAGAS-style) |

---

## Author

Ahmed Walid BOUANZOUL — AI Engineer

- GitHub: https://github.com/AhmedWalidbou
- HuggingFace: https://huggingface.co/Walid692
- LinkedIn: https://linkedin.com/in/ahmed-walid-bouanzoul-25648328b