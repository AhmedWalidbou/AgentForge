# 🤖 AgentForge

**A multi-agent RAG system that answers questions on your PDFs, then judges its own answers.**

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

Three agents share the work: one retrieves, one answers, one reviews. If the review scores the answer below 0.7, the graph sends it back for a second attempt.

## Architecture

```mermaid
flowchart LR
    PDF[PDF files] --> IDX[Chunking + embeddings] --> QD[(Qdrant)]
    Q[Question] --> R[Reader<br/>retrieves chunks]
    QD --> R
    R --> A[Analyst<br/>writes the answer]
    A --> C{Critic<br/>LLM-as-Judge}
    C -- score below 0.7, once --> A
    C -- approved --> OUT[Answer, sources, score]
```

## Key design choices

- **The answer strategy follows retrieval confidence.** The average similarity score selects one of three prompts:

  | Average score | Strategy | Behaviour |
  |---|---|---|
  | 0.60 or more | `strict_rag` | Answers only from the documents, with sources |
  | 0.35 to 0.60 | `hybrid_rag` | Documents first, completed by general knowledge |
  | below 0.35 | `knowledge_fallback` | General knowledge, documents as a hint |

- **Bounded self-correction.** The retry happens at most once, so a harsh critic cannot create an endless loop.
- **Multilingual by default.** Embeddings use `paraphrase-multilingual-MiniLM-L12-v2`, and answers follow the language of the question (French or English).
- **Everything local except the LLM.** Embeddings and Qdrant run on the machine; generation and review call `mistral-small-latest`.

## Quick start

```bash
git clone https://github.com/AhmedWalidbou/AgentForge.git
cd AgentForge
conda create -n agentforge python=3.11 -y
conda activate agentforge
pip install -r requirements.txt
```

Create a `.env` file with `MISTRAL_API_KEY=your_key_here`, put your PDFs in `data/`, then start the API:

```bash
uvicorn api.main:app --port 8001
```

```bash
curl -X POST http://localhost:8001/ask -H "Content-Type: application/json" -d "{\"query\": \"What is Huffman coding?\"}"
```

With Docker:

```bash
docker build -f api/Dockerfile -t agentforge-api .
docker run -p 8001:8001 --env-file .env agentforge-api
```

| Endpoint | Purpose |
|---|---|
| `POST /ask` | Ask a question |
| `POST /ask/juridique`, `/ask/finance`, `/ask/technique` | Same pipeline, labelled by domain |
| `GET /info` | Models and agents in use |
| `GET /health` | Health check |

## Fine-tuning

`module3_qlora/` contains a separate QLoRA experiment on Mistral 7B.

| | |
|---|---|
| Base model | `Mistral-7B-Instruct-v0.2`, 4-bit |
| LoRA | rank 8, alpha 16, on `q_proj` and `v_proj` |
| Data | 500 conversations from `ultrachat_200k`, 90/10 split |
| Training | 3 epochs on a free Colab T4 |
| Eval loss | 1.4584 |
| Published model | [`Walid692/agentforge-mistral-7b-qlora`](https://huggingface.co/Walid692/agentforge-mistral-7b-qlora) |

The API does not use this model: it was built to learn the full training and publishing workflow.

## Project layout

| Path | Content |
|---|---|
| `src/agent_*.py` | The three agents and the LangGraph workflow |
| `src/ingestion.py`, `chunking.py`, `embeddings.py`, `vector_store.py`, `retrieval.py` | RAG pipeline |
| `src/generation.py` | Adaptive prompting |
| `api/` | FastAPI application and Dockerfile |
| `module3_qlora/` | Fine-tuning scripts and notebook |

## Known limits

- **Not benchmarked.** The critic gave 0.95 to a sample answer, but an LLM's opinion of one answer is not an evaluation. There is no comparison with human judgement yet.
- **Domain prompts are written but not connected.** `api/use_cases.py` defines legal, finance and technical prompts that the graph does not use yet, so every endpoint behaves the same.
- **The retry is blind.** The analyst does not receive the critic's feedback.
- **No tests and no authentication.**

## Next steps

1. Pass the domain prompt and the critic's feedback to the analyst.
2. Build a question set with reference answers, and measure retrieval and answers separately.
3. Add unit tests with a fake LLM, then CI.
