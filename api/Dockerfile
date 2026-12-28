FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --timeout 300 \
    fastapi \
    uvicorn \
    python-dotenv \
    qdrant-client \
    pypdf \
    "mistralai>=1.0,<2.0"

RUN pip install --no-cache-dir --timeout 300 \
    torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --timeout 300 \
    sentence-transformers \
    langchain \
    langgraph

COPY src/ ./src/
COPY api/ ./api/
COPY data/ ./data/

ENV PYTHONPATH=/app

EXPOSE 8001

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001"]