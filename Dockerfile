FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY src/ ./src/
COPY guardrails/ ./guardrails/
COPY scripts/partD_rag_guardrails.py ./scripts/partD_rag_guardrails.py
COPY models/ ./models/
COPY chroma_store/ ./chroma_store/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
