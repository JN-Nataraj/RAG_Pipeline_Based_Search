# Build context is the repo root (not api/), so this image can COPY both
# src/ and the PDFs under data/research_papers/. On Render: set
# "Dockerfile Path" = api/Dockerfile and "Docker Build Context Directory" = .

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY api/ api/
COPY data/research_papers/ data/research_papers/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# Render injects $PORT at runtime; default to 8000 for local `docker run`.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
