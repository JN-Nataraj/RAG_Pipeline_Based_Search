# RAG Pipeline — Learning Project

A step-by-step Retrieval-Augmented Generation pipeline built to *understand* each
piece — ingestion, chunking, embedding, vector storage, and retrieval — before
wiring them into a chatbot UI. See `CLAUDE.md` for the project's scope and
block-by-block build order.

## Architecture

Two separately deployable pieces:

- **`api/`** — FastAPI service wrapping the pipeline in `src/` (ingestion →
  chunking → embedding → Chroma → retrieval). Exposes `POST /query` and
  `GET /health`. Embedding (OpenAI `text-embedding-3-small`) and the vector
  store (Chroma) are fixed; ingestion and chunking strategy are request
  parameters, so callers can pick any of the 2 ingestion × 6 chunking
  combinations from `src/`.
- **`app/`** — Streamlit chatbot UI. A thin HTTP client: it has no direct
  dependency on `src/`, and instead calls the FastAPI service's `/query`
  endpoint. A sidebar lets you pick the ingestion/chunking strategy per
  question.

The split exists so the two can be deployed and scaled independently: API on
Render (Docker), UI on Streamlit Community Cloud.

**Semantic chunking requires the caller's own OpenAI key.** Unlike the other
five strategies, semantic chunking embeds every sentence in the corpus to
find topic boundaries — far more OpenAI calls than any other strategy's
per-chunk embedding. The API rejects `chunking: "semantic"` requests with a
400 unless `openai_api_key` is included in the body; the Streamlit UI prompts
for it in the sidebar when that strategy is selected, and sends it only with
that request (never stored). Every other strategy still runs on the hosted
service's own key.

## Local development

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY

# terminal 1 — API
uvicorn api.main:app --reload --port 8000

# terminal 2 — UI, pointed at the local API
API_URL=http://localhost:8000 streamlit run app/Home.py
```

First query for a given ingestion/chunking combo builds and persists a Chroma
collection under `data/chroma_store/<ingestion>__<chunking>/`; later queries
for the same combo reopen it.

## Deployment

### 1. API → Render (Docker)

1. Push this repo to GitHub.
2. In the Render dashboard: **New → Web Service** → connect the repo.
3. Runtime: **Docker**.
   - **Dockerfile Path**: `api/Dockerfile`
   - **Docker Build Context Directory**: `.` (repo root — the image needs
     both `src/` and `data/research_papers/`, not just `api/`)
4. **Environment** → add `OPENAI_API_KEY` (your key; never commit it).
5. **Health Check Path**: `/health`.
6. Deploy. Note the public URL, e.g. `https://your-service.onrender.com`.

Notes:
- Render's free tier spins the service down after inactivity (cold start on
  the next request) and its disk is ephemeral — every redeploy or restart
  wipes `data/chroma_store`, so the first query per strategy combo after a
  cold start re-embeds and re-indexes from the PDFs baked into the image.
  That's expected given the lazy-build design; a paid plan with a persistent
  disk would remove the rebuild cost.
- Each embedding call costs against your OpenAI account.

### 2. UI → Streamlit Community Cloud

1. In [share.streamlit.io](https://share.streamlit.io): **New app** → select
   this repo/branch.
2. **Main file path**: `app/Home.py`.
3. Advanced settings → **Requirements file path**: `app/requirements.txt`
   (a slim `streamlit` + `requests` + `python-dotenv` — this app never
   imports `src/`, so it doesn't need the API's heavier dependencies).
4. Advanced settings → **Secrets**, paste:
   ```toml
   API_URL = "https://your-service.onrender.com"
   ```
   (mirrors `app/.streamlit/secrets.toml.example`, which is for local
   reference only — the real `secrets.toml` is gitignored.)
5. Deploy. Open the app, pick a strategy combo in the sidebar, ask a
   question.

Streamlit Community Cloud does not run Docker — it installs the requirements
file directly, which is why the UI's dependency list is kept separate and
minimal from the API's.
