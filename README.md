# Private Local LLM Knowledge Assistant (RAG) with Access Control

An assistant that answers questions from internal documents with a local LLM,
cites its sources down to the page, and only uses documents the user is
allowed to see. Documents and questions in English and French (a French
question can find an English passage, and the other way round).

> Work in progress. The full README (architecture, setup, results) comes in Phase 7.

## Quick start (development, Windows + NVIDIA GPU)

```powershell
uv sync                        # Linux CPU server: uv sync --no-default-groups --group cpu
Copy-Item .env.example .env    # then set RAG_JWT_SECRET and RAG_SEED_PASSWORD in .env
docker compose up -d qdrant
uv run python scripts/check_env.py
uv run python -m app.download  # documents listed in data/manifest.yaml -> data/raw/
uv run python -m app.ingest    # index them into Qdrant
uv run python -m app.ask "Que faire en cas de harcèlement ?" --groups hr   # answer with citations
uv run python -m app.seed      # demo users: hr.officer, hr.manager, procurement.officer, security.officer, admin
uv run python -m app.api       # API on http://127.0.0.1:8100 (interactive docs: /docs)
uv run pytest
```

The web app, Folio (React; needs Node.js 22.12 or newer), in a second terminal while the API runs:

```powershell
npm --prefix frontend install
npm --prefix frontend run dev  # http://127.0.0.1:5173 (forwards /api to the API on port 8100)
npm --prefix frontend test
```

## Everything in Docker

With Ollama running on this machine and `.env` filled in:

```powershell
docker compose --profile gpu up -d --build    # without an NVIDIA GPU: --profile cpu
docker compose ps                             # wait for "healthy", then open http://127.0.0.1:8090
```

Linux server, CPU-only notes, Ollama in a container: [docs/deployment.md](docs/deployment.md).
