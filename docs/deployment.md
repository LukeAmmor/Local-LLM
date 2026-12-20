# Running everything with Docker Compose

Four containers: Qdrant, the backend (FastAPI + bge-m3 + the reranker), the
web app (static files served by nginx) and, optionally, Ollama. Files:
`docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile`,
`frontend/nginx.conf`.

```mermaid
flowchart LR
    browser["Browser"] -->|"127.0.0.1:8090"| nginx
    subgraph docker["Docker network"]
        nginx["frontend<br/>nginx: the page + forwards /api"] -->|"/api"| backend["backend-gpu or backend-cpu<br/>FastAPI, bge-m3, reranker"]
        backend --> qdrant[("qdrant")]
        backend -.->|"profile ollama"| ollama2["ollama"]
    end
    backend -->|"default"| ollama["Ollama on the host"]
    backend --- data[/"./data: documents, SQLite"/]
```

| Command | What runs |
|---|---|
| `docker compose up -d qdrant` | only Qdrant (development: the API and the web app run outside Docker) |
| `docker compose --profile gpu up -d` | Qdrant, backend with the NVIDIA GPU, web app |
| `docker compose --profile cpu up -d` | Qdrant, backend without a GPU, web app |
| add `--profile ollama` | Ollama in a container too (**untested**, see below) |

## On the development machine (GPU)

Ollama runs on Windows as usual, with `qwen3:8b` pulled and `.env` filled in
(README). Stop the native API first (`python -m app.api`): both would use
the same database and the same 8 GB of GPU memory.

```powershell
docker compose --profile gpu build    # about 10 minutes the first time
docker compose --profile gpu up -d
docker compose ps                     # wait for "healthy" (about 20 s; the first start downloads 4.3 GB of models)
# web app: http://127.0.0.1:8090
docker compose logs -f backend-gpu
docker compose --profile gpu down     # stop; documents, users, index and models are kept
```

The containers use the same `data/` folder and the same Qdrant volume as the
native app: same documents, users, chats and audit log, nothing to index
again. After a change in the code: `docker compose --profile gpu up -d
--build`.

## Settings read by Compose

All optional, in `.env` (which also gives the backend its `RAG_...` settings):

| Variable | Default | Use |
|---|---|---|
| `COMPOSE_PROFILES` | none | `cpu` or `gpu` (or `cpu,ollama`): then a plain `docker compose up -d` is enough |
| `FOLIO_PORT` | 8090 | port of the web app on this machine |
| `VITE_DEMO_USERS` | empty | usernames of the "Sign in all" box (copy the line of `frontend/.env.development`); rebuild the frontend after a change |
| `DOCKER_OLLAMA_URL` | `http://host.docker.internal:11434` | `http://ollama:11434` with the profile `ollama` |
| `HOST_UID`, `HOST_GID` | 1000 | Linux: your user and group numbers (`id -u`, `id -g`), so that the container can write in `data/` |

The URLs, the API address and, for `backend-cpu`, the devices and the search
mode are fixed in `docker-compose.yml`, where they win over `.env`.

## On a Linux server without a GPU

```bash
git clone https://github.com/LukeAmmor/Local-LLM.git && cd Local-LLM
cp .env.example .env
# in .env: RAG_JWT_SECRET, RAG_SEED_PASSWORD, HOST_UID, HOST_GID, and
#   COMPOSE_PROFILES=cpu,ollama
#   DOCKER_OLLAMA_URL=http://ollama:11434
docker compose build
docker compose up -d qdrant ollama
docker compose exec ollama ollama pull qwen3:8b              # 5.2 GB, once

docker compose run --rm backend-cpu python -m app.download   # the documents of data/manifest.yaml
docker compose run --rm backend-cpu python -m app.ingest     # 789 passages: count 15 to 25 minutes
docker compose run --rm backend-cpu python -m app.seed       # the demo users
docker compose up -d
```

- Four indexed documents are marked `manual_download: true`: their sites
  refuse scripts. Copy them into `data/raw/` by hand, or copy the whole
  `data/raw/` folder from the development machine.
- **The web app stays on 127.0.0.1**: there is no HTTPS here, and the login
  sends a password. From your computer: `ssh -L 8090:127.0.0.1:8090
  user@server`, then http://127.0.0.1:8090. To open it to other people, put
  a web server with HTTPS in front.
- **Ollama on the server itself** instead of the profile: on Linux it
  listens on 127.0.0.1 only, which containers cannot reach. It would need
  `OLLAMA_HOST=0.0.0.0` and a firewall rule, because Ollama has no password.
  The container is simpler: it publishes no port at all.
- **ARM servers** (frequent in the free tiers of cloud providers): every
  Python and npm package of the lock files and every base image exists for
  ARM. Build the images on the server itself.
- **Size**: plan 16 GB of RAM (about 6 GB for the LLM, 3 GB for bge-m3 and
  Python, the rest for Qdrant and the system) and 15 GB of disk. These are
  estimates.

## What a CPU-only server changes

Measured on the development machine (Ryzen 7 5700X, 8 cores):

| Step of a question | GPU | CPU only |
|---|---|---|
| Embed the question (bge-m3) | not used | 0.3 s |
| Rerank 30 passages | 0.7 to 1.0 s | **50 to 54 s** (Phase 0) |
| LLM reads a 1,771-token prompt | 0.7 s | **46 s** (64 s with 4 threads) |
| LLM writes a 50-token answer | 0.8 s | 8 s (6 tokens/s) |

Two models are too slow, not one:

- **The reranker is switched off** by `backend-cpu`, which also uses dense
  search instead of hybrid: without a reranker, dense alone is the better
  mode (MRR 0.896 against 0.838). On the Phase 5 test set this
  configuration loses little: 0 of 53 answerable questions refused, 20 of
  24 unanswerable ones refused, 98% of the answers cite a relevant passage,
  the same as or better than the app's configuration
  ([evaluation.md](evaluation.md)). What it loses is the order of the
  passages (MRR 0.896 against 0.932). The reranker is not even loaded, which
  saves 2 GB of download and memory.
- **The LLM reads the prompt for about a minute** before the first word,
  and there is no such switch for it. So a question takes about 1 minute on
  this CPU, more on a small server, and a follow-up question more again (the
  rewrite reads the chat first). Enough to show that the system runs
  without a GPU, not for daily use. Two levers, **not evaluated**: fewer
  passages (`RAG_CONTEXT_PASSAGES=3` shortens the prompt), or a smaller model
  (`RAG_LLM_MODEL`). Either one needs a new run of `app.evaluate answers`
  before being trusted.

## Choices, and why

- **Two backend services.** A Compose profile can only switch a service on,
  not change it, so "GPU or not" is two services that share one YAML block.
  They have the same container name on purpose: Docker refuses to start the
  second one, and two backends never write to the same database.
- **One published address.** Only nginx (8090) and Qdrant (6333, 6334, for
  the native tools) are reachable, from this machine only. The backend
  publishes no port: the browser reaches it through nginx under `/api`, so
  the page and the API share one origin and no CORS setup is needed.
- **nginx must not buffer the answer.** By default it collects an answer
  before passing it on; with `proxy_buffering off` each word arrives as the
  LLM writes it (checked: 45 pieces of one answer at 45 different times).
- **Nothing private in the images.** `.dockerignore` refuses everything but
  the code and the lock file: `.env`, the documents and the models are given
  to the containers when they start.
- **The backend does not run as root.**
- **"healthy" means ready**: the check is `/api/health`, which answers only
  when the models are loaded, and reports an error if Qdrant or the LLM is
  missing.

## What was tested (2026-12-12, Windows 11, Docker Desktop 29.9)

| | Result |
|---|---|
| Image sizes | backend 2.4 GB (cpu), 10 GB (gpu: the CUDA libraries); web app 0.1 GB |
| Start with the models already downloaded | healthy after 21 s |
| `gpu`, 11 questions | median 3.1 s (the native app: 3.0 s), 7.7 of 8.15 GB of GPU memory used |
| `cpu`, backend on the CPU, LLM still on the host's GPU | 1.3 to 2.2 s per question |
| Through nginx, both profiles | login, streaming, follow-up rewrite, page images |
| Access control through nginx | procurement asking an HR question: "I don't know"; the HR page image: 404; the audit log as an employee: 403 |
| A client that leaves in the middle of an answer | the next question still works |
| Second backend while one runs | refused by Docker |
| Download, ingest, seed inside the container | work; nothing is indexed twice |
| **Profile `ollama`** | **not tested**: only the syntax of the file was checked |
| **A Linux server, ARM** | **not tested** |

## Problems you may meet

- *"The container name local-llm-rag-backend is already in use"*: the other
  backend exists. `docker compose --profile cpu --profile gpu down`, then
  start the one you want.
- *The web app says "HTTP 502"*: the backend is still loading its models
  (`docker compose ps`), or it stopped (`docker compose logs backend-gpu`).
- *The backend is "unhealthy"*: Ollama is not running, or `qwen3:8b` is not
  pulled (`http://127.0.0.1:8090/api/health` says which one is missing).
- *"permission denied" in `data/` on Linux*: set `HOST_UID` and `HOST_GID`.
- *The answers are slow with `gpu`*: the GPU memory is full and Windows uses
  the RAM instead (docs/vram-budget.md). Close the other programs that use
  the GPU.

## Likely jury questions

**Does it run without a GPU?** Yes: the `cpu` profile switches the reranker
off and uses dense search, the best measured mode without a reranker (0 of 53
answerable questions refused, 98% of the answers cite a relevant passage).
But a question takes about a minute on an 8-core CPU, because the LLM reads
its 1,800-token prompt at about 39 tokens per second. Enough to show that
it runs, not for daily use.

**Why is Ollama not in a container by default?** On the development machine it
already runs natively with the GPU and the settings all measurements were made
with; the containers reach it at `host.docker.internal`. The `ollama` profile
is for a Linux server, and it is not tested.

**Why does the backend publish no port?** The browser only needs nginx, which
forwards `/api` inside the Docker network. Fewer open ports, one origin, no
CORS.

**How are the secrets kept out of the images?** `.dockerignore` lets in only
the code and the lock file; `.env` is read by Compose when the container
starts (`env_file`), never copied into an image.

**Why Docker Compose and not Kubernetes?** One machine, one GPU, four
services: Compose describes them in one file. Kubernetes would add a cluster
to run for nothing measurable here.

**What was not tested?** The `ollama` profile, a real Linux server, and ARM.
The table above says what was.

**How is a new version deployed?** `docker compose --profile gpu up -d
--build`: only the code layer is rebuilt (seconds) unless the lock file
changed. The data (`./data`, mounted), the index and the downloaded models
(volumes) live outside the images and are kept.
