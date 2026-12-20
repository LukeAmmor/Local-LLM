# Folio: a private, local LLM knowledge assistant (RAG) with access control

Folio answers questions from internal documents with a language model that
runs on the same machine. Every answer cites its sources down to the page,
and the search only uses the documents the user is allowed to read.
Documents and questions are in English and French: a French question can find
an English passage, and the other way round.

End-of-semester Deep Learning project, December 2026, by **Amine AMMOR** and
**Rim AKRACHE**.

## Demo video

**[Watch the demo (Google Drive, MP4)](https://drive.google.com/file/d/14EIhjDFW9T8fitK7Oczp_XLkhQZIUsVt/view?usp=sharing)**

The video is a silent demo: there is no voice-over. What each screen does is
explained in this README and in [docs/](docs/overview.md).

## What it does

- **Answers with citations.** An employee asks a question; the system finds
  the 5 best passages among the documents of their department, and a local
  LLM (qwen3:8b) writes a short answer that cites them as `[1]`, `[2]`.
- **Shows the source.** A citation opens the passage and, for a PDF, the page
  with the passage marked in yellow.
- **Respects access rights.** HR documents are searched only for HR users,
  and so on; public documents for everyone. Without access, the answer is "I
  don't know: the documents you have access to do not answer this question",
  which does not reveal that another department's documents would answer.
- **Says "I don't know"** when the passages do not answer, instead of
  guessing.
- **Understands follow-ups** in a chat ("And who do I send it to?"), and
  continues a full chat from a summary.
- **Keeps an audit log** of every question: who asked, what was retrieved,
  what was cited. Admins see all of it, managers their own department.
- **Runs locally.** No external API: documents, search and LLM stay on the
  machine.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Ingestion, once per document"]
        M["data/manifest.yaml<br/>documents + allowed groups"] --> P["parse + clean<br/>PyMuPDF, python-docx"]
        P --> K["chunk<br/>at most 400 tokens"] --> E1["embed<br/>bge-m3: dense + sparse"]
    end
    E1 --> Q[("Qdrant<br/>789 chunks")]
    subgraph online["A question"]
        B["Folio web app<br/>React"] -->|"/api"| A["FastAPI<br/>login, roles"]
        A --> R["rewrite a follow-up<br/>qwen3:8b"]
        R --> S["hybrid search<br/>access filter inside the query"]
        S --> RR["rerank 30, keep 5<br/>bge-reranker-v2-m3"]
        RR --> G["answer + citation check<br/>qwen3:8b in Ollama"]
        G -->|"streamed"| B
    end
    Q --- S
    A --- DB[("SQLite<br/>users, chats, audit log")]
```

A question: the API checks the login token and reads the user's groups; a
follow-up is first rewritten into a standalone question; bge-m3 embeds it on
the CPU; Qdrant returns the 30 best dense and 30 best sparse matches among the
chunks the user may read, fused by Reciprocal Rank Fusion; the reranker reads
each pair (question, passage) on the GPU and keeps the best 5; qwen3:8b writes
the answer, streamed word by word; the code checks the citations, then writes
the audit row. Median time: 3.0 s on an RTX 5060 (8 GB). Step by step, with
the times: [docs/overview.md](docs/overview.md).

## Technologies and frameworks used

| Category | What | Used for |
|---|---|---|
| Languages | **Python 3.12**, **TypeScript 7**, YAML, CSS (Tailwind) | backend and machine learning; web app; document list and test set |
| Web backend | **FastAPI** 0.165, Uvicorn 0.54, Pydantic 2.14, pydantic-settings 2.16 | the API, request checks, all settings in one class (`backend/app/config.py`) |
| Database | **SQLite** through SQLModel 0.0.50 (SQLAlchemy 2.1) | users, chats, audit log, ingestion registry |
| Security | PyJWT 2.15 (HS256 tokens), `hashlib.scrypt` (Python standard library) | login tokens, password hashes |
| Documents | **PyMuPDF** 2.1, **python-docx** 1.2, PyYAML 6.0 | reading PDF and DOCX files, page images and highlights; the manifest |
| Deep learning | **PyTorch** 2.14.1 (CUDA 13.0 build), **FlagEmbedding** 1.4.2, Hugging Face transformers 5.24 and huggingface-hub, **sentence-transformers** 6.3 | running the embedder and the reranker; our fine-tuning loop (sentence-transformers only loads and saves the model) |
| Models | **BAAI/bge-m3** (embedder, dense + sparse, 568M parameters), **BAAI/bge-reranker-v2-m3** (cross-encoder reranker), **Qwen3 8B** (`qwen3:8b` in Ollama, 4-bit, thinking off) | search, reranking, answers, follow-up rewrites, summaries, evaluation judge |
| Serving and storage | **Ollama** 0.40 (the LLM server, local), **Qdrant** 1.20.2 (vector database, in Docker) + qdrant-client 1.20, httpx 0.28 | the LLM over plain HTTP; dense and sparse vectors with the access filter |
| Evaluation | **RAGAS** 0.4.4 (with qwen3:8b as the local judge), matplotlib 3.11, our own metrics (Recall@k, MRR, nDCG@10) | Phase 5 report and charts |
| Web app | **React** 19, **Vite** 8, **Tailwind CSS** 4, **shadcn/ui** (Radix UI), lucide-react icons, Fontsource fonts | Folio |
| Tests | **pytest** 9.2 (185 tests), **Vitest** 5.1 (21 tests) | backend, web app |
| Tools | **uv** 0.11 (Python packages, lock file), Node.js + npm, **Docker Desktop** and **Docker Compose**, **nginx** (web app in Docker), **Git** and **GitHub** | install, run, deploy, version control |
| AI coding assistant | **Claude Code** (Anthropic) | used in every phase, on one machine: writing and testing code, running the measurements, drafting the documentation. Each phase was planned with it, reviewed by us and approved before its commit; `CLAUDE.md` holds the working rules and the decisions log. Claude also drafted the 24 "assisted" test questions, which we checked against the pages ([docs/evaluation.md](docs/evaluation.md)) |

No LangChain or LlamaIndex in the application: the pipeline is small custom
code. (RAGAS pulls LangChain in, in the evaluation dependency group only.)

## Roles and responsibilities

- **Amine AMMOR**: corpus selection, retrieval and generation pipeline (hybrid
  search, reranking, LLM answers with citations), FastAPI backend, access
  control filter and audit log, chat memory and summaries on the backend,
  RAGAS evaluation, fine-tuning of the embedder, Docker deployment.
- **Rim AKRACHE**: document ingestion pipeline (parsing, cleaning, chunking,
  embeddings, indexing), React web app, JWT login, evaluation test set and
  questions.
- Both members designed the project together and worked with Claude Code on
  the same machine.

## How the project was built

In eight phases. Each phase ended with a summary, a way to run and test it,
our review, then one git commit. Every choice was measured first; the
decisions and their numbers are logged in `CLAUDE.md`.

| # | Phase | Dates | What was built and decided |
|---|---|---|---|
| 0 | Environment and GPU budget | 25 Nov | Checks for the GPU, Ollama and Qdrant; measured which models fit in 8 GB: embedder on the CPU, reranker and LLM on the GPU, 4,096-token context ([vram-budget.md](docs/vram-budget.md)) |
| 1 | Corpus and ingestion | 25 Nov | Document manifest, download and checks, PDF/DOCX parsing, cleaning, chunking, bge-m3 vectors in Qdrant. Scope set to English and French: Arabic PDFs gave broken text ([corpus.md](docs/corpus.md)) |
| 2 | Search and answers (command line) | 26 Nov | Access filter inside every search, dense + sparse search fused by RRF, reranker, prompt rules, citation check, "I don't know" |
| 3 | Web API | 26 Nov | FastAPI: login (scrypt, JWT), roles, streamed answers, audit log, page images |
| 4 | Web app, chats, memory | 4 Dec | Folio (React), chats stored per user, follow-up rewrite (3 versions measured), memory limit and summaries ([followup-rewrite.md](docs/followup-rewrite.md)) |
| 5 | Evaluation | 4-11 Dec | 77-question test set, access test, 17 search configurations, answers of 7 configurations, one prompt rule added, RAGAS checked by hand, report and charts ([evaluation.md](docs/evaluation.md)) |
| 6 | Fine-tuning the embedder | 12 Dec | 885 training pairs written by qwen3:8b, our PyTorch training loop, a fine-tuned index, one final test; the app keeps the base model ([finetune.md](docs/finetune.md)) |
| 7 | Deployment and demo | 12-20 Dec | Docker Compose with GPU and CPU profiles, demo preparation (a slow-reranker bug found and fixed), the cited passage marked on the page, the video, these docs ([deployment.md](docs/deployment.md)) |

## Installation and running

### What you need

| | Tested with | Notes |
|---|---|---|
| Operating system | Windows 11 | the code has no Windows-only part; on Linux it ran in Docker (a real Linux server was not tested) |
| NVIDIA GPU, 8 GB | RTX 5060 8 GB, a driver for CUDA 13 | optional, but without it a question takes about a minute (see below) |
| [uv](https://docs.astral.sh/uv/) | 0.11 | installs Python 3.12 itself |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine) | 29.9 | runs Qdrant |
| [Ollama](https://ollama.com/) | 0.40.21 | serves qwen3:8b |
| [Node.js](https://nodejs.org/) | 24 (22.12 or newer needed) | the web app |
| Disk, memory | 32 GB of RAM | about 20 GB of disk: qwen3:8b 5.2 GB, bge-m3 + reranker 4.3 GB, PyTorch with CUDA |

The commands below are for PowerShell on Windows, run from the repository
root; on Linux the same commands work in a shell (`cp` instead of
`Copy-Item`).

### 1. Get the code

```powershell
git clone https://github.com/LukeAmmor/Local-LLM.git
cd Local-LLM
```

Or unzip the submission archive: it holds the same code plus `data/raw/`,
the documents, so step 7 has nothing to download.

### 2. Install the Python packages

```powershell
uv sync                                           # NVIDIA GPU: PyTorch with CUDA 13
uv sync --no-default-groups --group cpu --group dev   # no NVIDIA GPU: PyTorch for the CPU (+ pytest)
```

With the CPU command, keep passing the same flags to `uv run` (or run
`.venv\Scripts\python` directly): a plain `uv run` would install the CUDA
build again.

### 3. Install Ollama and the LLM

Install Ollama, then set two user environment variables (all our
measurements used them) and restart Ollama:

```powershell
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
# quit Ollama (tray icon) and start it again, then:
ollama pull qwen3:8b                               # 5.2 GB, once
```

On Linux, set the two variables in the Ollama service's environment.

### 4. Start Qdrant

```powershell
docker compose up -d qdrant                        # http://127.0.0.1:6333/dashboard
```

### 5. Create `.env`

```powershell
Copy-Item .env.example .env
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

In `.env`, set the two required values (every other setting has a working
default, listed in `backend/app/config.py`):

```ini
RAG_JWT_SECRET=<the printed value: signs the login tokens>
RAG_SEED_PASSWORD=<at least 8 characters: the password of the demo users>
```

Optional, as in the demo video: `RAG_CHAT_MEMORY_TOKENS=600` and
`RAG_SUMMARY_NUM_PREDICT=200` (a chat then fills its memory after about 5
questions).

### 6. Check the environment

```powershell
uv run python scripts/check_env.py
```

It prints PASS or FAIL for PyTorch and the GPU, Ollama (qwen3:8b answers with
thinking off) and Qdrant (a hybrid query). Without an NVIDIA GPU the GPU lines
fail: expected.

### 7. Put the documents in place

```powershell
uv run python -m app.download                      # data/manifest.yaml -> data/raw/<department>/
```

It skips the files already there and checks every file (text per page,
language). From a fresh clone, 4 indexed documents must be copied by hand,
because their sites refuse scripts or the link is dead (their source pages are
in `data/manifest.yaml`); the submission archive already contains them:

| File in `data/raw/` | Document |
|---|---|
| `procurement/wb-procurement-regs-fr.docx` | World Bank procurement regulations, French |
| `it-security/anssi-hygiene-en.pdf` | ANSSI hygiene guide, English |
| `it-security/anssi-hygiene-fr.pdf` | ANSSI hygiene guide, French (link dead since November 2026) |
| `hr/itcilo-conduct-en.pdf` | ITCILO code of conduct |

The three Arabic files of the manifest are excluded from the index: not needed.

### 8. Index the documents

```powershell
uv run python -m app.ingest                        # 789 chunks into the Qdrant collection "kb"
```

About a minute on the GPU; the first run also downloads bge-m3 (about 2 GB).
Without a GPU: set `RAG_INGEST_EMBED_DEVICE=cpu` in `.env`, and count 15 to 25
minutes. Running it again skips unchanged documents.

### 9. Create the demo users

```powershell
uv run python -m app.seed
```

| User | Role | Reads |
|---|---|---|
| `hr.officer` | employee | hr + public |
| `hr.manager` | manager | hr + public; the audit log of hr users |
| `procurement.officer` | employee | procurement + public |
| `security.officer` | employee | it-security + public |
| `admin` | admin | everything; audit log, users, documents |

All of them use the password `RAG_SEED_PASSWORD`.

### 10. Start the API

```powershell
uv run python -m app.api                           # http://127.0.0.1:8100, interactive docs at /docs
```

Ready after about 20 s ("Application startup complete"); the first start also
downloads the reranker (about 2 GB). `http://127.0.0.1:8100/api/health` says
whether Qdrant and the LLM answer.

### 11. Start the web app (second terminal)

```powershell
npm --prefix frontend install
npm --prefix frontend run dev                      # http://127.0.0.1:5173
```

### 12. Try it

Open http://127.0.0.1:5173 and sign in with a demo user, or use "Sign in all"
to sign in every demo user at once and switch between them in the sidebar.
Questions that were checked against the documents:

| As | Ask | Expected |
|---|---|---|
| hr.officer | Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel ? | an answer from the English ILO policy, in French, with citations |
| hr.officer, same chat | Et à qui dois-je l'adresser ? | rewritten into a standalone question ("Searched as"), answered from the same policy |
| procurement.officer | the first question again | "Je ne sais pas : les documents auxquels vous avez accès..." (no access to HR documents) |
| procurement.officer | Can a company submit two bids for the same contract? | the rule of paragraph 3.18 of the regulations, p. 28 |
| security.officer | Faut-il payer la rançon après une attaque par rançongiciel ? | the ANSSI ransomware guide |
| admin, hr.manager | the Records page | the audit log (all of it, or the hr users' questions) |

### The command line, without the web app

```powershell
uv run python -m app.ask "Que faire en cas de harcèlement ?" --groups hr
uv run python -m app.ask "..." --groups hr --mode sparse --no-rerank --no-generate --verbose   # one stage at a time
```

### Tests

```powershell
uv run pytest                                      # 185 tests, about 40 s; no GPU, Qdrant or Ollama needed
npm --prefix frontend test                         # 21 tests
npm --prefix frontend run build                    # type check + production build
```

A few tests need the downloaded tokenizer, a running Qdrant or the `eval`
packages; they are skipped when these are missing.

### Everything in Docker

With Ollama running on this machine, `.env` filled in and the native API
stopped (both would use the same database and GPU):

```powershell
docker compose --profile gpu up -d --build         # without an NVIDIA GPU: --profile cpu
docker compose ps                                  # wait for "healthy", then open http://127.0.0.1:8090
docker compose --profile gpu down                  # stop (documents, users, index and models are kept)
```

Indexing and seeding inside the containers, a Linux server, Ollama in a
container: [docs/deployment.md](docs/deployment.md).

### On a computer without an NVIDIA GPU

The simplest way is Docker with `--profile cpu`. Natively, after the CPU
install of step 2, add to `.env`:

```ini
RAG_INGEST_EMBED_DEVICE=cpu
RAG_RERANK_ENABLED=false    # the reranker takes about 50 s per question on a CPU
RAG_RETRIEVAL_MODE=dense    # the best measured mode without the reranker
RAG_LLM_TIMEOUT_S=900
```

Ollama runs the LLM on the CPU by itself. Expect about a minute per question:
the LLM reads its prompt at about 39 tokens per second on an 8-core CPU.

### Reproduce the evaluation and the fine-tuning

The results are committed in `eval/`. The commands to run them again (about 30
minutes for the answers, 1 hour for RAGAS, 10 minutes of training) are in
[docs/evaluation.md](docs/evaluation.md) ("How to reproduce") and
[docs/finetune.md](docs/finetune.md) ("How to reproduce").
`uv run python -m app.evaluate report` redraws the table and the charts from
the stored results in about 10 seconds.

### If something goes wrong

- *The API or the seed refuses to start*: `RAG_JWT_SECRET` (at least 32
  characters) or `RAG_SEED_PASSWORD` (at least 8) is missing from `.env`.
- */api/health says "degraded"*: Qdrant is not running, or `qwen3:8b` is not
  pulled.
- *An answer takes 10 s or more on the GPU*: the GPU memory is full and
  Windows moves part of it to the RAM. Close the other programs that use the
  GPU ([docs/vram-budget.md](docs/vram-budget.md)).
- *"The web server cannot be reached"*: `npm run dev` stopped.
- *After a change in the parsing, cleaning or chunking code*:
  `uv run python -m app.ingest --force`.
- *French questions with curl in Git Bash get HTTP 400*: curl sends the
  Windows code page, not UTF-8. Use `/docs`, the web app or Python.

## Access control in short

Each document lists its allowed groups in `data/manifest.yaml`. The user's
groups (+ public; every group for the admin) go into the filter of **every
Qdrant query**, so a passage the user may not read is never ranked, never
fused and never given to the LLM. The same rule checks the document list and
the page images (another department's document answers 404, like a missing
one). Passwords are scrypt hashes; login tokens are HS256 JWTs that hold only
the username, and roles and groups are read from the database at every
request. Every question is written to the audit log with its candidates,
passages and citations. Tested: **0 leaked chunks out of 103,545**, including
questions written to talk past the rules
([docs/access-control.md](docs/access-control.md)).

## Evaluation

77 single-turn questions (53 answerable, 14 of them across languages; 24
unanswerable: 16 the asker may not read, 8 not in the corpus), each asked as a
user of one department. Seven configurations, from search to answer:

| Config | Recall@5 | MRR | Wrong refusals | Unanswerable refused | Cite a relevant passage | Citation precision | Median time (s) | Faithfulness: hand-checked (as judged) |
|---|---|---|---|---|---|---|---|---|
| c400 hybrid + rerank (**the app**) | 1.000 | 0.932 | 0/53 | 20/24 | 94% | 83% | 3.0 | 0.967 (0.939) |
| c400 dense + rerank | 1.000 | 0.932 | 0/53 | 20/24 | 92% | 85% | 2.9 | - |
| c400 hybrid | 0.925 | 0.838 | 2/53 | 22/24 | 88% | 80% | 1.8 | - |
| c400 dense | 1.000 | 0.896 | 0/53 | 20/24 | 98% | 92% | 1.9 | 0.984 (0.942) |
| c256 hybrid + rerank | 1.000 | 0.914 | 0/53 | 19/24 | 94% | 78% | 2.7 | - |
| c400-nohead hybrid + rerank | 1.000 | 0.923 | 1/53 | 19/24 | 92% | 81% | 2.9 | - |
| c800 hybrid + rerank | 0.981 | 0.911 | 1/53 | 19/24 | 88% | 81% | 3.7 | 0.995 (0.947) |

c400 = 400-token chunks with the "Title > Section" header; nohead = without
it. Faithfulness: RAGAS with qwen3:8b as the local judge; we read the judge's
lowest verdicts by hand, and all 11 scores under 0.75 were judge errors.

- **Nothing leaks**, and the app refuses no answerable question.
- **The reranker gives the best order** (the answer first for 47 of 53);
  sparse search fails across languages and, without the reranker, pulls
  hybrid below dense.
- **Weak spot**: 3 of 24 unanswerable questions get a rule from a related
  domain as the answer (from passages the user may read).
- **Simpler configurations do as well here**: dense + rerank ties the app,
  and dense alone cites best. The test set is small and its questions were
  drafted from the documents, so Recall is at a ceiling.

![Recall@5 and MRR of 4 indexes x 4 search modes](eval/results/charts/retrieval.png)

![One cell per question: "I don't know" to the 24 unanswerable and the 53 answerable questions](eval/results/charts/refusals.png)

The full report, with the test set, the access test, RAGAS and the hand check:
[docs/evaluation.md](docs/evaluation.md).

## Fine-tuning the embedder

The dense part of bge-m3 was fine-tuned (top 6 of 24 layers, contrastive
loss, in-batch and hard negatives, our own PyTorch loop) on 803
question-passage pairs written by qwen3:8b from the procurement regulations
and the ANSSI hygiene guide (English and French), then tested once on the
Phase 5 questions:

- **New questions about the training documents: a gain** (dev MRR 0.638 ->
  0.702; the dev set also chose the epoch, so this number is optimistic).
- **Questions about unseen documents: no gain** (held-out MRR 0.891 -> 0.893),
  because the base model is already at the ceiling there.
- **No overfitting to the training documents**: dense search loses nothing
  on unseen documents.

The app keeps the base bge-m3. Report: [docs/finetune.md](docs/finetune.md).

## Limitations

- **Related-domain answers**: 3 of 24 unanswerable test questions are answered
  with a rule written for another situation.
- **A small test set, mostly drafted with an LLM**: 77 questions; one question
  is 1.9 points of Recall. Only 6 were typed by a person; all were checked.
- **The RAGAS judge is the model that wrote the answers**, and it errs both
  ways (too strict on faithfulness, once too lenient on context).
- **Chat follow-ups are not in the evaluation**; in a small study 6 of 7
  follow-ups were answered acceptably ([docs/followup-rewrite.md](docs/followup-rewrite.md)).
- **One question at a time**, sized for an 8 GB GPU; without a GPU, about a
  minute per question.
- **No HTTPS**: everything listens on 127.0.0.1 only.
- **DOCX files are cited by section**, not by page; no OCR for scanned PDFs.
- **Not exactly repeatable in the app**: at temperature 0 the wording can still
  change with the questions asked just before.

## Future work

- A multi-turn test set, to measure the follow-up rewrite like the rest.
- A check of each answer sentence against the passage it cites, aimed at the
  related-domain answers, tested on new questions.
- A larger and harder corpus, where the base embedder is not at the ceiling,
  to test fine-tuning again.
- HTTPS and a real identity provider instead of demo users; an admin screen
  for users and groups.
- Several questions at once (an inference server that batches requests, a
  bigger GPU).
- OCR for scanned PDFs, and more languages with reliable text extraction.

## Documentation

| Page | What |
|---|---|
| [docs/overview.md](docs/overview.md) | the whole system on one page |
| [docs/ingestion.md](docs/ingestion.md) | manifest, download, parsing, cleaning, chunking |
| [docs/embeddings.md](docs/embeddings.md) | bge-m3 dense and sparse vectors, Qdrant |
| [docs/search.md](docs/search.md) | hybrid search, RRF, reranking |
| [docs/generation.md](docs/generation.md) | prompt, Ollama, citations, "I don't know" |
| [docs/access-control.md](docs/access-control.md) | login, roles, the filter, the audit log |
| [docs/chats.md](docs/chats.md) | chats, follow-up rewrite, memory limit, summaries |
| [docs/api-webapp.md](docs/api-webapp.md) | API endpoints, streaming, the web app |
| [docs/deployment.md](docs/deployment.md) | Docker Compose, GPU and CPU profiles |
| [docs/corpus.md](docs/corpus.md) | the documents, and why Arabic was dropped |
| [docs/vram-budget.md](docs/vram-budget.md) | fitting three models in 8 GB |
| [docs/followup-rewrite.md](docs/followup-rewrite.md) | the follow-up rewrite study |
| [docs/evaluation.md](docs/evaluation.md) | Phase 5 evaluation report |
| [docs/finetune.md](docs/finetune.md) | Phase 6 fine-tuning report |

Each page ends with the questions a jury is likely to ask, and their answers.

## Repository layout

```text
backend/app/        the Python package "app": ingestion, search, answers, API, evaluation, fine-tuning
backend/tests/      pytest
frontend/           Folio, the React web app (src/lib, src/hooks, src/components, src/pages)
data/manifest.yaml  the document list, with each document's allowed groups
data/raw/           the documents (not in git; downloaded, or from the submission archive)
eval/               test set, results, charts, fine-tuning pairs and results
docs/               the pages above
scripts/            environment check, GPU memory measurement, demo reset
docker-compose.yml  Qdrant, backend (GPU or CPU), web app, optional Ollama
CLAUDE.md           working rules and the decisions log
```
