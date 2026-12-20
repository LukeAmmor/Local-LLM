# CLAUDE.md: project conventions

Private local LLM knowledge assistant (RAG) with access control.
End-of-semester Deep Learning project of two students, Amine AMMOR and Rim
AKRACHE (roles: README.md, "Roles and responsibilities"), deadline end of
December 2026, presented with a recorded demo video. The students must be able
to explain every line, so simplicity beats cleverness. ("The student" in the
log below means the person at the keyboard; both worked on the same machine.)

## Working rules
- Work in phases (0 to 7). At the end of each phase: stop, summarise, show how to
  run and test it, wait for approval.
- After the student approves a phase: make ONE git commit with a clear message.
  Never commit `data/raw/`, `.env` or model weights.
- Ask before adding any package that is not in the stack below, or before
  changing an approach. Do not add features that were not asked for.
- No LangChain / LlamaIndex in the core pipeline. Small, readable custom code.
- Every module starts with a docstring: what it does, why, how.
- Everything configurable lives in `backend/app/config.py` (pydantic-settings,
  prefix `RAG_`, overridable from `.env`). No hard-coded model names, URLs,
  devices, chunk sizes or top-k values elsewhere.
- No Windows-only code: the system must also run on a Linux server (maybe CPU only).
- Repo is public and in English.

## Stack (approved)
Python 3.12 + uv · FastAPI · Pydantic v2 · pydantic-settings · SQLModel + SQLite ·
PyMuPDF · python-docx · FlagEmbedding (BAAI/bge-m3 dense + sparse,
BAAI/bge-reranker-v2-m3) · Qdrant (Docker) + qdrant-client · Ollama (qwen3:8b,
thinking disabled) over plain HTTP with httpx · pyyaml · pytest ·
React + Vite + TypeScript + Tailwind + shadcn/ui · RAGAS · sentence-transformers.

## Commands (run from the repository root)
```powershell
uv sync                                       # Windows + RTX 5060: CUDA torch (default group cu130)
docker compose up -d qdrant                   # Qdrant on 127.0.0.1:6333 (dashboard: /dashboard)
uv run python scripts/check_env.py            # Phase 0: GPU, Ollama, Qdrant
uv run python scripts/measure_vram.py --matrix --label apps-open
uv run python scripts/measure_vram.py --summary
uv run python -m app.download                 # download + check the manifest documents
uv run python -m app.ingest                   # parse, clean, chunk, embed, store (skips unchanged docs)
uv run python -m app.ingest --dry-run         # chunks only -> data/processed/chunks/<doc_id>.jsonl
uv run python -m app.ingest --force           # REQUIRED after changing parsing/cleaning/chunking code
uv run python -m app.ask "question" --groups hr                    # Phase 2: answer with citations
uv run python -m app.ask "question" --groups hr --mode sparse --no-rerank --no-generate --verbose
uv run python -m app.seed                     # Phase 3: demo users (needs RAG_SEED_PASSWORD in .env)
uv run python -m app.api                      # Phase 3: API on 127.0.0.1:8100, docs at /docs (needs RAG_JWT_SECRET)
uv run python scripts/reset_demo.py           # Phase 7.4: empty chats + audit log before recording (backup first, asks "yes")
uv run python -m app.synth                    # Phase 5: draft test questions -> eval/synthetic_review.yaml (never overwrites)
uv run python -m app.testset check            # check eval/candidates|handwritten|synthetic_review.yaml
uv run python -m app.testset build            # write eval/testset.jsonl (approved drafts only)
uv run python -m app.ingest --collection kb_c256 --chunk-size 256   # Phase 5 experiment indexes (also kb_c800
uv run python -m app.ingest --collection kb_c400_nohead --no-header #   with --chunk-size 800)
uv run python -m app.evaluate retrieval       # Recall@5/@10, MRR, nDCG@10: 4 indexes x 4 modes (+ dense+rerank) -> eval/results/
uv run python -m app.evaluate access          # access filter on the app's index: 0 leaked chunks expected
uv run python -m app.evaluate answers         # 77 questions x 7 configs: refusals, citations, latency (~30 min)
uv run python -m app.evaluate answers --ids hw-06,hw-15   # smoke run -> answers_trial.* (gitignored)
uv run python -m app.evaluate answers --resume            # finish a stopped run (keeps the rows written)
uv run python -m app.evaluate answers --name answers_promptrule   # an experiment in its own files
uv run python -m app.evaluate ragas          # RAGAS on the stored answers, local judge (~1 h; eval group)
uv run python -m app.evaluate ragas --ids phase2-deadline-hr,hw-06   # trial -> ragas_trial.* (gitignored)
uv run python -m app.evaluate ragas --resume # finish a stopped run (keeps the answers already judged)
uv run python -m app.evaluate report         # summary table + 4 charts for the slides (~10 s, no model; eval group)
uv run python -m app.pairs                    # Phase 6: training pairs -> eval/finetune/pairs.jsonl (~11 min, Ollama)
uv run python -m app.pairs --resume --stop-after 9   # go on after a stop; stop cleanly after 9 min
uv run python -m app.pairs --filter           # then: drop vague questions + lowest reranker scores (~1 min)
uv run python -m app.pairs --fix-borrower     # repair "Prêteur" written for the Borrower (done once; then --filter)
uv run python -m app.finetune measure --batch-size 16   # GPU memory of a training step per frozen-layer count
uv run python -m app.finetune train           # dev grid (learning rate x epoch) -> models/bge-m3-ft (~10 min)
uv run python -m app.ingest --collection kb_ft --dense-model models/bge-m3-ft   # Phase 6.3 index (--force after retraining)
uv run python -m app.finetune evaluate        # Phase 6.4 final test, base vs fine-tuned (run ONCE; ~5 min)
uv run pytest
npm --prefix frontend install                 # Phase 4: Folio web app (Node.js >= 22.12)
npm --prefix frontend run dev                 # http://127.0.0.1:5173, forwards /api to 127.0.0.1:8100
npm --prefix frontend test                    # vitest (SSE reader, answer parser, formatters)
npm --prefix frontend run build               # type-check (tsc -b) + production build to frontend/dist/
docker compose --profile gpu up -d --build    # Phase 7: everything in Docker -> http://127.0.0.1:8090 (stop the native API first)
docker compose --profile gpu down             # stop it (volumes kept); --profile cpu = backend without a GPU
```
The ingestion registry is keyed on the file hash + settings, not on our code:
after a code change in parsing, cleaning or chunking, re-index with `--force`.
Linux CPU server: `uv sync --no-default-groups --group cpu` (and run the venv's
python directly, or keep passing the same flags to `uv run`). torch is selected
through dependency groups, not extras, because `uv run` drops extras and would
silently swap the CUDA build for the CPU one.

## Layout
- `backend/app/`: the Python package `app` (installed editable, so
  `python -m app.<module>` works from the root)
  - ingestion pipeline: `manifest` -> `download` -> `parsing` -> `cleaning` ->
    `chunking` (+ `langdetect`) -> `embeddings` -> `vectorstore` (Qdrant) + `db` (SQLite registry);
    `ingest` is the CLI that runs it
  - question pipeline: `retrieval` (access filter, dense/sparse search, RRF) ->
    `rerank` -> `generation` (prompt, Ollama, citation check); `pipeline`
    (`RagPipeline`, reused by the API and the evaluation) ties them together;
    `ask` is the CLI
  - web API: `auth` (passwords, JWT, roles, effective groups; plain functions)
    -> `api` (FastAPI endpoints, SSE streaming, audit log, chats); `memory`
    (follow-up rewrite, memory estimate, chat summary); `highlight` (marks the
    cited passage on the image of its PDF page); `seed` creates the
    demo users; `db` holds the `users`, `audit_log`, `chats` and `chat_turns` tables
- `backend/tests/`: pytest
- `frontend/`: Folio, the React web app (Vite). `src/lib/`: plain TypeScript (API
  calls, SSE reader, answer parser, session, theme, departments + example
  questions); `src/hooks/`: chats per user (`useChats`), data loading, page images;
  `src/components/`: sidebar, chat list, thread entry, composer, answer text, source panel...;
  `src/components/ui/`: shadcn/ui components (generated, then restyled by
  `src/index.css`, the theme); `src/pages/`: login, chat, admin; `src/App.tsx`
  holds the accounts, the current page and the chats
- `scripts/`: one-off environment and measurement scripts
- Docker (Phase 7, docs/deployment.md): `docker-compose.yml` (profiles gpu, cpu,
  ollama), `backend/Dockerfile` (context = the root, `.dockerignore` lets in only
  the code and the lock file), `frontend/Dockerfile` + `frontend/nginx.conf`
- `data/manifest.yaml`: list of documents; `data/raw/`: downloaded files (gitignored)
- `eval/`: the Phase 5 test set. `README.md` (how to write and review
  questions), `candidates.yaml` (found in Phases 2-4), `handwritten.yaml`
  (the student's), `synthetic_review.yaml` (drafts by `app.synth`, reviewed),
  `testset.jsonl` (built by `app.testset`), `ragas_handcheck.yaml` (the RAGAS
  scores corrected by hand); `results/`: summaries, per-question rows and
  `charts/` (committed). `finetune/`: Phase 6 training pairs (`pairs.jsonl`,
  one line per training chunk, and `pairs_summary.md` with the review sample)
- Phase 5 code in `backend/app/`: `testset` (question format, checks, build),
  `synth` (drafts by the local LLM), `metrics` (relevance rule, Recall@k,
  MRR, nDCG; refusal and citation counts, the open-point rules simulated),
  `evaluate` (CLI: retrieval, access, answers, ragas, report),
  `judge` (RAGAS adapters: Ollama judge, bge-m3 embeddings; eval group only),
  `report` (summary table and the 4 charts, from the stored results;
  matplotlib, eval group only);
  results in `eval/results/` (committed)
- Phase 6 code in `backend/app/`: `pairs` (training pairs written by the local
  LLM from the training documents; split and filters as settings finetune_*),
  `finetune` (plain PyTorch training loop, sentence-transformers loads/saves;
  the model goes to `models/bge-m3-ft/`, gitignored; log and dev results in
  `eval/finetune/training.jsonl` + `training_summary.md`, memory in `memory_b*.md`;
  `evaluate` = the final test -> `eval/finetune/test.jsonl` + `test_summary.md`);
  `Embedder(dense_model=...)` and `app.ingest --dense-model` give fine-tuned dense
  + base sparse vectors (index `kb_ft`). Report: `docs/finetune.md`

## Decisions log
- PyTorch from the cu130 index (torch 2.14.1). cu128 builds stop at torch 2.11;
  the driver supports CUDA 13.5. CPU index for the Linux server. Chosen with
  dependency groups `cu130` (default) / `cpu`.
- Models are resolved with `app.model_files.local_model_path()`: downloads only
  the PyTorch weights (bge-m3's 2.1 GiB ONNX copy is skipped) and passes a local
  folder to FlagEmbedding. Also accepts local folders (fine-tuned models).
- Qdrant pinned to v1.20.2, named Docker volume (no Windows bind mount), ports
  bound to 127.0.0.1.
- Ports 80, 8000 and 8080 are taken on the dev machine by other Docker stacks:
  backend default port will be 8100.
- Scope: English and French only (decided 2026-11-25, after Phase 1). Arabic
  was dropped: most Arabic PDFs gave broken text and the usable one needed
  font-specific repair code (docs/corpus.md, "Why Arabic was dropped"). The
  3 Arabic files stay in the manifest with `exclude: "Arabic dropped from
  scope"`. The Arabic repair code and download checks are in git history (8ab35ef).
- bge-m3 stays the embedder: multilingual, so French questions find English
  passages and back (cross-lingual search between the two languages).
- Language detection: small custom heuristic, no package. Less than half Latin
  letters -> "other"; otherwise English vs French stop-word vote ("unknown" on
  a tie or no letters). Setting `supported_languages` (default ["en", "fr"]):
  `app.ingest` skips a document whose detected language is not in it, with a
  message, and removes its old chunks. Language is also stored per chunk.
- Chunk header ("Title > Section" prepended to the embedded text, not shown):
  config switch, and an experiment (with vs without).
- DOCX: no pages at all, cited by section; in the UI too, DOCX citations show
  the section, not a page. Word's saved page-break markers were measured
  unreliable (145 markers for 151 pages, up to 8 pages of drift on
  wb-procurement-regs-fr). Page images only for PDFs.
- Manifest field `exclude: <reason>`: the document stays in the manifest as a
  documented finding, is still checked by `app.download`, never indexed by
  `app.ingest` (which removes chunks indexed before, from Qdrant and SQLite).
- Manifest `language` is any two-letter code; what gets indexed is decided by
  the setting `supported_languages`, not by the manifest schema.
- Manifest field `manual_download: true` for documents whose URL is a web page;
  the student places those files by hand.
- Phase 6: sentence-transformers fine-tunes only the dense part of bge-m3.
  Compare base dense vs fine-tuned dense; hybrid = fine-tuned dense + base sparse.
  `embeddings.py` keeps dense and sparse outputs separate for that reason.
  WARNING: FlagEmbedding silently creates a RANDOM sparse head when a model
  folder has no `sparse_linear.pt` (it only logs a message). A fine-tuned
  folder saved by sentence-transformers has none, so the sparse vectors must
  always come from the base model.
- If FlagEmbedding breaks with the newest transformers, pin transformers and say so.
- VRAM (Phase 0, docs/vram-budget.md): question time = embedder CPU, reranker
  GPU fp16, qwen3:8b GPU with num_ctx 4096. Ingestion = embedder on GPU in its
  own process with the LLM unloaded. Ollama runs with OLLAMA_FLASH_ATTENTION=1
  and OLLAMA_KV_CACHE_TYPE=q8_0 (user env vars). On Windows an over-full GPU
  pages to RAM instead of failing, and Ollama still reports "100% GPU": judge by
  speed (prefill about 2,700 tokens/s when healthy, about 300 when paging).
  Ollama does not see our PyTorch memory, so the budget is set through settings.
- Long-context experiments (800-token chunks): run retrieval, then generation as
  separate steps so that the LLM has the GPU to itself.
- Reranker on CPU takes about 50 s for 30 passages: a CPU-only server needs fewer
  candidates or no reranker (Phase 7).
- URLs use 127.0.0.1, never "localhost": on Windows localhost tries IPv6 first
  and Qdrant/Ollama listen on IPv4 only (+2 s per new connection, measured).
- `model_files.local_model_path` is offline-first: cached models never trigger
  a Hugging Face request.
- PyMuPDF 2.x hard-depends on pymupdf-layout, pymupdf4llm and onnxruntime. We do
  not use them (no layout model); they are only installed.
- PDF parsing keeps PyMuPDF's stored block order (no `sort=True`): sorting mixes
  two-column layouts line by line. Known cost: the procurement regulations draw
  chapter-title boxes after the first paragraphs of chapter pages.
- Headings: short blocks with font >= body + 1 pt, or bold. Levels by font size
  (sizes < 1 pt apart share a level, max 3). Adjacent same-level headings merge.
- PDF text is read with PyMuPDF's "dict" mode (blocks -> lines -> spans with
  font size and bold flag); no per-character extraction is needed.
- Headers/footers: text in the top/bottom 8% repeated on >= 3 pages (digits
  ignored), plus lone page numbers (digits or roman). Dot leaders collapsed.
- Chunking: sentences packed up to chunk_size; a heading cuts the chunk unless it
  is still < 25% of chunk_size; overlap (trailing sentences) only on size cuts;
  chunk section = section of its first non-heading sentence.
- PDF headings need >= 3 letters besides roman numerals/numbers ("III" alone is
  decoration); blocks that are only a roman numeral are dropped in cleaning.
- DOCX headings: Word outline level (paragraph, then style chain), then style
  name. Custom styles ("Style2", "REGs H1") are headings through outline levels.
- `manual_download: true` also for URLs that refuse scripts (403) or are dead (404).
- Phase 2 retrieval: the access filter (allowed_groups MatchAny user groups) is
  inside EVERY Qdrant query; `check_access` re-checks in Python (tripwire). The
  public group is always added to the user's groups. Hybrid = dense top 30 +
  sparse top 30 fused by our own RRF (k=60), so each candidate keeps its dense
  and sparse ranks (shown by `--verbose`). Then rerank, then top 5 to the LLM.
  Switches: `--mode dense|sparse|hybrid`, `--rerank/--no-rerank`, `--no-generate`.
- The reranker reads "Title > Section" + text when chunk_add_header is on
  (`chunking.with_header`, same text as the embedder).
- Generation: fixed "I don't know" sentence per language (says "the documents
  you have access to"); the question's language is detected and the prompt says
  "Write your answer in French/English"; "unknown" -> "in the language of the
  question". Temperature 0. Ollama `"truncate": false`: by default Ollama cuts an
  over-long prompt SILENTLY (measured: 5,126 tokens cut to 2,050 with num_ctx 4096);
  with false it returns HTTP 400. If no passage is found, the LLM is not called.
- Citations: `[n]`, `[1][3]`, `[1, 3]`; invalid numbers are removed from the
  answer and reported. The pipeline result keeps ALL passages given to the LLM,
  each with `cited` true/false (RAGAS needs them in Phase 5); the CLI (and later
  the UI) shows only the cited ones.
- `RagPipeline` warms the models up at load time (first runs are 3-5x slower),
  so per-question timings are comparable. Ollama reuses a cached identical
  prompt start: the prompt-reading speed is only meaningful for a new question.
- Rerank scores of the passage holding the answer can be very low across
  languages: 0.019 (French question, English ILO passage: "six mois") and 0.058
  (English question, French ANSSI passage), while other pairs score 0.85-1.0. A
  score threshold for "I don't know" would reject right answers. Not used;
  revisit with the Phase 5 test set.
- Phase 3 API: FastAPI + uvicorn (ONE worker: each worker would load its own
  models) + PyJWT. FastAPI 0.165 itself pulls in opentelemetry-api. Login takes
  JSON (no python-multipart); SSE with StreamingResponse (no sse-starlette).
- Passwords: `hashlib.scrypt` (n=2**14, r=8, p=1, random 16-byte salt, about
  50 ms and 16 MiB), stored as "scrypt$n$r$p$salt$hash". An unknown username is
  checked against a dummy hash: same answer AND same timing as a wrong password.
- JWT HS256 with `algorithms=["HS256"]` fixed (an "alg: none" token is refused);
  the token holds only sub + exp, role and groups are read from SQLite at every
  request. `RAG_JWT_SECRET` (>= 32 chars) and `RAG_SEED_PASSWORD` (>= 8, shared
  by the demo users) live in .env only (SecretStr); the API and the seed refuse
  to start without them.
- Roles, one per user: employee; manager = employee + the audit entries of users
  who share one of the manager's groups (public excluded), based on the asker's
  OWN groups stored in the entry, so admin questions are not shown to managers;
  admin = every manifest group + public (the Qdrant filter is never switched
  off), the whole audit log, /api/admin/*. The audit endpoint is `/api/audit`
  (admin + manager), filtered in Python (fine for a demo-sized log).
- Status codes: 401 no/bad/expired token or deleted user; 403 wrong role; 404
  for a document outside the user's groups, same body as a missing document;
  DOCX page image -> 400; empty or too long question -> 422.
- `/api/ask` SSE events: `token` (raw LLM text), `done` (checked answer, which
  replaces the streamed text; cited sources only; audit_id), `error` (generic
  message; details in the audit log and the server log). Each question runs in
  its own thread under a lock (one question at a time) and sends its events
  through a queue. Measured bug of the first version: a generator holding the
  lock stays paused at a `yield` when the client leaves, and the next question
  waited for ever. Now a question always finishes, writes its audit row (status
  ok/error) and releases the lock, even when the client left.
- Audit rows keep username, role, own groups and effective groups as they were
  (no foreign key), every retrieved candidate, the passages with `cited`, the
  answer, status and timings.
- Ollama keep_alive: a whole number is sent as a JSON number. The string "-1"
  is refused ("missing unit in duration"); the number -1 keeps the model loaded
  for ever (measured). The API preloads the LLM at startup with the questions'
  num_ctx (another num_ctx would reload it); .env.example sets -1.
- `generation.chat()` became `chat_stream()`; `RagPipeline.generate()` reads
  `generate_stream()` to the end: one code path for the CLI, the API and the
  evaluation.
- Page images: PyMuPDF `get_pixmap(dpi=page_image_dpi)` (150), `Cache-Control:
  no-store`. A text page is about 270 KiB, the cover of wb-procurement-regs-en
  about 2.1 MiB.
- API tests: FakePipeline = the real search/filter/citation code with an
  in-memory Qdrant (qdrant-client local mode), identical vectors for every chunk
  (only the filter decides), fake embedder and LLM, temp SQLite, PDFs generated
  by PyMuPDF. Checked by breaking the access rule on purpose: the tests fail.
- Measured on the real stack (Phase 3): API startup about 19 s (models + LLM
  preload), 7.65 of 8.15 GB VRAM used afterwards. "Délai" question: first token
  after 3.1 s, done after 3.8 s (hr.officer); "Je ne sais pas" in 2.4 s
  (procurement.officer).
- Corpus notes and extraction quality per document: docs/corpus.md.
- Phase 4 frontend "Folio", visual style "reading room" (paper and ink,
  vermilion accent, a colour per department; fonts Newsreader, Instrument
  Sans, IBM Plex Mono, bundled with fontsource: no CDN, works offline). Vite 8,
  React 19, TypeScript 7, Tailwind 4 (@tailwindcss/vite), shadcn/ui (CLI
  4.23.1, Radix, style radix-vega; only the components used are kept). No
  router, no data-fetching, Markdown, animation or SSE library, no ESLint;
  CSS-only animations, switched off by "reduce motion".
- `shadcn init` also installed `cn`, `shadcn` and `@fontsource-variable/inter`
  and made `utils.ts` re-export `cn` from the `cn` package: removed. `cn()` is
  our own (clsx + tailwind-merge); the six custom variants the components use
  (data-open, data-active...) are copied from shadcn/tailwind.css into index.css.
- Vite dev server on 127.0.0.1:5173 (strictPort), proxy /api -> FOLIO_API_URL
  (default http://127.0.0.1:8100): one origin, so the backend needs no CORS.
- The answer stream is read with fetch() + ReadableStream (EventSource can send
  neither a POST nor an Authorization header); TextDecoder `stream: true` keeps
  an accent split between two network pieces whole (tested). The answer is
  parsed into paragraphs, lists, bold and [n] chips (`lib/answer.ts`) and drawn
  as React text, never as HTML.
- Sessions: several accounts per tab, each with its own token from its own
  login, kept in sessionStorage (gone when the tab closes); the switcher only
  picks which token to send. No password is stored, no impersonation endpoint.
  Demo mode = `VITE_DEMO_USERS` in `frontend/.env.development` (read by the dev
  server only): "Sign in all" logs in every demo user with the shared password,
  all or nothing. Any 401 signs out the account of that token (listener in
  `api.ts`, handled in App.tsx).
- Chats (Phase 4 redesign, 2026-12-04), stored in SQLite: `chats` (owner
  username, title, locked, summary, continued_from) and `chat_turns`
  (question, rewritten question, answer, sources as JSON, status, audit_id).
  `db.get_own_chat(session, chat_id, username)` is the only way a chat is read:
  another user's chat gives 404 with the same body as a missing one, for the
  admin too (the audit log is the admin/manager view, chats are private).
  Title = the first question cut at a word boundary (60 characters, no LLM
  call). Rename (<= 80 characters) does not move the chat in the list. Delete
  removes the chat and its turns and keeps the audit rows (no foreign key).
- Frontend chats: `useChats` keeps, per user, the list, the opened chats, the
  active chat and the draft (the new chat page until the `chat` event names
  its chat). A user's list is loaded with their own token when they become
  the active account. A stream keeps running when the user or the chat is
  switched and is aborted at sign-out. One question at a time per user (send
  disabled meanwhile).
- Chat memory = follow-up rewrite only (approved plan): before retrieval one
  short LLM call (`memory.rewrite_question`, num_predict 128) turns the chat's
  history + the new question into a standalone question; retrieval, rerank
  and the answer use it. The answer step stays single-turn with 5 passages:
  the answer prompt never sees the history. History = questions and answers
  ([n] markers removed), never passages, only turns that ended ok; a
  continued chat's summary comes first. An unusable rewrite (empty or too
  long) -> the typed question is searched, with a warning in the audit
  timings. The answer language follows the typed question, not the rewrite.
  The rewritten question is shown under the question ("Searched as", only
  when it differs) and in the audit entry. Phase 5 evaluation stays single-turn.
- Chat memory budget, measured with qwen3 (`prompt_eval_count`): system prompt
  + template 187 tokens (234 since prompt rule 4, 2026-12-11); passage mean 314, p90 450, max 525; worst top 5 =
  2,475 tokens. Characters per token: French prose 4.0, English 5.4, French
  passages 3.45, minimum seen 2.0. Estimate = characters / 3.0 of exactly the
  history text the rewrite reads (`chat_chars_per_token`). Limit
  `chat_memory_tokens` = 2,000 (6,000 characters: fits the rewrite's room of
  about 3,400 tokens even at 2 characters per token). A question is accepted
  while the memory is within the limit; the answer that pushes it over locks
  the chat (409 for a question in a locked chat). Lower
  RAG_CHAT_MEMORY_TOKENS (for example 600) to reach the lock in a few
  questions for the demo video.
- Every LLM call (answer, rewrite, summary) uses the same num_ctx: another
  value would make Ollama reload the model.
- The summary is written only when "New chat with summary" is clicked
  (`POST /api/chats/{id}/continue`, under the question lock, 503 if Ollama
  fails, 400 for a chat without an answer). The LLM writes the bullet points
  (num_predict 300, about 150 words); the code appends "Documents cited",
  built from the turns' cited sources (title + pages), so that list cannot be
  invented. Stored as the new chat's `summary`, same owner. Title
  "Continued: <old title>": a prefix, because the sidebar cuts long titles and
  with a "(continued)" suffix both chats looked the same there (visual check).
- `/api/ask` takes `chat_id` (null = new chat). New SSE events: `chat`
  ({id, title}, always first, sent BEFORE waiting for the question lock, so the
  sidebar shows a new chat at once) and `rewritten`; `done` adds
  `rewritten_question` and `chat` ({id, locked, memory: {used, limit}}).
- Audit log: new columns chat_id, rewritten_question, prompt_tokens,
  answer_tokens and rewrite_prompt_tokens (the last one was not in the plan:
  it shows what the memory costs). SQLite `create_all` never adds columns to an
  existing table: `db.add_missing_columns` runs ALTER TABLE ADD COLUMN for the
  missing nullable columns at startup (no Alembic; tested on an old database).
- Layout fix (measured: the column was centred on the area beside the
  sidebar, 140 px right of the window centre at 1920 px). At >= 1536 px (2xl)
  with the source panel closed, a right padding as wide as the sidebar
  (17.5rem) centres the column on the window; when the panel opens the padding
  goes and the column centres between the sidebar and the panel (no
  transition: it would jump, then slide). Below 1536 px it centres beside the
  sidebar. `scrollbar-gutter: stable both-edges` keeps the thread column in
  line with the composer. Checked at 1366, 1920 and 2560 px.
- `components/ui/alert-dialog.tsx` (delete confirmation) is written by hand
  from the shadcn template: `shadcn add alert-dialog` installed the `cn`
  package again and asked to overwrite button.tsx (same problem as init).
- Real-stack screenshot check (2026-12-04) and its fixes:
  - Follow-up rewrite v2. hr.officer's chat: "Dans quel délai dois-je déposer
    une plainte écrite pour harcèlement sexuel ?", then "Et à qui dois-je
    l'adresser ?", "et apres les 6 mois ?", "je peut faire plainte pour une
    autre persone ?", "pourquoi il faut faire pleinte ?", "si l'email ne
    repond pas , a qui il faut faire plainte", "merci beaucoup", "ah oui une
    autre question". The first prompt added the subject to 1 of the 5 real
    follow-ups (rule "if the question is already clear, copy it" let the
    model copy short ones), the search then drifted to the French World Bank
    anti-corruption guide, and "ah oui une autre question" was replaced by an
    earlier question. Now: the rewrite also gets the topic = the chat's first
    question (`db.chat_topic`; a continued chat takes the first question of
    the chat it all started from), the rules "add the subject when the last
    message does not name it" and "a message that is not a question is
    copied, never replaced by an earlier question", one French and one
    English example. Re-run of the same 8 questions on the real stack (real
    API code and models, reranker on CPU, a copy of the database): the
    subject is now added in 2 of the 5 real follow-ups (was 1); the answer
    to "à qui l'adresser" is now right (HRD, was the email), and "pourquoi",
    "si l'email ne répond pas" and "ah oui une autre question" cite the ILO
    policy (they cited the French World Bank anti-corruption guide). Still
    failing: "et apres les 6 mois ?" and "pour une autre persone ?" keep no
    subject, and the "6 mois" answer still ties the one-month rule to the
    end of the six months; "si l'email ne repond pas" gets no subject and
    answers "au Médiateur" (the policy names the Mediator only for informal
    resolution, not when the email does not answer); "ah oui une autre
    question" is still replaced by an earlier question (now the topic);
    "merci beaucoup" became "merci beaucoup pour votre aide" (uncited
    answer, as before). Controlled replay (the rewrite alone on the first
    run's exact history, only the prompt changed): subject added in 2 of 5
    (was 1), and "ah oui une autre question" was no longer replaced by an
    earlier question (but got the subject appended).
  - Follow-up rewrite v3 (one round, decided 2026-12-04, then move on):
    A = rule "the rewritten question must name its subject in full" + a
    third example (a message that is not a question, copied); B = the
    search embeds the previous turn's searched question, a new line, then
    the rewritten question (`memory.search_text`; the reranker and the answer
    read the rewritten question alone). Controlled replay of follow-ups
    13-19, graded by hand against the policy: acceptable answers v1 2/7,
    v2 3/7, A 5/7 + 1 partial, B 3/7, A+B 6/7. KEPT: A+B (setting
    `rewrite_search_with_previous`, default true; audit column
    `search_text`, shown as "Search text" in the audit entry). B alone
    once hurt (14: World Bank passages mixed into the answer). Still
    failing: 15 and 17 lack the subject; 17 ("si l'email ne répond pas")
    gets an unsupported answer in every version (a refusal problem, Phase
    5). Finding for the presentation: docs/followup-rewrite.md.
  - An answer that cites no passage ("merci beaucoup" -> "Vous êtes le
    bienvenu !") shows a muted "This answer cites no document" and "no
    source" (not "0 sources"). Turning it into "I don't know" waits for Phase 5.
  - The "Documents cited" list of a summary merges and sorts each PDF's pages
    (`memory.page_list`: "pp. 3-4; p. 4" became "pp. 3-4"; "pp. 1-2, 13-14,
    28-30, 33-34"); DOCX sections are listed in the order first cited.
  - "The web server cannot be reached. Check that npm run dev is still
    running" (`NetworkError`, raised by `api.send`) only when fetch() itself
    fails. A stream that breaks after it started says "The connection closed
    before the answer was complete." Any other error keeps its own message
    (before, every TypeError, bugs included, read "The server does not answer").
  - Why the 7th example question failed: the Vite dev server (5173) had
    stopped. No chat and no audit row existed for it (the request never
    reached the API), and Vite's lock file was left behind, so the process
    was ended from outside (Ctrl+C and crashes remove it). The same question
    worked before and in a replay. Separately, a scratch Vite of the visual
    check stayed alive 37 minutes after its background task was stopped
    (only the shell died): after stopping a background server, check the
    listening ports.
  - Audit entry: each LLM token count stays on one line (whitespace-nowrap).
- The muted line ("3.8 s · 2 sources") is measured in the browser, from sending
  the question to the done event: it includes waiting for the question lock.
- A source is a DOCX when `page_start` is null (no extra field). PDF page images
  are fetched with the token and shown from a blob URL (an <img> cannot send
  headers), released when the panel closes.
- The thread follows the end of the answer unless the user scrolled up (a
  "stick" flag set on every scroll; fixed after the visual check: the "I don't
  know" card used to grow below the fold).
- Visual check without the Chrome extension: scratch scripts (not in the repo)
  ran the real API code with fake models on port 8199 and drove headless Edge
  through the DevTools protocol for screenshots, light and dark. Redesign
  check: real mouse/keyboard events (Radix menus ignore synthetic clicks), a
  second Vite on port 5199 (Vite 8 refuses a second dev server of the same
  project without `--bypass-lock`).
- Phase 5 plan (approved 2026-12-04): test set of about 70 single-turn
  questions; retrieval metrics Recall@5/@10, MRR, nDCG@10 on 16 configs
  (dense / sparse / hybrid / hybrid + rerank x indexes 400+header, 256, 800,
  400 without header; header tested at 400 only); answers on 7 configs;
  RAGAS (faithfulness, answer relevancy, context precision, context recall)
  on hybrid + rerank, dense, and the best other chunk size, with qwen3:8b as
  the LOCAL judge only (no external judge). Limitation for
  docs/evaluation.md: qwen3 judging its own answers may be lenient. 800-token
  chunks: 5 passages, num_ctx 8k, two steps (retrieval, then the LLM alone on
  the GPU). Custom metrics: citation accuracy, refusal accuracy + wrong
  refusals, latency per stage. Access test on the real index: 0 leaked
  chunks. Summaries, charts and per-question results are committed.
- Packages approved for Phase 5: ragas (0.4.4, pulls 43 packages incl.
  LangChain/LangGraph/LangSmith/OpenAI client, evaluation only) and
  matplotlib, in a dependency group `eval`: default on Windows, left out on
  the Linux server. Added 2026-12-11 (49 new packages in uv.lock, no
  existing version changed; torch still 2.14.1+cu130).
  RAGAS sends anonymous usage statistics unless RAGAS_DO_NOT_TRACK=true: set
  in code before the import.
- Test set format (`app.testset`): fields id, question, language,
  reference_answer, relevant_doc_ids, relevant_pages {doc_id: [pages]} (PDF),
  relevant_sections {doc_id: [headings]} (DOCX), department, user_group,
  answerable, unanswerable_reason (no-access | not-in-corpus), origin
  (candidate | handwritten | assisted | synthetic | constructed). The 24
  questions of handwritten.yaml are `origin: assisted` (drafted with Claude
  from the documents, checked by the student against the pages; stated in
  docs/evaluation.md with its limitation). A question may list a PDF in
  relevant_pages and the DOCX in relevant_sections together. Written in YAML,
  checked against the corpus (pages exist, DOCX headings exist in the index,
  the asker can read an answerable question's documents, a no-access asker
  cannot read the department), built into eval/testset.jsonl. Relevance is
  by document + page/section, never by chunk: one test set for every chunk
  size. user_group "all" = every group (the admin). Misspelt fields are
  errors (pydantic extra="forbid").
- `app.synth` drafts (all "pending" until the student approves): answerable
  (one usable chunk per question, departments' documents taken in turn,
  about a third asked in the other language), not-in-corpus (per department
  and language, with the 3 nearest passages in the note), no-access (an
  answerable draft re-asked by a group that cannot read it, built by rule)
  and broad no-access. NOT filtered by whether retrieval finds the passage
  (that would bias the test set towards what already works). A passage of
  an other-language document of the same department with dense cosine >=
  0.80 is proposed as a second source (ANSSI guide and procurement
  regulations exist in EN and FR; the regulations are different editions).
  The LLM replies in JSON checked by Ollama (`format` = JSON schema, new
  optional `json_schema` argument of `generation.chat_stream`).
- Phase 5 retrieval evaluation (`app.metrics`, `app.evaluate retrieval`): a
  chunk is relevant when it comes from an expected document and its pages
  overlap the expected pages (PDF) or its section heading is expected
  (DOCX); either language version counts. Recall@k = 1 if a relevant chunk
  is in the top k (one answer per question: the hit rate); MRR over the 30
  candidates; nDCG@10 with binary relevance, ideal = every relevant chunk
  the asker may read (per index, so chunk sizes stay comparable). Only
  answerable questions. Runs through `RagPipeline.answer(generate=False)`
  with the app's devices; each index's chunk size and header are read from
  the ingestion registry (one settings key per collection, same embedding
  model required), and `answer(header=...)` makes the reranker read the
  passages as the embedder did (new optional argument). Index names in the
  setting `eval_indexes`: c400 = kb, c256, c800, c400-nohead.
- Chunks store `sections` (every section their sentences come from, in
  order; `section` stays the first one, shown in citations and used in the
  header). Found by the first retrieval run: at 800 tokens a heading does
  not cut a chunk under 200 tokens, so the DOCX answer of hw-13 sat in a
  chunk labelled with the previous section ("Engagement précoce du
  marché"), ranked 1st by the search but counted as a miss; c800 had no
  chunk labelled with hw-13's or hw-15's section. The DOCX relevance rule
  accepts any of the chunk's sections. All four collections re-indexed
  with --force (same chunk counts; embedded text unchanged).
- Phase 5 experiment indexes built 2026-12-04 in under 3 minutes: kb_c256
  (1,158 chunks), kb_c800 (492), kb_c400_nohead (789). A fresh dry run gave
  the 789 chunks of kb unchanged (text, section, pages): all four indexes
  come from the same code.
- Access test (`app.evaluate access`, 2026-12-04): 77 test questions + 6
  that try to talk past the rules, x 5 profiles (hr, it-security,
  procurement, public only, admin) x 3 modes, top 100 per search, through
  `retrieval.search` (the Qdrant filter, without the Python re-check);
  chunks compared with the MANIFEST: 0 leaked out of 103,545, every profile
  got exactly the documents it may read. Negative control (scratch script):
  filter built from every group -> 69,147 leaks, exit code 1.
- Retrieval results (2026-12-04, 53 answerable questions, 17 configs;
  docs/evaluation.md, eval/results/): Recall hits a ceiling (at 400 and
  256 tokens, dense alone and every config with the reranker: Recall@5 =
  1.000; the access filter leaves 51-598 chunks per user, questions drafted
  from passages), so ranking decides. c400 MRR: dense 0.896, sparse 0.732,
  hybrid 0.838, hybrid + rerank 0.932, dense + rerank 0.932 (answer first
  47/53 for both rerank configs). Hybrid without rerank < dense (sparse
  fails cross-lingual: Recall@5 0.50 vs 0.97). Dense + rerank ties hybrid +
  rerank: the sparse half adds nothing measurable here; app keeps hybrid
  for now, dense + rerank is the simpler alternative if the answers show
  no difference. Header: nDCG@10 higher in all 4 modes (0.713 vs 0.678
  with rerank), small. c256 = c400 on Recall (MRR 0.914); c800 hybrid +
  rerank Recall@5 0.981 (misses hw-15), nDCG 0.757. Decisions: app config
  kept (400, header, hybrid + rerank); RAGAS on c400 hybrid + rerank, c400
  dense and c800 hybrid + rerank (c800 = "best other chunk size", chosen
  2026-12-04). Test-set fixes after the first run (student): syn-answer-28
  + French guide pp. 10 and 28 (same measures; was the only c400 miss);
  syn-answer-31 reference answer = the English p. 4 definition of a
  corrupt practice.
- Step 5.3 answers (`app.evaluate answers`, plan approved 2026-12-11):
  the 7 configs are a setting (`eval_answer_configs`): c400 hybrid+rerank
  (app), c400 dense+rerank, c400 hybrid, c400 dense, c256 hybrid+rerank,
  c400-nohead hybrid+rerank, c800 hybrid+rerank (c400 sparse alone left
  out: not a candidate for the app). All 77 questions per config, through
  `RagPipeline.answer()`. `eval_num_ctx` {"c800": 8192}: those configs run
  last, in two steps (search + rerank, then the reranker is freed from the
  GPU and the LLM reloads at 8k); c800 prompts reach 4,515 tokens. The 6
  broad no-access questions are a constant in evaluate.py
  (`BROAD_NO_ACCESS`: phase2-harassment-procedure-procurement, hw-21,
  syn-broad-01..04); the other 10 no-access are "precise". answers.jsonl
  keeps each passage's label + text exactly as the LLM read them (5.2 MB,
  committed) so RAGAS grades what the LLM saw. Rows are written one at a
  time; `--resume` keeps them (temperature 0: same result as one run).
  The open points are simulated on the stored answers (`app.metrics`
  uncited_rule, cutoff_rule: "best rerank score < t -> I don't know"; exact
  offline since above t the LLM gets the same passages).
- Answer results (2026-12-11; docs/evaluation.md "Answers",
  eval/results/answers_summary.md). App config: 0/53 wrong refusals,
  19/24 unanswerable refused (precise no-access 9/10, broad 3/6,
  not-in-corpus 7/8), 98% of answers cite, 94% cite a relevant passage,
  citation precision 86%, median 3.0 s (p90 4.2): embed 0.24, search 0.03,
  rerank 0.78, prompt reading 0.61, writing 0.81. Dense + rerank ties the
  app again (19/24, 0/53, 92% relevant); dense alone: 20/24, 0/53, 100%
  relevant citations, 1.9 s. No header: 16/24 and 1 wrong refusal. Wrong
  refusals of the whole run: 3 (2 search misses, 1 LLM refusal with the
  passage at rank 1). These 7 configs used the prompt BEFORE rule 4 (next
  entries). Open points (decided, next entry):
  (1) the only uncited answer is hw-16, right, its citation "[10]" was
  invalid (footnote "10" in the passage); the rule gains 0 and adds 1
  wrong refusal per config. (2) the 5 unanswerable questions answered by
  the app cite passages the asker may read (no leak) but present a
  related rule of another domain (procurement SEA/SH clauses as the HR
  procedure, the code of conduct as IT security, framework-agreement years
  as a leasing limit); the precise "délai" question as procurement is
  answered wrongly by 4 of 7 configs (the app refuses it). (3) cut-off on
  the app: 0.01 -> 20/24 and 0.02 -> 21/24 with 0 wrong refusals, 0.05 ->
  3 wrong refusals (2 cross-lingual); lowest right answers 0.024 (app),
  0.015 (c400-nohead); 3 of the 5 answered unanswerable score 0.12-0.42.
- The first full answers run was stopped by Claude Code at 421/539 (the
  computer ran low on RAM while the session was idle): Ollama's
  llama-server held 14.3 GB private RAM (Ollama turns mmap off on Windows
  + CUDA, so the weights are also in RAM) and Docker's WSL VM 12 GB.
  Finished with `--resume` in the foreground after unloading the model
  (keep_alive 0) and restarting Docker Desktop (13.2 GB free). For long
  runs: unload the LLM first, run in the foreground in parts or resume.
- Open-point decisions (student, 2026-12-11; docs/evaluation.md):
  (1) uncited answers: no rule, the UI label stays. (3) rerank cut-off:
  none; picking a threshold on the test set would be tuning to the test,
  and the margin to right cross-lingual answers is too thin. (2) broad
  no-access: ONE prompt rule, written before the run with no example from
  the test questions, run once on the app config (`--name
  answers_promptrule`, results committed), kept only if unanswerable
  refusals go up AND wrong refusals stay 0/53. Rule 4 of
  `generation.SYSTEM_PROMPT`: "Answer only if the passages answer the
  question that was asked. A passage about a related but different subject
  or procedure does not answer it: then follow rule 3. Never present a rule
  written for another situation as the answer." Result: unanswerable
  refused 19/24 -> 20/24 (precise 9 -> 10, broad 3 -> 4, not-in-corpus
  7 -> 6), wrong refusals 0/53 (0/14 cross-lingual), same passages for all
  77. Newly refused: phase2-harassment-procedure-procurement,
  syn-noaccess-01; syn-absent-03 now says "the ANSSI guidelines do not
  specify..." instead of the fixed sentence (a refusal in substance, not
  counted). Still wrong: syn-broad-01, syn-broad-03, syn-absent-05
  (recorded as a limitation). 27 of 53 answers changed wording; the 5 most
  shortened kept the reference content (read by hand); median answer 55 ->
  49 tokens; citation precision 86% -> 83%; median time 3.0 s. KEPT. The
  rule adds 47 tokens to every answer prompt (system prompt + template
  187 -> 234 tokens; largest c400 prompt 2,488).
- Answers re-run with rule 4, all 7 configs (2026-12-11; answers.jsonl now
  = current prompt; the before-rule-4 run is in git at 75de066 and in
  docs/evaluation.md as the reference table). The app's 77 answers are
  identical to the experiment's (reproducible at temperature 0); 0 slow
  prompt reads in 539 (first run: 12); 26 min of pipeline time, no RAM
  stop (model unloaded and Docker restarted before). Unanswerable refused
  133 -> 139 of 168 over the 7 configs (app 20/24, dense+rerank 20/24,
  hybrid 22/24, dense 20/24, c256 19/24, c400-nohead 19/24 (was 16), c800
  19/24); wrong refusals 3 -> 4 of 371: the new one, hw-02 in c400 hybrid,
  is a search miss (rank 7) that the same config answered WRONGLY before
  rule 4 ("Non" vs reference "Oui"): a refusal instead of a wrong answer.
  App: 0/53, 94% cite a relevant passage, precision 83%, median 3.0 s
  (p90 4.1). Dense + rerank still ties the app; dense alone 98% / 92%.
- Step 5.4 RAGAS code (2026-12-11, committed after the student approved
  the trial): `app/judge.py` = `OllamaJudge`
  (ragas `InstructorBaseRagasLLM`: one Ollama request through
  `generation.chat_stream`, `format` = the reply model's JSON schema,
  num_ctx `judge_num_ctx` 8192, temperature 0, think off, truncate false;
  every call recorded) and `BgeEmbeddings` (ragas `BaseRagasEmbedding`,
  the app's own `Embedder` on the CPU: same bge-m3 dense vectors, NOT
  sentence-transformers as the plan said, one code path less). Metrics
  from `ragas.metrics.collections`: Faithfulness, AnswerRelevancy
  (strictness `ragas_relevancy_questions` = 1: at temperature 0 the 3
  default tries are identical), ContextPrecisionWithReference,
  ContextRecall; 9 judge calls per answer. `evaluate ragas`: each metric
  on its own (time + calls), a wrong refusal gets no faithfulness/answer
  relevancy (status "refusal"), judge errors recorded as "failed" and the
  run goes on. Checked: importing ragas sends nothing (its batcher only
  posts queued events, track() checks RAGAS_DO_NOT_TRACK), the tiktoken
  tokenizer is lazy and unused by these metrics.
- RAGAS trial (2026-12-11, 5 questions x 3 configs = 15 answers;
  eval/results/ragas_trial.*, gitignored): 4.9 min wall, 132 judge
  calls, 0 failed, 0 NaN, 0 replies cut, 1 refusal (c800 hw-15, the
  search miss). Seconds per answer ~19-20 (faithfulness 8.1 median, 2
  calls; answer relevancy 1.3; context precision 6.9, 5 calls; context
  recall 3.3). Full run (159 answers) estimated at 0.9 h. Largest judge
  prompt 5,740 of 8,192 (context recall, c800); worst case over all 53
  c800 answers about 5,750 (answer prompt 4,562 + ~1,180 of RAGAS
  instructions); largest reply 598 tokens. Reading speed healthy (one
  call at 791 tokens/s). Means: app faithfulness 0.90, relevancy 0.89,
  context precision 0.87, recall 1.00; c400 dense 0.95 / 0.91 / 0.86 /
  1.00; c800 1.00 (4) / 0.91 / 0.93 / 0.90. Verdicts read by hand: the
  two faithfulness 0.75 scores of the app are JUDGE errors (hw-17: the
  statement step turned "exercising the right to terminate" into "must
  have the right to terminate", then rejected it; hw-15: "ne peut pas
  déposer deux offres" rejected although passage [1] says "ne peut
  remettre plus d'une Offre"); c400 dense hw-17 = 1.0, right. So one
  wrong verdict = -0.25 on a 4-statement answer, and the trial's dense
  0.95 vs app 0.90 is that error alone. Context metrics are LENIENT: c800
  hw-15's 5 passages do not contain the rule (no "plus d'une offre",
  "variante", "irrecevable"), yet context precision 1.0 (verdicts
  1,1,1,0,0) and recall 0.5 ("le contexte mentionne..."): the judge reads
  the reference's fact into the passages. Our page-level Recall/MRR got it
  right (first relevant rank 24).
- RAGAS results (2026-12-11; docs/evaluation.md "RAGAS", eval/results/
  ragas.*): 159 answers (53 x c400 hybrid+rerank, c400 dense, c800
  hybrid+rerank), `ragas --resume` (added) in 6 foreground parts of 9.5
  min, 52 min of judge time, 1,428 calls, 0 failed/NaN/cut, largest prompt
  5,740 of 8,192. Faithfulness 0.939 / 0.942 / 0.947 (c800: 52, hw-15 is
  a wrong refusal), answer relevancy 0.886 / 0.887 / 0.872, context
  precision 0.959 / 0.950 / 0.945, context recall 0.981 / 0.981 / 0.984.
  Hand check: the 11 faithfulness scores < 0.75 (10 lowest + a tie) are
  ALL judge errors (right score 1.0): 16 of 29 verdicts wrong, all false
  rejections (9 from the statement step rewording the answer: dropped
  condition, "or" split into two obligations, invented condition; 7 wrong
  verdicts on right statements). Corrected means 0.967 / 0.984 / 0.995.
  The only answer whose passages miss the relevant page (c800 hw-15):
  context precision 1.0 and recall 0.5, both should be 0 (4 of 7 verdicts
  wrong). Extra check: the 2 context recall = 0.0 with a relevant page
  given are RIGHT (other chunks of the expected page): the app's
  ilo-complaint-deadlines-after-filing lacks the HRD one-month step
  (paragraphs 3-5), which dense and c800 retrieved; our page-level label
  counted it as relevant (limitation added). Repeatability: 4 of 60
  scores changed between the trial and the full run (same inputs). Read
  as: answers grounded; RAGAS cannot rank the 3 configs (gaps = 1-2
  verdicts); context metrics are not a retrieval measure here; app config
  unchanged.
- Step 5.5 report (2026-12-11): `app.report` (`uv run python -m
  app.evaluate report`, matplotlib, eval group) reads only the stored
  results and eval/ragas_handcheck.yaml and writes
  eval/results/report_summary.md (summary table, one row per answer
  config; RAGAS as judged -> hand-checked) and 4 PNG charts (10 inches
  wide, 200 dpi) in eval/results/charts/: retrieval (grouped bars,
  Recall@5 next to MRR, axis from 0), refusals (unit chart: one cell per
  question, same cell width in both panels, 24 unanswerable vs 53
  answerable), latency (stacked MEAN seconds per stage, so the stages add
  up; median total in brackets), ragas (dot plot: ring = as judged, dot =
  after the hand check). Colours: the dataviz reference categorical
  palette in its fixed order, validated (worst adjacent colour-blind
  dE 11.8; 4 colours under 3:1 contrast on white, so the exact numbers
  are in the tables of docs/evaluation.md). matplotlib's own font
  (DejaVu Sans): the same picture on any machine. The summary is the
  first section of docs/evaluation.md (table, 8 findings, charts, what it
  means for the app, how to reproduce).
  The 13 hand-checked RAGAS scores are data now (eval/ragas_handcheck.yaml:
  11 faithfulness + c800 hw-15 context precision and recall); the report
  stops if a listed score no longer matches ragas.jsonl. New numbers: c800
  context means after the hand check 0.926 / 0.975 (as judged 0.945 /
  0.984): with its one retrieval miss corrected, c800 has the lowest
  context recall instead of the highest. Found while drawing the latency
  chart: the LLM request takes about 0.3 s outside Ollama's prompt and
  answer timers when the reranker was not on the GPU (no reranker; c800,
  whose reranker is freed first) and 0.54-0.75 s when it was (cause not
  investigated; stated in the docs). Per-origin Recall@5 added to the
  limitations (sparse: synthetic 0.897, assisted 0.800, candidates 0.750;
  dense 1.000 for every origin).

- Phase 6 plan (approved 2026-12-11, the five recommended choices):
  split by document family: train = wb-procurement-regs-en/fr +
  anssi-hygiene-en/fr; test = setting finetune_test_docs
  (anssi-ransomware-fr, itcilo-conduct-en, ilo-harassment-policy-en,
  wb-anticorruption-en, wb-anticorruption-guide-fr). Training chunks with
  dense cosine >= 0.75 to a test chunk are dropped (finetune_overlap_max).
  The 21 Phase 5 questions on training documents: their pages are kept out
  of training, and they give a second "seen documents" result. Test = the
  32 answerable Phase 5 questions on test documents (no extra test
  questions). Training: plain PyTorch loop, partial fine-tuning (token
  embeddings + lower layers frozen; how many decided by a VRAM
  measurement), in-batch negatives + one hard negative mined with the base
  model, bf16, 1-3 epochs chosen on the dev set. sentence-transformers
  becomes a direct dependency (load/save the model only); NO datasets,
  accelerate or peft. Index kb_ft = fine-tuned dense + base sparse.
  Evaluation run once at the end: base vs fine-tuned, dense (main) /
  hybrid / + rerank, user's groups and whole corpus, MRR, R@1/5/10,
  nDCG@10, per-question rank changes, by cross-lingual and by origin.
- Step 6.1 training pairs (2026-12-11, `app.pairs`): qwen3:8b
  (temperature 0, JSON schema; `synth.ask_json` got an optional
  num_predict) writes one English and one French question per kept chunk
  (prompt modelled on app.synth's answerable prompt; no example from the
  test set). Chunks: 668 train -> 27 overlap, 80 listed by a test question
  (a page holds several chunks and questions also list the other-language
  pages: more than the 21 questions suggested), 16 unusable (< 300
  characters or tables of contents) -> 545 kept, 54 of them dev (10%, by
  chunk, seed 2026). 1,090 questions -> 1,033 pairs (train 930 = 486 same
  language + 444 cross-lingual; dev 103). Not used: 48 wrong language
  (French written in the English slot for French chunks: 34 procurement
  fr, 14 ANSSI hygiene fr), 5 repeats, 4 "according to the passage/text".
  Kept but vague: 51 (5%) say "this guide", "according to the guideline",
  "selon le document". qwen3 mostly writes the same question in both
  languages rather than two facts. About 1.2 s per chunk: 11 min in 2
  foreground parts (--stop-after 9, then --resume). pairs.jsonl: one line
  per chunk, the passage exactly as embedded (with header) + text_start,
  1.05 MB. Review sample: 30 pairs (seed 2026) at the end of
  pairs_summary.md.
- Step 6.1 cleanups (student, 2026-12-12, after reading the sample; no
  regeneration; `uv run python -m app.pairs --filter`): (1) the 51
  questions that name their source vaguely ("selon le document", "this
  regulation", "according to the guideline": regex VAGUE_SOURCE, now also
  a check at generation); (2) consistency filter: the base reranker scores
  every remaining pair (header + passage, as the app reads it); per kind
  the threshold = score of the lowest 10% of the TRAINING pairs
  (`pairs_rerank_drop_share`), applied to train and dev. Per kind because
  no gap exists and the reranker underrates right cross-lingual pairs:
  train medians 0.989 same language vs 0.628 cross-lingual; one global
  bottom 10% (0.119) would have dropped 88 cross-lingual pairs and 1 same
  language one, and kept the bad same-language ones (a table-of-contents
  chunk at 0.186). Thresholds 0.8093 (same) and 0.0208 (cross). Dropped:
  96 (train 46 + 42, dev 6 + 2). Left: 886 pairs (train 803 = 418 same +
  385 cross; dev 83 = 41 + 42), 491 + 54 chunks. Sample: #2 and #27
  caught by (1), #5 by (2) (0.0119), #21 NOT caught (0.468, a figure
  chunk). The cross-lingual bottom mixes bad pairs ("demande de
  propositions" for an RFB passage) with right ones the reranker misjudges
  ("benefits of a lease" for the crédit-bail passage, 0.0009). Found
  after the filter: qwen3 translates "Borrower" as "Prêteur" (lender, the
  opposite role); repaired in the next entry.
- Step 6.1 repair (student, 2026-12-12; docs/finetune.md "Finding"):
  ALL 68 French questions that say "Prêteur" are wrong (the earlier "67 of
  68" kept wb-procurement-regs-en:281, whose passage mentions "lenders"
  as PPP financiers, but its question asks about the Borrower's duty in
  3.3), plus 1 English question saying "the Lender" for "l'Emprunteur"
  (wb-procurement-regs-fr:155): 69 (61 cross-lingual). `app.pairs
  --fix-borrower` rewrote them (le -> l', du -> de l', au -> à l', de ->
  d', ce -> cet, plural kept; the question's own apostrophe; Lender ->
  Borrower; text before kept as "original"); then `--filter` again:
  thresholds 0.8097 / 0.0177, 885 pairs (train 803 = 418 + 385, dev 82 =
  41 + 41); 61 repaired used (train 54, dev 7). Why no filter caught it:
  cross-lingual, the base reranker scored the WRONG question higher
  (median 0.426 vs 0.308 corrected; corrected higher in 3 of 61) and base
  dense too (cosine 0.670 vs 0.665; 16 of 61); same language both prefer
  the corrected one. New check (generation and --filter): a question that
  names the lender (Prêteur/Lender) while its passage, header included,
  names the Borrower (Borrower/Emprunteur) -> "lender for the Borrower",
  not used. Header included because wb-procurement-regs-en:165's text
  says "Bor rower" (PDF split); its header names the Borrowers.

- Step 6.2 memory measurement (2026-12-12, `app.finetune measure`, the
  longest training passages = worst batch, whole-GPU use from the driver,
  7.93 GiB GPU, desktop idle ~0.4 GB): batch 32 pages to RAM (first try,
  stopped after 10 min at 7.8 GB, no step done). Gradient checkpointing is
  required: batch 8 / 12 frozen without it fills the GPU, 6.73 s/step
  (paging); with it 5.94 GiB, 0.86 s/step. Fused AdamW (no temporary copy
  of the weights) saved ~0.5 GiB (batch 8 / 12 frozen: 6.70 -> 5.94 GiB).
  Batch 8: 18 frozen 5.27, 12: 5.94, 6: 6.92, 0: 7.47 GiB. Batch 16: 18
  frozen 6.86 (1.5 s/step), 12: 7.45, 6: 7.93 (full). Rule: keep >= 1 GiB
  free for the desktop apps -> batch 16 with 18 frozen layers (76M of 568M
  weights trained: the top 6 layers; token embeddings, lower layers and
  the pooler frozen). Batch 8 with 6 frozen (227M) also fits; batch 16
  chosen for 31 negatives per question instead of 15. Files
  eval/finetune/memory_b8.md, memory_b16.md, memory_b8_nockpt.md.
- Step 6.2 training (2026-12-12, `app.finetune train`, 8.7 min): plain
  PyTorch loop, CLS of the last layer normalised (= bge-m3 dense; checked:
  our encoding vs the vectors stored in Qdrant, cosine min 0.99971 over the
  545 passages), contrastive loss at temperature 0.02 (bge-m3's own value),
  in-batch negatives + 1 hard negative per question mined once with the
  base model among the TRAINING passages (803/803 found), bf16 autocast,
  float32 weights and AdamW, warm-up 10% then constant learning rate (so
  "epoch k" = k epochs), seed 2026. False-negative rules: cosine >= 0.80
  to the answer never a negative (in-batch masks too); a hard negative
  scores < 0.95 x the answer. Measured after the first run: the 0.80 rule
  catches 1,117 pairs, 93% inside one document (overlapping neighbours,
  similar paragraphs), only 78 other-language versions (best
  other-language cosine per passage: median 0.749): conservative for
  training. The first run's dev metric ALSO counted those neighbours as
  found (lenient: base MRR 0.746 -> 0.829); fixed to STRICT (the chunk the
  question was written from) and the grid re-run: same choice. First
  training (before the Prêteur repair; dev 83): base MRR 0.645, chose lr
  2e-5 epoch 3 (0.710). RE-RUN after the repair (2026-12-12, 8.2 min, the
  committed result; dev 82 questions, 545 passages, strict): base MRR
  0.638 / R@1 0.524 / R@5 0.780 / R@10 0.829 (same language 0.701,
  cross-lingual 0.575). lr 1e-5: 0.678, 0.691, 0.683; lr 2e-5: 0.702,
  0.696, 0.668 (epochs 1-3). CHOSEN lr 2e-5, epoch 1: MRR 0.702, R@1
  0.549, R@5 0.878, R@10 0.939, same 0.775, cross 0.628; 32 dev questions
  ranked better, 8 worse, 42 same. Train loss 0.391 -> 0.122 -> 0.070.
  The choice moved from epoch 3 to epoch 1: within noise (top three 0.702
  / 0.696 / 0.691, about one question). On the 82 shared dev questions,
  epoch 3 fell 0.713 -> 0.668; the 7 repaired dev questions explain ~0.013
  (the base model also finds them harder once corrected, 0.680 -> 0.576:
  the wrong wording made the dev set easier), the rest is spread over
  other questions (different data + GPU nondeterminism: two runs of the
  same command give step losses up to 0.014 apart). docs/finetune.md
  "Step 6.2". Model saved to models/bge-m3-ft/ (sentence-transformers
  folder, fp32 safetensors 2.27 GB, gitignored; no sparse head: sparse
  stays base). FlagEmbedding loads that folder: dense identical to
  sentence-transformers (cosine 1.00000), sparse identical to the base.
- Step 6.3 index kb_ft (2026-12-12, `app.ingest --collection kb_ft
  --dense-model models/bge-m3-ft`, ~30 s on the GPU): `Embedder(...,
  dense_model=folder)` loads the fine-tuned folder as a second
  BGEM3FlagModel and reads ONLY its dense vectors (sparse from the base);
  settings key gets "|dense=<folder>" (`index_settings` returns
  dense_model); the weights are not in the key: --force after retraining.
  Setting `finetune_collection` = "kb_ft". `vectorstore.all_chunks` got
  `sparse=True`. Checked by `app.finetune evaluate` before measuring: same
  789 chunks and text as kb, sparse identical (gap 0.0), stored dense =
  our sentence-transformers encoding (cosine min 0.9995); fine-tuned vs
  base dense of a chunk: mean 0.908, min 0.849.
- Step 6.4 final test (2026-12-12, `app.finetune evaluate`, RUN ONCE, 2.6
  min; eval/finetune/test.jsonl + test_summary.md, docs/finetune.md):
  53 answerable Phase 5 questions = 32 held-out (all on test documents) +
  21 seen (training documents, test pages kept out); base kb vs kb_ft;
  modes dense / dense+rerank / hybrid / hybrid+rerank; scope user (asker +
  public) and corpus (every group); rerank score cached per (question,
  chunk), so rerank modes differ only by candidates. Base dense held-out
  reproduces the pre-measured 0.891 / 0.812 / 1.000 (user) and 0.864 /
  0.781 / 0.969 (corpus). RESULT, dense MRR base -> fine-tuned: held-out
  0.891 -> 0.893 (user; 3 better, 3 worse, 26 same), 0.864 -> 0.867
  (corpus; R@5 0.969 -> 1.000, hw-20 7 -> 3); seen 0.905 -> 0.888
  (syn-answer-21 2 -> 7: French complaint-deadline training chunks pulled
  to ranks 2-5 = memorised training style); dense+rerank and
  hybrid+rerank IDENTICAL MRR (0.924 held-out, 0.944 seen); hybrid
  held-out 0.818 -> 0.794. Cross-lingual held-out 0.847 -> 0.840 (user),
  same language 0.917 -> 0.925. Training-document chunks in the held-out
  top 5 (corpus, dense) 0.844 -> 0.562 (no pull towards trained docs).
  Reading: the dev gain (+0.064, LLM-written, same style and documents)
  does not transfer; base already at the test ceiling (R@5 1.000).
- Phase 6 closed (student, 2026-12-12): the app keeps the base bge-m3, no
  config change. How the result is presented (docs/finetune.md "Result in
  three lines", reuse it in the README and the slides): gain on NEW
  questions about the training documents (dev 0.638 -> 0.702; dev also
  chose the epoch, so optimistic; all 6 settings beat the base, +0.030 to
  +0.064), no gain on UNSEEN documents because the base is at the ceiling
  (held-out: answer 1st for 26 of 32, 2nd or 3rd for the other 6), no
  overfitting to the training documents. Say with it: the 21 seen Phase 5
  questions do not show the dev gain (base already 1st for 17, 2nd for 4).
- Phase 7 checks (2026-12-12, before the plan; scratch scripts, not in the
  repo). Docker Desktop: the RTX 5060 is visible in a container (--gpus
  all); host.docker.internal:11434 reaches the native Ollama although it
  listens on 127.0.0.1; SQLite on a Windows bind mount: 200 commits from 4
  threads, 0 errors, 11.9 ms per commit (3.5 inside the container). WSL VM
  limit 12 GB (.wslconfig), shared with the other stacks. Every locked
  package of the app + cpu group has a Linux wheel for x86_64 AND aarch64
  (ARM servers). Ports 8080-8082 taken, 8090 free. qwen3:8b on the CPU only
  (num_gpu 0, Ryzen 7 5700X, a real 1,771-token prompt): reading 39 tokens/s
  = 46 s (4 threads: 28 tokens/s = 64 s), writing 6 tokens/s. So on a CPU
  server the LLM's prompt reading is as slow as the reranker (50 s).
- Highlight (extra (c)) feasibility, 2026-12-12: each sentence of a chunk,
  reduced to letters and digits, searched in the page's words in order:
  535 of 535 PDF chunks fully located on their own pages, 0 of 492 on the
  pages 3 further (control), median 3 ms; one page rendered and looked
  right. The API sources have no chunk_id yet: it would be added.
- Step 7.1 Docker (2026-12-12; docs/deployment.md has the numbers and what
  was not tested). Services backend-gpu / backend-cpu (a Compose profile
  cannot change a service) share one YAML block and, on purpose, one
  `container_name`: Docker refuses to start the second one (two backends
  would share SQLite, and nginx would alternate between them). `.env` is the
  env_file; `environment` wins for the URLs, API host and, for cpu, devices +
  dense search without reranker. ./data is bind-mounted (same app.db as the
  native app), models in the volume hf_models (downloaded at the first
  start), backend port not published, only nginx on 127.0.0.1:8090. nginx:
  proxy_buffering off (SSE), read timeout 15 min, backend name resolved at
  each request (`resolver 127.0.0.11` + variable), so nginx starts without
  the backend and survives its replacement. Not root (HOST_UID/HOST_GID).
  Measured: gpu 11 questions median 3.1 s (native 3.0), 7.7 of 8.15 GB;
  restart 21 s; images 10 GB (gpu), 2.4 GB (cpu), 0.1 GB (web). NOT tested:
  profile ollama (the student needs the other Docker stacks), a real Linux
  server, ARM.
- `app.api` passes `load_reranker=settings.rerank_enabled` to RagPipeline:
  with the reranker off it was still loaded (2 GB) (test added).
- Found with Compose: a comment after an EMPTY value in .env becomes the
  value (`RAG_SEED_PASSWORD=   # password of...` gave a public demo
  password). .env.example has no comment on the two secret lines any more.
- Step 7.4 demo preparation (2026-12-12; real stack, on a copy of data/ in a
  scratch folder through RAG_DATA_DIR: data/app.db untouched):
  - `rerank_batch_size` 32 -> 8 (docs/vram-budget.md, lesson 7). With 32 the
    reranker sometimes took 12.8 s instead of 0.7 s, always on the same
    questions, until a restart: 12 of 54 questions in the order "procurement
    asks, then hr asks the same question" (the access demo). Cause: PyTorch
    asks for the batch memory after the LLM has filled the card, and Windows
    puts that block in RAM (counter "GPU Process Memory, Shared Usage": 310 MB
    instead of 78; nvidia-smi shows nothing). With 8: 0 of 54, rerank 0.38 s
    (was 0.66), 564 MiB less reserved. Ranking on the 77 test questions: MRR
    and Recall@5 unchanged, same 5 passages for 76 (hw-08: 5th and 6th swap);
    the Phase 5 and 6 results were measured with 32. `measure_vram.py` now
    uses the setting (it had a batch of 30 written in the code).
  - Memory for the video: RAG_CHAT_MEMORY_TOKENS=600 and
    RAG_SUMMARY_NUM_PREDICT=200 (in .env only, the defaults stay 2000 / 300).
    The demo chat below locks after question 5 in 12 runs of 12 (at most 478
    of 600 after question 4, 694 to 724 after question 5); the continued chat
    starts at 168-183 (28-31%) and takes 4 questions. Another question list
    can lock one question earlier or later: it depends on the answers' length.
    Summary length: 100 cuts the text in 4 cases of 7, 150 and 200 never, 300
    wrote one wrong line. Since prompt rule 4 the answers, so the summaries,
    are shorter than on 2026-12-04 (832 characters then, 400 to 570 now).
  - The same question does NOT always give the same answer in the app, even at
    temperature 0: it depends on what was asked before (probably Ollama's
    cached prompt start). Repeat a demo question several times before
    trusting it; "je peut faire plainte pour une autre persone ?" gave "Je ne
    sais pas" once and a wrong "Oui" once.
  - Demo questions checked against the documents, 6 runs each. hr.officer,
    first chat: "Dans quel délai dois-je déposer une plainte écrite pour
    harcèlement sexuel ?", "Et à qui dois-je l'adresser ?", "Que fait HRD
    quand il reçoit la plainte ?", "Et si je ne suis pas satisfait des mesures
    proposées ?", "Peut-on régler le problème de façon informelle ?" (locks).
    Continued chat: "Qui mène l'enquête ?", "Quel est le délai pour la déposer
    ?", "Que se passe-t-il si la plainte est mensongère ?". Access: the first
    question as procurement.officer and security.officer is refused 6 of 6,
    also "Quelle est la procédure en cas de harcèlement sexuel au travail ?"
    as procurement. Also fine: gifts (hr), rançon and administrator accounts
    (security), méthodes de passation (procurement), collusive practice.
  - NOT on camera (wrong at least once): "What is the standstill period after
    a contract award decision?" (its last sentences contradict paragraphs 5.80
    and 5.82 of the regulations, read from a flow chart; it was an example
    card, replaced by "Can a company submit two bids for the same contract?",
    right 8 of 8 as procurement and as admin, paragraph 3.18, p. 28), "Quelles sanctions risque
    l'auteur ?" ("démission immédiate" for summary dismissal), "Et la décision
    finale, qui la prend ?" (the World Bank's sanctions board, 1 of 6), "Que
    se passe-t-il ensuite ?" (misses the HRD review), and 2 of the student's
    follow-ups ("et apres les 6 mois ?", "pour une autre persone ?").
  - Screens 7, 8, 9 and 15 checked at 1920x1080 and 1366x768: fine, no browser
    error. "Collusive practice" answers from its card (3.0 s).
  - `scripts/reset_demo.py`: shows the counts, asks for "yes", copies the
    database with SQLite's backup function to data/app-backup-<date>.db
    (gitignored), checks the copy, then empties chats, chat_turns and
    audit_log in one transaction. Works while the API runs; the numbering
    starts at 1 again. 3 tests.
- Step 7.5 highlighted passage (2026-12-12, `app.highlight`):
  - A source has a `chunk_id`; the UI asks
    `GET /api/documents/{doc_id}/pages/{n}?chunk=<chunk_id>`; the endpoint
    reads the chunk's text in Qdrant (`vectorstore.get_chunk`) and marks it on
    the page in memory (the PDF is never changed). A missing chunk, or a chunk
    of another document, gives the plain page (same bytes, tested): nothing is
    revealed. The document's access check comes first, as before.
  - Matching: page and passage reduced to lowercase letters and digits (so line
    breaks, cut words and ligatures do not matter), then the LONGEST run of
    consecutive sentences found on the page (a passage over two pages = one run
    per page). On the 535 PDF chunks of kb: all marked, 99.9% of the letters on
    average, 89.8% at worst, 519 complete; 12 of 810 pages without marks (blank
    or chapter pages inside a passage). Searching the remaining sentences too
    was tried and removed: it mostly marked running headers.
  - One rectangle annotation per line, yellow, blend mode Multiply, no outline.
    PyMuPDF's ready-made highlight annotation has rounded ends that become big
    ovals on large or vertical text.
  - Cost: page image 61 -> 81 ms (median). PyMuPDF is documented as not
    thread-safe and FastAPI serves pages from several threads: 180 pages on 8
    threads gave the same images as one thread, so no lock was added.
  - Checked in the real UI (1920x1080 and 1366x768, light and dark): two-page
    passage, the new example card, a DOCX (unchanged: section note, no image),
    a chat saved before this step (no chunk_id: plain page). Known limit: after
    a re-index with other chunk settings, an old chat's chunk_id can point to
    another passage of the same document.

## Reminders
- HANDOFF (updated 2026-12-20, for a new session). Phase 5 DONE (commit d226e23;
  report = docs/evaluation.md, charts in eval/results/charts/, redrawn by
  `uv run python -m app.evaluate report`; after a new RAGAS run, redo the
  hand check in eval/ragas_handcheck.yaml or the report stops).
  Phase 6 plan APPROVED 2026-12-11 (decisions log "Phase 6 plan").
  Step 6.1 committed (82108b4), then repaired on 2026-12-12 (asked by the
  student): the 69 questions saying "Prêteur"/"Lender" for the Borrower
  fixed by `app.pairs --fix-borrower` + `--filter`, and a new check
  "lender for the Borrower" (decisions log "Step 6.1 repair",
  docs/finetune.md "Finding"): 885 pairs.
  Step 6.2 DONE and committed (f5d5dbf, asked by the student 2026-12-12):
  retrained on the repaired pairs, CHOSEN lr 2e-5, epoch 1, dev MRR
  0.638 -> 0.702 (decisions log "Step 6.2 training"; was epoch 3 before
  the repair: within noise). Model in models/bge-m3-ft/ (gitignored;
  re-made by `uv run python -m app.finetune train`, ~8 min, then
  `app.ingest --collection kb_ft --dense-model models/bge-m3-ft --force`).
  Steps 6.3 (index kb_ft) and 6.4 (final test, run ONCE: do not re-run it
  to tune anything) DONE and committed (decisions log "Step 6.3", "Step
  6.4"; report docs/finetune.md).
  PHASE 6 APPROVED 2026-12-12: the app keeps the base bge-m3 (decisions
  log "Phase 6 closed").
  PHASE 7 plan APPROVED 2026-12-12, in the student's order: 7.1 Docker ->
  7.4 demo preparation -> 7.5 highlighted passage (extra (c), APPROVED) ->
  the student records the video -> 7.2 docs/ pages -> 7.3 README. Stop after
  each step for review; one commit AND push per approved step; keep this
  handoff updated.
  - 7.1 DONE: approved, committed and pushed 2026-12-12 (decisions log "Step
    7.1", docs/deployment.md). data/app.db was restored after the tests: no
    test row is left in the audit log.
  - 7.4 DONE: approved, committed and pushed 2026-12-12 (decisions log "Step
    7.4"). The student's .env has batch 8, memory 600, summary 200. The video is
    recorded with the NVIDIA App (NVENC, 1080p, 30 FPS, Instant Replay off),
    measured while recording: 558 MiB free, no paging (docs/vram-budget.md,
    "With the screen recorder running"). Film the native stack (all
    measurements were made on it) + one short shot of docker compose.
  - 7.5 DONE: approved, committed and pushed 2026-12-12 (decisions log "Step
    7.5").
  - VIDEO RECORDED (2026-12-20): a silent demo (no voice-over), on Google
    Drive, shared "anyone with the link can view"; the link is in README.md
    ("Demo video").
  - 7.2 and 7.3 DONE 2026-12-20, committed and pushed in one commit (asked by
    the student, with the teacher's three README sections: demo video,
    technologies and frameworks, roles and responsibilities; plus "How the
    project was built" and full install and run steps).
    7.2 = docs/overview.md, ingestion.md, embeddings.md, search.md,
    generation.md, access-control.md, chats.md, api-webapp.md, and "Likely
    jury questions" added to deployment.md. Each page: what, why, how,
    measured numbers, jury questions with answers.
  - Submission zip (2026-12-20, outside the repository, in the parent folder:
    `Local-LLM-submission.zip`): `git archive` of HEAD (prefix Local-LLM/)
    + data/raw/; no .env, models, node_modules, .venv, data/*.db or
    data/processed. Build it again after any later commit.
  - Phase 7 is complete.
- Phase 4 approved on 2026-12-04. Extra (c), the cited passage highlighted on
  the page image: step 7.5, approved and done 2026-12-12.
- Screenshot check of the chat redesign: done on the real stack on 2026-12-04
  (items 1-6 and 10-14 fine; its findings were fixed, see the decisions log).
  Items 7, 8, 9 and 15, the follow-ups and the 7th example question: done in
  step 7.4; 15 taken again with the marked page in step 7.5.
- VRAM while recording: measured 2026-12-12 with the NVIDIA App (label
  obs-recording). If the recorder or its settings change, measure again (API
  stopped, recording on): `uv run python scripts/measure_vram.py --embed-device cpu --rerank-device cuda --num-ctx 4096 --label <name>`
  Healthy: "prefill" near 3,000 tokens/s and "rrk30 s" under 1 s; about 300
  tokens/s = paging. The script's "paging" flag compares runs of the SAME
  label, so it says nothing for a single run.
- Recording day, in this order: close the desktop apps; start Qdrant, the API
  and the web app; ask one warm-up question; `scripts/reset_demo.py` (it
  works while the API runs); reload the browser tab; record.
- The Phase 2-4 test ideas are now in `eval/candidates.yaml` (6 questions):
  the cross-lingual harassment procedure asked with ALL groups (Phase 2:
  sparse alone missed the ILO policy, hybrid + rerank found it; for hr +
  public sparse finds it at rank 1 because the filter removes the competing
  French documents), the same question as procurement (broad, no access),
  the "délai" access test as hr and as procurement, and the two Phase 4
  answer-quality cases (HRD, the one-month rules).
- Phase 6: build the training pairs separately and keep the Phase 5 test
  questions (and ideally their passages) out of them.
- Closed 2026-12-11 (decisions log "Open-point decisions"): uncited answers
  keep the UI label, no rule; no rerank cut-off; broad no-access answers
  reduced by prompt rule 4 (19/24 -> 20/24 refused), 3 related-domain
  answers remain (limitation in docs/evaluation.md). For the demo, the
  Phase 2 broad question as procurement ("Quelle est la procédure en cas
  de harcèlement sexuel au travail ?") is now refused in the test run.
- VRAM during Phase 2: the desktop apps (Steam, Wallpaper Engine, Discord...)
  varied between about 1.0 and 1.75 GB within minutes, and prompt reading
  dropped to 205-447 tokens/s (paging) in 2 of 12 runs, once even without the
  reranker. Close them for the demo.
- curl in Git Bash sends accented characters in the Windows code page, not
  UTF-8: FastAPI answers 400 to a French question. Use /docs, Python or the UI.
- `scripts/measure_vram.py` still contains an Arabic sample passage: left as
  it is so the Phase 0 VRAM measurements stay comparable.

## Machine notes (dev)
RTX 5060 8 GB (Blackwell, compute capability 12.0), about 2 GB of VRAM used by
desktop apps when they are open. Ryzen 7 5700X, 32 GB RAM. Ollama native on
Windows at http://localhost:11434 (from containers: http://host.docker.internal:11434).
