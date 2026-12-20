# The API and the web app (Folio)

The FastAPI backend (`backend/app/api.py`, Phase 3) and the React web app
Folio (`frontend/`, Phase 4; the marked passage: step 7.5).

```powershell
uv run python -m app.api               # http://127.0.0.1:8100, interactive docs at /docs
npm --prefix frontend run dev          # http://127.0.0.1:5173, forwards /api to the API
```

## The API

| Endpoint | What | Who |
|---|---|---|
| `POST /api/auth/login` | username + password -> token | anyone |
| `GET /api/me` | profile and effective groups | logged in |
| `POST /api/ask` | question (+ chat id) -> the answer, streamed | logged in, own chat |
| `GET /api/chats`, `GET/PATCH/DELETE /api/chats/{id}` | list, open, rename, delete chats | owner only |
| `POST /api/chats/{id}/continue` | new chat starting from a summary | owner only |
| `GET /api/documents` | the documents I may read | logged in |
| `GET /api/documents/{doc_id}/pages/{n}?chunk=...` | a PDF page as a PNG, the passage marked | logged in + allowed |
| `GET /api/health` | Qdrant and Ollama status | anyone |
| `GET /api/audit` | audit log, newest first | admin; manager (own departments) |
| `GET /api/admin/users`, `/api/admin/documents` | users (never hashes), documents + chunk counts | admin |

**Streaming.** `/api/ask` answers with Server-Sent Events: the response stays
open and the server writes events as they happen, each one `event: <name>`
and `data: <JSON>`:
`chat` (always first: the chat id and title), `rewritten` (follow-ups), `token`
(a piece of the answer), `done` (the checked answer, the cited sources, the
chat memory, the audit id) or `error`.

**One question at a time.** A lock covers the whole question (rewrite,
search, rerank, answer): the 8 GB GPU budget was measured for one question.
Each question runs in its own thread and sends its events through a queue, so
it always finishes, writes its audit row and releases the lock, even when the
user closes the page. (The first version held the lock inside the response
generator; when a client left, the generator stayed paused and the next
question waited forever: measured, then fixed.)

**Startup.** The models are loaded once (embedder on the CPU, reranker on the
GPU, a warm-up run each), then the LLM is loaded into Ollama with the
questions' context size. One uvicorn worker: each worker would load its own
models, and the GPU cannot hold two copies.

**Page images.** PyMuPDF renders the page at 150 dpi. With `?chunk=`, the
endpoint reads the chunk's text in Qdrant and marks it (`app.highlight`):
page and passage are reduced to lowercase letters and digits (so line breaks,
cut words and ligatures do not matter), the longest run of the passage's
sentences found on the page is marked, one yellow rectangle per line. The PDF
file itself is never changed. A chunk of another document, or a missing one,
gives the plain page. A DOCX has no pages: 400.

## The web app

React 19, Vite 8, TypeScript, Tailwind CSS 4, shadcn/ui components (Radix).
No router, no data-fetching, Markdown, animation or SSE library; fonts are
bundled, so it works offline.

| Page | What it shows |
|---|---|
| Sign in | the form; in demo mode "Sign in all" signs in every demo user with the shared password |
| Chat | the chat list, the thread, the question box (departments searched, memory meter), the source panel |
| Records | admin: audit log, users, documents; manager: the audit log of their departments |

- **The answer stream** is read with `fetch()` and a stream reader
  (`lib/sse.ts`): the browser's `EventSource` can send neither a POST nor an
  Authorization header. `TextDecoder` with `stream: true` keeps an accented
  letter split between two network pieces whole (tested).
- **The answer is drawn as text, never as HTML** (`lib/answer.ts`): it is
  parsed into paragraphs, lists, bold and citation chips. Whatever a document
  or the LLM writes (`<script>...`) is shown, never run.
- **The source panel** shows the cited passage and, for a PDF, its page with
  the passage marked (arrows when it runs over two pages). The image is
  fetched with the token and shown from a blob URL (an `<img>` cannot send a
  header).
- **Sessions**: several accounts per tab, so the demo switches user in one
  click. Each account's token and profile are kept in `sessionStorage` (gone
  when the tab closes), never a password. Any 401 signs that account out.
- **One origin**: Vite (development) or nginx (Docker) serves the page and
  forwards `/api`, so the backend needs no CORS setup.

## Measured

| What | Result |
|---|---|
| API startup (models + LLM preload) | about 19 s; 7.65 of 8.15 GB of GPU memory used afterwards |
| "Délai" question as hr.officer | first word after 3.1 s, done after 3.8 s |
| "Je ne sais pas" as procurement.officer | 2.4 s |
| Page image | 61 ms, 81 ms with the passage marked (median) |
| Marking, all 535 PDF chunks | every one marked; 99.9% of the letters on average, 89.8% at worst |
| Tests | 185 backend (pytest: API, auth, retrieval, memory...), 21 frontend (vitest: stream reader, answer parser, formatters) |

The API tests use a fake pipeline built from the real search, filter and
citation code with an in-memory Qdrant, fake models and generated PDFs; they
fail when the access rule is broken on purpose.

## Likely jury questions

**Why FastAPI?** Typed requests (Pydantic), automatic interactive docs at
`/docs`, dependencies that check the token once for every endpoint, and
streaming responses.

**Why Server-Sent Events and not WebSockets?** The answer flows one way,
server to browser. SSE is plain HTTP (it passes through nginx with buffering
off) and needs no extra library on either side.

**Two users ask at the same time?** The second waits for the first (about 3 s
each). For real concurrency: a bigger GPU and an inference server that
batches requests; future work.

**How is cross-site scripting prevented?** The answer is never inserted as
HTML: React draws it as text, and only our parser decides what is bold or a
chip.

**Why `sessionStorage` and not `localStorage`?** The tokens disappear when
the tab closes and are not shared with other tabs.

**How does the mark find the passage on the page?** The chunk keeps its text
and pages but not the positions of its words, and cleaning changed the text.
Comparing letters and digits only makes both texts the same again; PyMuPDF
gives the rectangle of every word.
