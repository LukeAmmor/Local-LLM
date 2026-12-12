"""The web API (FastAPI): login, questions with streamed answers, sources, audit log.

Run:   uv run python -m app.api     (serves on settings api_host:api_port, 127.0.0.1:8100)
Docs:  http://127.0.0.1:8100/docs   (try it: "Authorize" with a token from /api/auth/login)

Endpoints (all under /api, so the Phase 4 UI's dev server forwards a single prefix):
  POST /api/auth/login                     {username, password} -> token   anyone
  GET  /api/me                             profile and effective groups    logged in
  POST /api/ask                            {question, chat_id?} -> streamed answer   logged in (own chat)
  GET  /api/chats                          my chats, latest question first logged in
  GET  /api/chats/{id}                     a chat: turns, summary, memory  owner only
  PATCH  /api/chats/{id}                   {title}: rename                 owner only
  DELETE /api/chats/{id}                   delete (its audit rows stay)    owner only
  POST /api/chats/{id}/continue            new chat starting from a summary of this one   owner only
  GET  /api/documents                      the documents I may read        logged in
  GET  /api/documents/{doc_id}/pages/{n}   a PDF page as a PNG image (?chunk=: passage marked)   logged in + allowed
  GET  /api/health                         Qdrant and Ollama status        anyone
  GET  /api/audit                          audit log, newest first         admin; manager (own departments)
  GET  /api/admin/users                    users (never password hashes)   admin
  GET  /api/admin/documents                documents + chunk counts        admin

Access control, in three layers:
  1. Who you are: every endpoint except login and health needs a valid
     token ("Authorization: Bearer <token>"), otherwise 401.
  2. What you may read: your effective groups (app.auth) go into the Qdrant
     filter of every search (app.retrieval), and into the checks of the
     document list and the page images (retrieval.can_read). A document
     outside your groups gives 404, exactly like a document that does not
     exist: the API must not reveal which documents exist (the same idea as
     the "I don't know" sentence, which says "the documents you have access to").
  3. What you may administer: role checks, 403 otherwise.
Chats belong to one user (Phase 4): another user's chat answers 404, like a
missing one, for every user including the admin. The admin and managers
read questions through the audit log, never through someone's chats.

Chats and memory (Phase 4, app.memory): a question without chat_id starts a
new chat, titled after the question. A follow-up (a chat that already has
questions, or a summary) is first rewritten by the LLM into a standalone
question from the chat's questions and answers and its topic (the first
question, db.chat_topic). The search embeds the previous searched question +
the rewritten one (memory.search_text); the reranker and the answer read
the rewritten question. The answer step itself stays single-turn. After each
answer the chat memory is measured; past chat_memory_tokens the chat locks
(409 for the next question) and the user can continue in a new chat that
starts from a summary.

Streaming (/api/ask) uses Server-Sent Events (SSE): the response stays open
and the server writes events as they happen. Each event is "event: <name>"
and "data: <JSON>" followed by an empty line:
  chat       {id, title}   first, always: the chat this question belongs to.
  rewritten  {question}    follow-ups only: the standalone question searched.
  token  {"text": ...}   a piece of the answer, while the LLM writes it.
  done   {answer, answered, sources, chat, ...}   once, at the end. `answer`
         is the checked answer (invalid citations removed): it replaces the
         streamed text. `sources` are the cited passages only, with their
         number [n]. `chat` holds the chat memory and whether it is locked.
  error  {message, audit_id}   something failed (the details are in the audit log).
The data is JSON, so a newline inside the answer cannot break the format.
A browser's EventSource cannot send a POST or an Authorization header, so
the UI (Phase 4) reads this stream with fetch(); `curl -N` shows it live.

One question at a time: a lock covers the whole question (rewrite, search,
rerank, answer), and the summary of a chat. The 8 GB GPU budget
(docs/vram-budget.md) was measured for one question; a second request waits
for the first one. Each question runs in its own thread, which sends the
events to the response through a queue: it always runs to the end and
releases the lock, even when the client leaves early (see answer_events).
Then it writes the question to the audit log (status "ok" or "error") and
to its chat.

Startup (lifespan): load RagPipeline once (embedder on CPU, reranker on GPU,
warm-up), then load the LLM into Ollama (llm_keep_alive = -1 keeps it
loaded). The server accepts requests only after that. One uvicorn worker:
each worker would load its own copy of the models, and the GPU cannot hold
two. The tests give create_app() a fake pipeline instead.
"""

import json
import logging
import queue
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath

import httpx
import jwt
import pymupdf
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlmodel import Session, select
from transformers.utils import logging as transformers_logging

from app.auth import (DUMMY_HASH, MIN_SECRET_LENGTH, can_read_audit, create_token, effective_groups, read_token,
                      verify_password)
from app.config import Settings, get_settings
from app.db import (AuditEntry, Chat, ChatTurn, Document, IndexedDocument, User, add_audit_entry, chat_topic,
                    chat_turns, create_chat, delete_chat, get_engine, get_own_chat, get_user, list_audit, list_chats)
from app.generation import IDK, LLMReply, load_model
from app.highlight import mark_passage
from app.langdetect import detect_language
from app.memory import chat_title, history_text, memory_used, rewrite_question, search_text, summarize
from app.pipeline import RagPipeline, Result
from app.retrieval import Candidate, can_read
from app.vectorstore import get_chunk

log = logging.getLogger("uvicorn.error")  # uvicorn's logger: our messages appear with its own lines
router = APIRouter(prefix="/api")
bearer = HTTPBearer(auto_error=False)  # reads "Authorization: Bearer <token>"; we answer the 401 ourselves


class LoginRequest(BaseModel):
    username: str
    password: str


class AskRequest(BaseModel):
    question: str
    chat_id: int | None = None  # None: start a new chat, titled after the question


class RenameRequest(BaseModel):
    title: str


@dataclass
class Question:
    """One question as its worker thread needs it. Plain copies, no database
    objects: the thread runs after the request's database session is closed."""
    username: str
    role: str
    own_groups: list[str]  # the user's departments (what a manager's view of the log uses)
    groups: list[str]  # effective groups: what the access filter uses
    text: str  # as typed
    chat_id: int
    chat_title: str


# --- Dependencies: what FastAPI computes before calling an endpoint ---

def get_session(request: Request) -> Iterator[Session]:
    """A database session for one request, closed after it."""
    with Session(request.app.state.engine) as session:
        yield session


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


def current_user(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                 session: Session = Depends(get_session)) -> User:
    """The logged-in user, read from the database: 401 without a valid token."""
    if credentials is None:
        raise unauthorized("not logged in")
    try:
        username = read_token(credentials.credentials, request.app.state.settings.jwt_secret.get_secret_value())
    except jwt.InvalidTokenError:
        raise unauthorized("invalid or expired token") from None
    user = get_user(session, username)
    if user is None:  # deleted after the token was made
        raise unauthorized("unknown user")
    return user


def admin_user(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "admin only")
    return user


def audit_reader(user: User = Depends(current_user)) -> User:
    if user.role not in ("admin", "manager"):
        raise HTTPException(403, "admin or manager only")
    return user


def groups_of(request: Request, user: User) -> list[str]:
    """The user's effective groups: what the access filter and the document checks use."""
    return effective_groups(user, request.app.state.pipeline.known_groups, request.app.state.settings.public_group)


# --- What the endpoints return ---

def user_info(user: User, groups: list[str]) -> dict:
    return {"username": user.username, "full_name": user.full_name, "role": user.role,
            "groups": user.groups, "effective_groups": groups}


def document_info(document: Document) -> dict:
    return {"doc_id": document.doc_id, "title": document.title, "department": document.department,
            "language": document.language, "format": PurePosixPath(document.path).suffix.lstrip(".").lower(),
            "page_count": document.page_count, "source_url": document.source_url}


def source_info(number: int, c: Candidate) -> dict:
    """A cited passage, as the UI shows it. PDF: page_start/page_end; DOCX: no pages, the section.

    chunk_id lets the UI ask for the page image with this passage marked.
    """
    p = c.payload
    return {"number": number, "chunk_id": p["chunk_id"], "doc_id": p["doc_id"], "title": p["title"], "section": p["section"],
            "page_start": p["page_start"], "page_end": p["page_end"], "language": p["language"],
            "text": p["text"], "rerank_score": c.rerank_score}


def memory_info(s: Settings, chat: Chat, turns: list[ChatTurn]) -> dict:
    """The chat memory in estimated tokens (app.memory): what the composer's meter shows."""
    return {"used": memory_used(chat.summary, turns, s.chat_chars_per_token), "limit": s.chat_memory_tokens}


def chat_info(chat: Chat) -> dict:
    """A chat in the list of chats."""
    return {"id": chat.id, "title": chat.title, "created_at": chat.created_at, "updated_at": chat.updated_at,
            "locked": chat.locked}


def turn_info(turn: ChatTurn) -> dict:
    return {"id": turn.id, "created_at": turn.created_at, "question": turn.question,
            "rewritten_question": turn.rewritten_question, "answer": turn.answer, "answered": turn.answered,
            "language": turn.language, "sources": turn.sources, "invalid_citations": turn.invalid_citations,
            "status": turn.status, "seconds": turn.seconds, "audit_id": turn.audit_id}


def chat_detail(s: Settings, session: Session, chat: Chat) -> dict:
    """A whole chat: what the UI needs to show it again after a reload."""
    turns = chat_turns(session, chat.id)
    return {**chat_info(chat), "summary": chat.summary, "continued_from": chat.continued_from,
            "memory": memory_info(s, chat, turns), "turns": [turn_info(t) for t in turns]}


def own_chat(session: Session, chat_id: int, user: User) -> Chat:
    """The user's own chat, or 404: someone else's chat looks exactly like a missing one."""
    chat = get_own_chat(session, chat_id, user.username)
    if chat is None:
        raise HTTPException(404, "chat not found")
    return chat


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event: its name and its data as one line of JSON, then an empty line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --- Endpoints ---

@router.post("/auth/login")
def login(body: LoginRequest, request: Request, session: Session = Depends(get_session)) -> dict:
    """Check the password and return a login token. Same answer for an unknown user and a wrong password."""
    user = get_user(session, body.username)
    password_ok = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not password_ok:
        raise HTTPException(401, "wrong username or password")
    s = request.app.state.settings
    token = create_token(user.username, s.jwt_secret.get_secret_value(), s.jwt_expire_minutes)
    return {"access_token": token, "token_type": "bearer", "user": user_info(user, groups_of(request, user))}


@router.get("/me")
def me(request: Request, user: User = Depends(current_user)) -> dict:
    return user_info(user, groups_of(request, user))


@router.post("/ask")
def ask(body: AskRequest, request: Request, user: User = Depends(current_user),
        session: Session = Depends(get_session)) -> StreamingResponse:
    """Answer a question from the documents the user may read; the answer is streamed (SSE).

    Without chat_id, a new chat is created for the question. With chat_id,
    the chat must be the user's own (404 otherwise) and not locked (409).
    """
    s = request.app.state.settings
    question = body.question.strip()
    if not question or len(question) > s.question_max_chars:
        raise HTTPException(422, f"the question must have 1 to {s.question_max_chars} characters")
    if body.chat_id is None:
        chat = create_chat(session, user.username, chat_title(question, s.chat_title_max_chars))
    else:
        chat = own_chat(session, body.chat_id, user)
        if chat.locked:
            raise HTTPException(409, "this chat has reached its memory limit: start a new chat")
    q = Question(username=user.username, role=user.role, own_groups=list(user.groups),
                 groups=groups_of(request, user), text=question, chat_id=chat.id, chat_title=chat.title)
    return StreamingResponse(answer_events(request.app.state, q), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


def answer_events(state, q: Question) -> Iterator[str]:
    """The SSE events of one question, read from a queue filled by run_question() in its own thread.

    Why a thread and a queue, and not the lock and the pipeline inside this
    generator: when the client leaves, Starlette stops reading the generator
    and leaves it paused at a `yield`. A generator that held the lock would
    then keep it, and every later question would wait for ever (measured).
    The thread does not depend on the client: it always finishes the
    question, writes the audit row and releases the lock.
    """
    events: queue.Queue[str | None] = queue.Queue()
    threading.Thread(target=run_question, daemon=True, args=(state, events, q)).start()
    while (event := events.get()) is not None:  # None = end of the stream
        yield event


def run_question(state, events: queue.Queue, q: Question) -> None:
    """Answer one question, putting its SSE events in `events`, then None. Runs in its own thread.

    Steps: (follow-ups) rewrite into a standalone question, then the normal
    single-turn pipeline on it (embed, search, rerank, answer), then the
    audit row, then the chat turn and the chat memory.
    """
    s = state.settings
    try:
        events.put(sse("chat", {"id": q.chat_id, "title": q.chat_title}))
        with state.question_lock:  # one question at a time (GPU memory budget)
            start = time.perf_counter()
            result, error, rewritten, rewrite_reply, searched_text = None, None, None, None, None
            try:
                # Read under the lock, so the history includes this chat's previous question.
                with Session(state.engine) as session:
                    chat = session.get(Chat, q.chat_id)
                    turns = chat_turns(session, q.chat_id) if chat else []
                    history = history_text(chat.summary, turns) if chat else ""
                    topic = chat_topic(session, chat) if chat else None
                search_question, rewrite_seconds = q.text, None
                if history:  # a follow-up: make it understandable without the chat
                    rewrite_start = time.perf_counter()
                    rewritten, rewrite_reply = rewrite_question(s, history, q.text, topic)
                    rewrite_seconds = time.perf_counter() - rewrite_start
                    if rewritten:
                        search_question = rewritten
                        events.put(sse("rewritten", {"question": rewritten}))
                    if s.rewrite_search_with_previous:  # the search also reads the previous question
                        searched_text = search_text(turns, search_question)
                result = state.pipeline.answer(search_question, q.groups, generate=False,  # embed, search, rerank
                                               search_text=searched_text)
                if rewrite_seconds is not None:
                    result.timings = {"rewrite": rewrite_seconds, **result.timings}
                    if not rewritten:
                        result.warnings.append("the rewrite gave no usable question: searched as typed")
                # The user's own words choose the answer language (a rewrite could drift into the chat's language).
                typed_language = detect_language(q.text)
                if typed_language in IDK:
                    result.language = typed_language
                for piece in state.pipeline.generate_stream(result):  # the LLM writes the answer
                    events.put(sse("token", {"text": piece}))
            except Exception as exc:  # noqa: BLE001 (Qdrant or Ollama down, prompt too long...)
                error = f"{type(exc).__name__}: {exc}"
                log.exception("question failed")
            seconds = time.perf_counter() - start
            entry = audit_entry(s, q, result, error, seconds, rewritten, rewrite_reply, searched_text)
            with Session(state.engine) as session:
                audit_id = add_audit_entry(session, entry)
                chat_state = save_turn(session, s, q, result, error, rewritten, seconds, audit_id)
        if error is None:
            events.put(sse("done", {
                "answer": result.answer, "answered": result.answered, "language": result.language,
                "rewritten_question": rewritten,
                "sources": [source_info(n, c) for n, c in result.sources],
                "invalid_citations": result.invalid_citations, "warnings": result.warnings,
                "timings": {step: round(seconds, 3) for step, seconds in result.timings.items()},
                "audit_id": audit_id, "chat": chat_state,
            }))
        else:
            events.put(sse("error", {"message": "the answer could not be generated (the error is in the audit log)",
                                     "audit_id": audit_id}))
    finally:
        events.put(None)  # always end the stream, even if writing the audit row failed


def audit_entry(s: Settings, q: Question, result: Result | None, error: str | None, seconds: float,
                rewritten: str | None, rewrite_reply: LLMReply | None, searched_text: str | None) -> AuditEntry:
    """The audit log row of one question (`error` is None when it was answered)."""
    status = "ok" if error is None else "error"
    entry = AuditEntry(
        created_at=datetime.now(timezone.utc), username=q.username, role=q.role, user_groups=q.own_groups,
        groups=q.groups, question=q.text, language=detect_language(q.text), mode=s.retrieval_mode,
        reranked=s.rerank_enabled, retrieved=[], passages=[], status=status, error=error, seconds=round(seconds, 3),
        chat_id=q.chat_id, rewritten_question=rewritten, search_text=searched_text,
        rewrite_prompt_tokens=rewrite_reply.prompt_tokens if rewrite_reply else None,
    )
    if result is not None:  # None when the search itself failed
        entry.language, entry.mode, entry.reranked = result.language, result.mode, result.reranked
        entry.retrieved = [{"chunk_id": c.payload["chunk_id"], "doc_id": c.payload["doc_id"], "ranks": c.ranks,
                            "score": c.score, "rerank_score": c.rerank_score} for c in result.candidates]
        entry.passages = [{"number": n, "chunk_id": p.payload["chunk_id"], "doc_id": p.payload["doc_id"],
                           "cited": p.cited} for n, p in enumerate(result.passages, start=1)]
        entry.answer = result.answer
        entry.answered = result.answered and status == "ok"
        if result.llm:  # None when the LLM was not called (no passage found)
            entry.prompt_tokens, entry.answer_tokens = result.llm.prompt_tokens, result.llm.answer_tokens
    return entry


def save_turn(session: Session, s: Settings, q: Question, result: Result | None, error: str | None,
              rewritten: str | None, seconds: float, audit_id: int) -> dict | None:
    """Store the question in its chat, then measure the chat memory and lock the chat past the limit.

    Returns the chat state for the "done" event, or None if the chat was
    deleted while the question ran (the audit row is kept anyway).
    """
    chat = session.get(Chat, q.chat_id)
    if chat is None:
        return None
    now = datetime.now(timezone.utc)
    answered = error is None and result is not None
    session.add(ChatTurn(
        chat_id=chat.id, created_at=now, question=q.text, rewritten_question=rewritten,
        answer=result.answer if answered else None, answered=answered and result.answered,
        language=result.language if result else detect_language(q.text),
        sources=[source_info(n, c) for n, c in result.sources] if answered else [],
        invalid_citations=result.invalid_citations if answered else [],
        status="ok" if answered else "error", seconds=round(seconds, 3), audit_id=audit_id,
    ))
    chat.updated_at = now
    session.commit()
    turns = chat_turns(session, chat.id)
    if memory_used(chat.summary, turns, s.chat_chars_per_token) > s.chat_memory_tokens:
        chat.locked = True  # every question so far was answered with a history within the limit
        session.add(chat)
        session.commit()
    return {"id": chat.id, "locked": chat.locked, "memory": memory_info(s, chat, turns)}


@router.get("/chats")
def my_chats(user: User = Depends(current_user), session: Session = Depends(get_session)) -> list[dict]:
    """The user's own chats, latest question first. Nobody, not even the admin, lists another user's chats."""
    return [chat_info(c) for c in list_chats(session, user.username)]


@router.get("/chats/{chat_id}")
def open_chat(chat_id: int, request: Request, user: User = Depends(current_user),
              session: Session = Depends(get_session)) -> dict:
    return chat_detail(request.app.state.settings, session, own_chat(session, chat_id, user))


@router.patch("/chats/{chat_id}")
def rename_chat(chat_id: int, body: RenameRequest, request: Request, user: User = Depends(current_user),
                session: Session = Depends(get_session)) -> dict:
    s = request.app.state.settings
    chat = own_chat(session, chat_id, user)
    title = " ".join(body.title.split())
    if not title or len(title) > s.chat_rename_max_chars:
        raise HTTPException(422, f"the title must have 1 to {s.chat_rename_max_chars} characters")
    chat.title = title  # updated_at is not changed: renaming does not move the chat up the list
    session.add(chat)
    session.commit()
    return chat_info(chat)


@router.delete("/chats/{chat_id}", status_code=204)
def remove_chat(chat_id: int, user: User = Depends(current_user), session: Session = Depends(get_session)) -> Response:
    """Delete a chat and its turns. Its audit rows stay: the audit trail never changes."""
    delete_chat(session, own_chat(session, chat_id, user))
    return Response(status_code=204)


@router.post("/chats/{chat_id}/continue")
def continue_chat(chat_id: int, request: Request, user: User = Depends(current_user),
                  session: Session = Depends(get_session)) -> dict:
    """New chat with summary: the LLM summarizes this chat, and the summary starts a new chat of the same user.

    The summary is stored only in the new chat (chats.summary), which belongs
    to the same user. It counts in the new chat's memory.
    """
    s = request.app.state.settings
    chat = own_chat(session, chat_id, user)
    turns = chat_turns(session, chat.id)
    if not any(t.status == "ok" for t in turns):
        raise HTTPException(400, "this chat has no answer to summarize")
    try:
        with request.app.state.question_lock:  # an LLM call: one at a time (GPU memory budget)
            summary = summarize(s, chat.summary, turns)
    except (httpx.HTTPError, RuntimeError) as exc:
        log.exception("summary failed")
        raise HTTPException(503, "the summary could not be written: try again, or start a new chat") from exc
    # The marker goes first: the sidebar cuts long titles, and the two chats must not look the same there.
    prefix = "Continued: "
    title = prefix + chat_title(chat.title.removeprefix(prefix), s.chat_rename_max_chars - len(prefix))
    new_chat = create_chat(session, user.username, title, summary=summary, continued_from=chat.id)
    return chat_detail(s, session, new_chat)


@router.get("/documents")
def my_documents(request: Request, user: User = Depends(current_user),
                 session: Session = Depends(get_session)) -> list[dict]:
    """The indexed documents the user may read (their groups + public)."""
    groups = groups_of(request, user)
    documents = session.exec(select(Document).order_by(Document.department, Document.doc_id)).all()
    return [document_info(d) for d in documents if can_read(d.allowed_groups, groups)]


@router.get("/documents/{doc_id}/pages/{page}", response_class=Response,
            responses={200: {"content": {"image/png": {}}, "description": "The page as a PNG image."}})
def page_image(doc_id: str, page: int, request: Request, chunk: str | None = None,
               user: User = Depends(current_user), session: Session = Depends(get_session)) -> Response:
    """A PDF page (numbered from 1) as a PNG image, to show a source.

    `chunk` (a source's chunk_id): mark this passage on the page (app.highlight).
    A chunk that does not exist any more, or that belongs to another document,
    marks nothing: the plain page is returned, and nothing is revealed.
    """
    s = request.app.state.settings
    document = session.get(Document, doc_id)
    if document is None or not can_read(document.allowed_groups, groups_of(request, user)):
        raise HTTPException(404, "document not found")  # the same answer: existence is not revealed
    if PurePosixPath(document.path).suffix.lower() != ".pdf":
        raise HTTPException(400, "this document has no pages (DOCX): its citations show the section")
    path = s.raw_dir / document.path
    if not path.exists():
        raise HTTPException(404, "the file of this document is missing on the server")
    passage = get_chunk(request.app.state.pipeline.qdrant, s.qdrant_collection, chunk) if chunk else None
    with pymupdf.open(path) as pdf:
        if not 1 <= page <= pdf.page_count:
            raise HTTPException(404, "page not found")
        pdf_page = pdf[page - 1]
        if passage and passage["doc_id"] == doc_id:
            mark_passage(pdf_page, passage["text"])  # in memory only: the file is never changed
        png = pdf_page.get_pixmap(dpi=s.page_image_dpi).tobytes("png")
    # no-store: the browser does not keep confidential pages in its disk cache.
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/health")
def health(request: Request) -> JSONResponse:
    """Are Qdrant and Ollama ready? No login needed; 503 if something is missing.

    qdrant: reachable and the collection exists. ollama: reachable and the
    LLM is pulled. The models are loaded before the server accepts requests.
    """
    s = request.app.state.settings
    checks = {"qdrant": False, "ollama": False}
    try:
        checks["qdrant"] = request.app.state.pipeline.qdrant.collection_exists(s.qdrant_collection)
    except Exception:  # noqa: BLE001 (any connection error means "not ready")
        pass
    try:
        models = httpx.get(f"{s.ollama_url}/api/tags", timeout=5).json()["models"]
        checks["ollama"] = any(m["name"] == s.llm_model for m in models)
    except httpx.HTTPError:
        pass
    ok = all(checks.values())
    return JSONResponse({"status": "ok" if ok else "degraded", **checks}, status_code=200 if ok else 503)


@router.get("/audit")
def audit_log(request: Request, viewer: User = Depends(audit_reader), session: Session = Depends(get_session),
              limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
              username: str | None = None) -> dict:
    """The audit log, newest first: every entry for an admin, the manager's own departments for a manager.

    Filtered in Python: simple, and fine for a demo-sized log. A very large
    log would need the groups in a table of their own, to filter in SQL.
    """
    public = request.app.state.settings.public_group
    visible = [e for e in list_audit(session, username) if can_read_audit(viewer, e, public)]
    return {"total": len(visible), "entries": visible[offset : offset + limit]}


@router.get("/admin/users")
def admin_users(request: Request, admin: User = Depends(admin_user),
                session: Session = Depends(get_session)) -> list[dict]:
    users = session.exec(select(User).order_by(User.username)).all()
    return [user_info(u, groups_of(request, u)) for u in users]


@router.get("/admin/documents")
def admin_documents(request: Request, admin: User = Depends(admin_user),
                    session: Session = Depends(get_session)) -> list[dict]:
    """Every indexed document, with its groups and its chunk count in the current collection."""
    s = request.app.state.settings
    indexed = {r.doc_id: r for r in session.exec(
        select(IndexedDocument).where(IndexedDocument.collection == s.qdrant_collection))}
    rows = []
    for d in session.exec(select(Document).order_by(Document.department, Document.doc_id)):
        record = indexed.get(d.doc_id)
        rows.append({**document_info(d), "allowed_groups": d.allowed_groups,
                     "chunks": record.chunk_count if record else 0,
                     "indexed_at": record.indexed_at if record else None})
    return rows


# --- The app ---

def preload_llm(s: Settings) -> None:
    try:
        load_model(s.ollama_url, s.llm_model, s.llm_num_ctx, s.llm_keep_alive, s.llm_timeout_s)
        log.info("%s loaded in Ollama (keep_alive %s).", s.llm_model, s.llm_keep_alive)
    except httpx.HTTPError as exc:
        log.warning("Could not load %s in Ollama (%s): the first question will load it.", s.llm_model, exc)


def create_app(settings: Settings, pipeline: RagPipeline | None = None) -> FastAPI:
    """The FastAPI app. Without `pipeline`, the real one is loaded at startup (the tests give a fake one)."""
    if len(settings.jwt_secret.get_secret_value()) < MIN_SECRET_LENGTH:
        raise ValueError(f"set RAG_JWT_SECRET in .env (at least {MIN_SECRET_LENGTH} characters). Generate one with:\n"
                         "  uv run python -c \"import secrets; print(secrets.token_urlsafe(32))\"")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            log.info("Loading the models: embedder on %s, reranker %s...", settings.embed_device,
                     f"on {settings.rerank_device}" if settings.rerank_enabled else "off")
            # Reranking off (a server without GPU): do not load 2 GB of weights for nothing.
            app.state.pipeline = RagPipeline(settings, load_reranker=settings.rerank_enabled)
            preload_llm(settings)
        yield

    app = FastAPI(title="Local RAG assistant", lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = get_engine(settings.db_path)
    app.state.pipeline = pipeline
    app.state.question_lock = threading.Lock()
    app.include_router(router)
    return app


def main() -> int:
    s = get_settings()
    transformers_logging.disable_progress_bar()  # no "Loading weights" bars in the server log
    try:
        app = create_app(s)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    uvicorn.run(app, host=s.api_host, port=s.api_port)  # one worker: see the module docstring
    return 0


if __name__ == "__main__":
    sys.exit(main())
