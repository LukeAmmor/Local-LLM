"""Tests for app.api: login, access control through the API, audit log, chats.

No models, no Ollama, no Docker: everything runs in `uv run pytest`.
The app gets a FakePipeline: the real RagPipeline code (search with the
access filter, citation check), but with an in-memory Qdrant (the local mode
of qdrant-client), a constant fake embedding and a fake LLM. All the chunks
have the SAME vectors, so only the access filter decides what a user gets.
The documents are tiny PDFs made with PyMuPDF in a temporary folder,
registered in a temporary SQLite database. The rewrite and summary calls of
app.memory get their own fake LLM (`memory_llm`).
"""

import json
from datetime import datetime, timedelta, timezone

import jwt
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlmodel import Session

from app.api import Question, answer_events, create_app
from app.auth import create_token, hash_password
from app.config import Settings
from app.db import Document, create_chat, get_engine, save_user
from app.embeddings import Embedding, SparseVector
from app.generation import LLMReply
from app.pipeline import RagPipeline
from app.vectorstore import ensure_collection, upsert_chunks

# The in-memory Qdrant warns that payload indexes do nothing there (they only make filters faster).
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")

SECRET = "test-secret-" + "x" * 40
PASSWORD = "demo-password"
PASSWORD_HASH = hash_password(PASSWORD)  # once: scrypt is slow on purpose
EMBEDDING = Embedding(dense=[1.0] * 1024, sparse=SparseVector(indices=[1, 2], values=[1.0, 0.5]))

DOCUMENTS = [  # doc_id, group, path in raw/, pages (0: a DOCX, registered but no file needed)
    ("hr-policy", "hr", "hr/hr-policy.pdf", 2),
    ("procurement-rules", "procurement", "procurement/procurement-rules.pdf", 1),
    ("procurement-regs-fr", "procurement", "procurement/procurement-regs-fr.docx", 0),
    ("public-guide", "public", "public/public-guide.pdf", 1),
]
USERS = [  # username, role, groups
    ("hr.officer", "employee", ["hr"]),
    ("hr.manager", "manager", ["hr"]),
    ("procurement.officer", "employee", ["procurement"]),
    ("admin", "admin", []),
]
HR_READS = {"hr-policy", "public-guide"}
PROCUREMENT_READS = {"procurement-rules", "procurement-regs-fr", "public-guide"}


def chunk_payload(doc_id: str, group: str, path: str, index: int) -> dict:
    page = 1 if path.endswith(".pdf") else None
    return {"chunk_id": f"{doc_id}:{index}", "doc_id": doc_id, "title": f"Title of {doc_id}", "section": "Rules",
            "page_start": page, "page_end": page, "language": "en", "allowed_groups": [group],
            "text": f"Text of {doc_id}, chunk {index}."}


class FakeEmbedder:
    """The same vector for every text (only the access filter decides); keeps the texts it embedded."""

    def __init__(self):
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        return [EMBEDDING for _ in texts]


class FakePipeline(RagPipeline):
    """RagPipeline without models: the same search, access filter and citation code."""

    def __init__(self, settings: Settings):
        self.s = settings
        self.qdrant = QdrantClient(":memory:")
        self.embedder = FakeEmbedder()
        self.reranker = None
        self.known_groups = {group for _, group, _, _ in DOCUMENTS}
        ensure_collection(self.qdrant, settings.qdrant_collection)
        payloads = [chunk_payload(doc_id, group, path, i) for doc_id, group, path, _ in DOCUMENTS for i in range(2)]
        upsert_chunks(self.qdrant, settings.qdrant_collection, payloads, [EMBEDDING] * len(payloads))


@pytest.fixture
def prompts(monkeypatch):
    """Replace the LLM: it answers "Answer [1]." and keeps the prompts it receives."""
    received = []

    def fake_chat_stream(ollama_url, model, messages, *args):
        received.append(messages[1]["content"])  # the user message: numbered passages + question
        yield "token", "Answer "
        yield "token", "[1]."
        yield "done", reply("Answer [1].", prompt_tokens=1234, answer_tokens=5)

    monkeypatch.setattr("app.pipeline.chat_stream", fake_chat_stream)
    return received


def reply(text: str, prompt_tokens: int = 0, answer_tokens: int = 0) -> LLMReply:
    return LLMReply(text=text, prompt_tokens=prompt_tokens, answer_tokens=answer_tokens, prompt_seconds=0.0,
                    answer_seconds=0.0, load_seconds=0.0, done_reason="stop")


@pytest.fixture
def memory_llm(monkeypatch):
    """Replace the LLM of app.memory (follow-up rewrite, summary) and keep the messages it receives.

    The rewrite answers "Standalone question: <question> (about the procedure)",
    with a prefix that clean_rewrite() must remove. The summary cites [2],
    which summarize() must remove.
    """
    received = []

    def fake_chat_stream(ollama_url, model, messages, *args):
        received.append(messages)
        if messages[0]["content"].startswith("You rewrite"):
            question = messages[1]["content"].rsplit("Last question: ", 1)[1]
            text = f"Standalone question: {question} (about the procedure)"
        else:
            text = "- Complaints are filed within six months [2]."
        yield "token", text
        yield "done", reply(text, prompt_tokens=321)

    monkeypatch.setattr("app.memory.chat_stream", fake_chat_stream)
    return received


@pytest.fixture
def client(tmp_path, prompts, memory_llm):
    # _env_file=None: the real .env is not read. ollama_url points to a closed
    # port: nothing in these tests may reach a real LLM.
    settings = Settings(_env_file=None, data_dir=tmp_path, jwt_secret=SECRET, rerank_enabled=False,
                        qdrant_collection="test", ollama_url="http://127.0.0.1:9")
    engine = get_engine(settings.db_path)
    with Session(engine) as session:
        for doc_id, group, path, pages in DOCUMENTS:
            if pages:
                file = settings.raw_dir / path
                file.parent.mkdir(parents=True, exist_ok=True)
                with pymupdf.open() as pdf:
                    for n in range(1, pages + 1):
                        pdf.new_page().insert_text((72, 72), f"{doc_id}, page {n}")
                    pdf[0].insert_text((72, 100), chunk_payload(doc_id, group, path, 0)["text"])
                    pdf.save(str(file))
            session.add(Document(doc_id=doc_id, title=f"Title of {doc_id}", department=group, language="en",
                                 allowed_groups=[group], path=path, source_url="", page_count=pages or None))
        session.commit()
        for username, role, groups in USERS:
            save_user(session, username, username, role, groups, PASSWORD_HASH)
    return TestClient(create_app(settings, FakePipeline(settings)))


def login(client: TestClient, username: str) -> dict:
    """Log in and return the Authorization header."""
    response = client.post("/api/auth/login", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def ask(client: TestClient, username: str, question: str = "What is the procedure?",
        chat_id: int | None = None) -> list[tuple[str, dict]]:
    """Ask a question as this user (in a new chat, or in chat_id); return the SSE events as (name, data)."""
    response = client.post("/api/ask", json={"question": question, "chat_id": chat_id}, headers=login(client, username))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def audit(client: TestClient, username: str = "admin", query: str = "") -> list[dict]:
    response = client.get(f"/api/audit{query}", headers=login(client, username))
    assert response.status_code == 200
    return response.json()["entries"]


# --- Login and authentication ---

def test_login_returns_a_token_and_the_profile(client):
    response = client.post("/api/auth/login", json={"username": "hr.officer", "password": PASSWORD})
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["user"] == {"username": "hr.officer", "full_name": "hr.officer", "role": "employee",
                            "groups": ["hr"], "effective_groups": ["hr", "public"]}
    me = client.get("/api/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.json()["effective_groups"] == ["hr", "public"]


def test_wrong_password_and_unknown_user_get_the_same_answer(client):
    wrong = client.post("/api/auth/login", json={"username": "hr.officer", "password": "wrong"})
    unknown = client.post("/api/auth/login", json={"username": "nobody", "password": PASSWORD})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()  # does not reveal which usernames exist


PROTECTED = [
    ("GET", "/api/me"), ("POST", "/api/ask"), ("GET", "/api/documents"),
    ("GET", "/api/documents/hr-policy/pages/1"), ("GET", "/api/audit"),
    ("GET", "/api/admin/users"), ("GET", "/api/admin/documents"),
    ("GET", "/api/chats"), ("GET", "/api/chats/1"), ("PATCH", "/api/chats/1"), ("DELETE", "/api/chats/1"),
    ("POST", "/api/chats/1/continue"),
]


def bad_tokens() -> dict[str, str | None]:
    now = datetime.now(timezone.utc)
    return {
        "no token": None,
        "garbage": "not-a-token",
        "expired": create_token("hr.officer", SECRET, 60, now=now - timedelta(hours=2)),
        "other secret": create_token("admin", "another-secret-" + "y" * 40, 60),
        "unsigned": jwt.encode({"sub": "admin", "exp": now + timedelta(hours=1)}, None, algorithm="none"),
        "deleted user": create_token("ghost", SECRET, 60),
    }


@pytest.mark.parametrize("method, path", PROTECTED)
def test_unauthenticated_requests_are_refused(client, prompts, method, path):
    for name, token in bad_tokens().items():
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        body = {"question": "What is the procedure?", "title": "A title"} if method in ("POST", "PATCH") else None
        response = client.request(method, path, headers=headers, json=body)
        assert response.status_code == 401, name
    assert prompts == []  # the LLM was never called


def test_health_needs_no_login(client):
    response = client.get("/api/health")
    assert response.status_code == 503  # no Ollama in the tests
    assert response.json() == {"status": "degraded", "qdrant": True, "ollama": False}


def test_app_refuses_to_start_without_a_long_secret(tmp_path):
    with pytest.raises(ValueError, match="RAG_JWT_SECRET"):
        create_app(Settings(_env_file=None, data_dir=tmp_path, jwt_secret="short"))


@pytest.mark.parametrize("enabled", [True, False])
def test_a_disabled_reranker_is_not_loaded_at_startup(tmp_path, monkeypatch, enabled):
    """The CPU profile of docker-compose.yml switches the reranker off: its 2 GB must stay on the disk."""
    loaded = []
    monkeypatch.setattr("app.api.RagPipeline", lambda settings, load_reranker: loaded.append(load_reranker))
    monkeypatch.setattr("app.api.preload_llm", lambda settings: None)
    settings = Settings(_env_file=None, data_dir=tmp_path, jwt_secret=SECRET, rerank_enabled=enabled)
    with TestClient(create_app(settings)):  # `with` runs the startup code
        pass
    assert loaded == [enabled]


# --- Access control: chunks, documents, page images ---

def test_hr_user_never_gets_procurement_chunks(client, prompts):
    events = ask(client, "hr.officer")
    assert [name for name, _ in events] == ["chat", "token", "token", "done"]
    done = events[-1][1]
    assert done["answer"] == "Answer [1]."
    assert len(done["sources"]) == 1 and done["sources"][0]["doc_id"] in HR_READS
    # The LLM saw hr and public passages only.
    assert "Text of hr-policy" in prompts[0] and "procurement" not in prompts[0]
    # The audit log: everything the hr user may read was retrieved, nothing else.
    entry = audit(client)[0]
    assert (entry["username"], entry["question"], entry["status"]) == ("hr.officer", "What is the procedure?", "ok")
    assert entry["groups"] == ["hr", "public"]
    assert {c["doc_id"] for c in entry["retrieved"]} == HR_READS
    assert {p["doc_id"] for p in entry["passages"]} <= HR_READS
    assert [p["cited"] for p in entry["passages"]].count(True) == 1
    assert entry["id"] == done["audit_id"]


def test_procurement_user_never_gets_hr_chunks(client, prompts):
    done = ask(client, "procurement.officer")[-1][1]
    assert all(s["doc_id"] in PROCUREMENT_READS for s in done["sources"])
    assert "Text of procurement-rules" in prompts[0] and "hr-policy" not in prompts[0]
    assert {c["doc_id"] for c in audit(client)[0]["retrieved"]} == PROCUREMENT_READS


def test_document_list_follows_the_groups(client):
    def doc_ids(username):
        return {d["doc_id"] for d in client.get("/api/documents", headers=login(client, username)).json()}

    assert doc_ids("hr.officer") == HR_READS
    assert doc_ids("procurement.officer") == PROCUREMENT_READS
    assert doc_ids("admin") == {doc_id for doc_id, _, _, _ in DOCUMENTS}


def test_hr_user_never_gets_procurement_page_images(client):
    hr = login(client, "hr.officer")
    forbidden = client.get("/api/documents/procurement-rules/pages/1", headers=hr)
    missing = client.get("/api/documents/no-such-document/pages/1", headers=hr)
    assert forbidden.status_code == missing.status_code == 404
    assert forbidden.json() == missing.json()  # a forbidden document looks exactly like a missing one
    assert client.get("/api/documents/procurement-regs-fr/pages/1", headers=hr).status_code == 404
    admin = client.get("/api/documents/procurement-rules/pages/1", headers=login(client, "admin"))
    assert admin.status_code == 200


def test_page_images(client):
    hr = login(client, "hr.officer")
    page = client.get("/api/documents/hr-policy/pages/2", headers=hr)
    assert page.status_code == 200
    assert page.headers["content-type"] == "image/png" and page.content.startswith(b"\x89PNG")
    assert page.headers["cache-control"] == "no-store"
    assert client.get("/api/documents/hr-policy/pages/0", headers=hr).status_code == 404
    assert client.get("/api/documents/hr-policy/pages/3", headers=hr).status_code == 404
    docx = client.get("/api/documents/procurement-regs-fr/pages/1", headers=login(client, "procurement.officer"))
    assert docx.status_code == 400  # DOCX: no pages, cited by section


def test_page_image_marks_the_cited_passage(client):
    hr = login(client, "hr.officer")

    def page(chunk_id: str | None, number: int = 1) -> bytes:
        response = client.get(f"/api/documents/hr-policy/pages/{number}", headers=hr,
                              params={"chunk": chunk_id} if chunk_id else None)
        assert response.status_code == 200
        return response.content

    source = ask(client, "hr.officer")[-1][1]["sources"][0]
    assert source["chunk_id"].startswith(source["doc_id"] + ":")  # what the UI sends back as ?chunk=
    plain = page(None)
    assert page("hr-policy:0") != plain  # the passage is on this page: marked
    assert page("hr-policy:0", number=2) == page(None, number=2)  # not on page 2
    assert page("hr-policy:99") == plain  # no such chunk (documents indexed again since)
    # A chunk of a document hr cannot read gives the same page as a missing chunk.
    assert page("procurement-rules:0") == plain


# --- Roles: admin endpoints and audit log ---

@pytest.mark.parametrize("path", ["/api/admin/users", "/api/admin/documents"])
def test_admin_endpoints_refuse_non_admins(client, path):
    for username in ("hr.officer", "hr.manager", "procurement.officer"):
        assert client.get(path, headers=login(client, username)).status_code == 403, username
    assert client.get(path, headers=login(client, "admin")).status_code == 200


def test_user_list_never_shows_password_hashes(client):
    users = client.get("/api/admin/users", headers=login(client, "admin")).json()
    assert {u["username"] for u in users} == {username for username, _, _ in USERS}
    assert "password_hash" not in json.dumps(users) and "scrypt" not in json.dumps(users)


def test_employee_cannot_read_the_audit_log(client):
    assert client.get("/api/audit", headers=login(client, "hr.officer")).status_code == 403


def test_manager_reads_the_audit_log_of_their_department_only(client, prompts):
    for username in ("hr.officer", "procurement.officer", "admin"):
        ask(client, username)
    assert {e["username"] for e in audit(client, "hr.manager")} == {"hr.officer"}
    assert audit(client, "hr.manager", "?username=procurement.officer") == []
    assert {e["username"] for e in audit(client, "admin")} == {"hr.officer", "procurement.officer", "admin"}


# --- Errors ---

def test_question_length_is_checked(client, prompts):
    hr = login(client, "hr.officer")
    assert client.post("/api/ask", json={"question": "   "}, headers=hr).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 1001}, headers=hr).status_code == 422
    assert prompts == []


def test_client_leaving_early_does_not_block_the_next_questions(client, prompts):
    # Read one event of the stream, then leave without closing it, like a
    # browser tab closed during the answer.
    state = client.app.state
    with Session(state.engine) as session:
        chat = create_chat(session, "hr.officer", "A chat")
    q = Question(username="hr.officer", role="employee", own_groups=["hr"], groups=["hr", "public"],
                 text="What is the procedure?", chat_id=chat.id, chat_title=chat.title)
    stream = answer_events(state, q)
    assert next(stream).startswith("event: chat")
    # The question finishes on its own thread and releases the lock.
    assert state.question_lock.acquire(timeout=10)
    state.question_lock.release()
    entry = audit(client)[0]
    assert (entry["username"], entry["status"], entry["answer"]) == ("hr.officer", "ok", "Answer [1].")
    assert ask(client, "hr.officer")[-1][0] == "done"


def test_llm_failure_gives_an_error_event_and_an_audit_entry(client, monkeypatch):
    def broken_llm(*args):
        raise RuntimeError("Ollama is down")
        yield  # makes this function a generator, like chat_stream

    monkeypatch.setattr("app.pipeline.chat_stream", broken_llm)
    name, data = ask(client, "hr.officer")[-1]
    assert name == "error" and "Ollama" not in data["message"]  # details only in the audit log
    entry = audit(client)[0]
    assert entry["status"] == "error" and "Ollama is down" in entry["error"]
    assert entry["id"] == data["audit_id"] and not entry["answered"]


# --- Chats and chat memory (Phase 4) ---

def chat_of(events: list[tuple[str, dict]]) -> int:
    """The chat id announced by the first event of an answer stream."""
    name, data = events[0]
    assert name == "chat"
    return data["id"]


def test_a_question_without_chat_starts_a_new_chat_titled_after_it(client):
    question = "Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel au travail ?"
    events = ask(client, "hr.officer", question)
    chat_id = chat_of(events)
    assert events[0][1]["title"] == "Dans quel délai dois-je déposer une plainte écrite pour…"
    assert events[-1][1]["chat"]["id"] == chat_id
    hr = login(client, "hr.officer")
    chat = client.get(f"/api/chats/{chat_id}", headers=hr).json()
    assert chat["locked"] is False and chat["summary"] is None
    assert len(chat["turns"]) == 1
    turn = chat["turns"][0]
    assert (turn["question"], turn["answer"], turn["rewritten_question"]) == (question, "Answer [1].", None)
    assert turn["sources"][0]["text"].startswith("Text of")  # enough to reopen the source panel after a reload
    assert 0 < chat["memory"]["used"] < chat["memory"]["limit"] == 2000


def test_chat_list_is_per_user_and_latest_first(client):
    first = chat_of(ask(client, "hr.officer", "First question?"))
    second = chat_of(ask(client, "hr.officer", "Second question?"))
    ask(client, "procurement.officer", "Procurement question?")
    chats = client.get("/api/chats", headers=login(client, "hr.officer")).json()
    assert [c["id"] for c in chats] == [second, first]
    ask(client, "hr.officer", "Follow-up?", chat_id=first)  # a new question moves the chat to the top
    chats = client.get("/api/chats", headers=login(client, "hr.officer")).json()
    assert [c["id"] for c in chats] == [first, second]
    assert [c["title"] for c in client.get("/api/chats", headers=login(client, "admin")).json()] == []


def test_another_users_chat_looks_missing_even_for_the_admin(client, prompts, memory_llm):
    chat_id = chat_of(ask(client, "hr.officer"))
    calls = len(prompts)
    missing = client.get("/api/chats/9999", headers=login(client, "procurement.officer"))
    assert missing.status_code == 404
    for username in ("procurement.officer", "hr.manager", "admin"):
        headers = login(client, username)
        requests = [
            client.get(f"/api/chats/{chat_id}", headers=headers),
            client.patch(f"/api/chats/{chat_id}", json={"title": "Mine now"}, headers=headers),
            client.delete(f"/api/chats/{chat_id}", headers=headers),
            client.post(f"/api/chats/{chat_id}/continue", headers=headers),
            client.post("/api/ask", json={"question": "What is the procedure?", "chat_id": chat_id}, headers=headers),
        ]
        for response in requests:
            assert response.status_code == 404, (username, response.request.method, response.request.url)
            assert response.json() == missing.json()  # same answer as a chat that does not exist
    assert len(prompts) == calls and memory_llm == []  # no LLM call was made for them
    chat = client.get(f"/api/chats/{chat_id}", headers=login(client, "hr.officer")).json()
    assert chat["title"] == "What is the procedure?" and len(chat["turns"]) == 1  # unchanged


def test_follow_up_is_rewritten_and_the_search_uses_the_rewritten_question(client, prompts, memory_llm):
    chat_id = chat_of(ask(client, "hr.officer", "What is the deadline for a complaint?"))
    assert memory_llm == []  # a first question is not rewritten
    events = ask(client, "hr.officer", "And who do I send it to?", chat_id=chat_id)
    assert [name for name, _ in events] == ["chat", "rewritten", "token", "token", "done"]
    rewritten = "And who do I send it to? (about the procedure)"  # "Standalone question:" prefix removed
    assert events[1][1] == {"question": rewritten}
    assert events[-1][1]["rewritten_question"] == rewritten
    # The rewrite read the questions and answers only: no passage text, no [n] markers.
    rewrite_prompt = memory_llm[0][1]["content"]
    assert rewrite_prompt.startswith("Topic of the conversation (its first question): What is the deadline for a "
                                     "complaint?\n\nConversation:")
    assert "User: What is the deadline for a complaint?\nAssistant: Answer." in rewrite_prompt
    assert "Text of" not in rewrite_prompt and "[1]" not in rewrite_prompt
    assert rewrite_prompt.endswith("Last question: And who do I send it to?")
    # The search embedded the previous question + the rewritten one; the answer step
    # (single-turn) reads the rewritten question alone.
    searched = f"What is the deadline for a complaint?\n{rewritten}"
    assert client.app.state.pipeline.embedder.texts[-1] == searched
    assert prompts[-1].endswith(f"Question: {rewritten}")
    entry = audit(client)[0]
    assert entry["search_text"] == searched
    assert (entry["chat_id"], entry["question"], entry["rewritten_question"]) == (chat_id, "And who do I send it to?",
                                                                                rewritten)
    assert (entry["prompt_tokens"], entry["answer_tokens"], entry["rewrite_prompt_tokens"]) == (1234, 5, 321)
    first = audit(client)[1]
    assert first["rewritten_question"] is None and first["rewrite_prompt_tokens"] is None
    assert first["search_text"] is None  # a first question searches with its own words


def test_follow_up_search_can_use_the_rewritten_question_alone(client, prompts, memory_llm):
    client.app.state.settings.rewrite_search_with_previous = False
    chat_id = chat_of(ask(client, "hr.officer", "What is the deadline for a complaint?"))
    ask(client, "hr.officer", "And who do I send it to?", chat_id=chat_id)
    assert client.app.state.pipeline.embedder.texts[-1] == "And who do I send it to? (about the procedure)"
    assert audit(client)[0]["search_text"] is None


def test_chat_locks_past_its_memory_limit(client, prompts):
    client.app.state.settings.chat_memory_tokens = 20  # one question and answer (about 72 characters) fill it
    events = ask(client, "hr.officer", "What is the procedure for a written complaint?")
    chat_id = chat_of(events)
    state = events[-1][1]["chat"]
    assert state["locked"] is True and state["memory"]["used"] > state["memory"]["limit"] == 20
    calls = len(prompts)
    hr = login(client, "hr.officer")
    response = client.post("/api/ask", json={"question": "And then?", "chat_id": chat_id}, headers=hr)
    assert response.status_code == 409
    assert len(prompts) == calls
    chat = client.get(f"/api/chats/{chat_id}", headers=hr).json()
    assert chat["locked"] is True and len(chat["turns"]) == 1  # still readable


def test_new_chat_with_summary_belongs_to_the_same_user(client, memory_llm):
    client.app.state.settings.chat_memory_tokens = 20
    chat_id = chat_of(ask(client, "hr.officer", "What is the procedure for a written complaint?"))
    hr = login(client, "hr.officer")
    response = client.post(f"/api/chats/{chat_id}/continue", headers=hr)
    assert response.status_code == 200
    new_chat = response.json()
    assert new_chat["continued_from"] == chat_id and new_chat["locked"] is False and new_chat["turns"] == []
    assert new_chat["title"] == "Continued: What is the procedure for a written complaint?"
    # The LLM's summary without [n], then the documents cited, listed by code.
    assert new_chat["summary"].startswith("- Complaints are filed within six months.")
    cited = new_chat["summary"].split("\n\nDocuments cited:\n")[1]  # all chunks have the same vectors here
    assert cited in ("- Title of hr-policy (p. 1)", "- Title of public-guide (p. 1)")
    assert new_chat["memory"]["used"] > 0  # the summary counts in the new chat's memory
    assert [c["id"] for c in client.get("/api/chats", headers=hr).json()] == [new_chat["id"], chat_id]
    assert client.get(f"/api/chats/{new_chat['id']}", headers=login(client, "admin")).status_code == 404
    # The first question of the new chat is a follow-up of the summary: it is rewritten.
    client.app.state.settings.chat_memory_tokens = 2000  # room for two questions in the new chat
    events = ask(client, "hr.officer", "And the deadline?", chat_id=new_chat["id"])
    assert events[1][0] == "rewritten"
    assert "Summary of an earlier chat:\n- Complaints are filed" in memory_llm[-1][1]["content"]
    # Its topic is the first question of the chat it continues, for its later questions too.
    ask(client, "hr.officer", "And for managers?", chat_id=new_chat["id"])
    topic = "Topic of the conversation (its first question): What is the procedure for a written complaint?"
    assert memory_llm[-2][1]["content"].startswith(topic) and memory_llm[-1][1]["content"].startswith(topic)


def test_a_chat_without_answer_cannot_be_summarized(client, monkeypatch):
    def broken_llm(*args):
        raise RuntimeError("Ollama is down")
        yield

    monkeypatch.setattr("app.pipeline.chat_stream", broken_llm)
    chat_id = chat_of(ask(client, "hr.officer"))
    assert client.post(f"/api/chats/{chat_id}/continue", headers=login(client, "hr.officer")).status_code == 400


def test_rename_and_delete_keep_the_audit_log(client):
    chat_id = chat_of(ask(client, "hr.officer"))
    hr = login(client, "hr.officer")
    renamed = client.patch(f"/api/chats/{chat_id}", json={"title": "  Harassment   complaint "}, headers=hr)
    assert renamed.status_code == 200 and renamed.json()["title"] == "Harassment complaint"
    assert client.patch(f"/api/chats/{chat_id}", json={"title": "   "}, headers=hr).status_code == 422
    assert client.patch(f"/api/chats/{chat_id}", json={"title": "x" * 81}, headers=hr).status_code == 422
    assert client.delete(f"/api/chats/{chat_id}", headers=hr).status_code == 204
    assert client.get(f"/api/chats/{chat_id}", headers=hr).status_code == 404
    assert client.get("/api/chats", headers=hr).json() == []
    assert [e["chat_id"] for e in audit(client)] == [chat_id]  # the audit trail does not change


def test_old_database_gets_the_new_audit_columns(tmp_path):
    from sqlalchemy import create_engine, inspect, text

    path = tmp_path / "old.db"
    old = create_engine(f"sqlite:///{path}")
    with old.begin() as connection:  # the Phase 3 audit_log table, with one row
        connection.execute(text("CREATE TABLE audit_log (id INTEGER PRIMARY KEY, question VARCHAR NOT NULL)"))
        connection.execute(text("INSERT INTO audit_log (question) VALUES ('old question')"))
    old.dispose()
    engine = get_engine(path)
    columns = {c["name"] for c in inspect(engine).get_columns("audit_log")}
    assert {"chat_id", "rewritten_question", "prompt_tokens", "answer_tokens", "rewrite_prompt_tokens"} <= columns
    with engine.connect() as connection:
        assert connection.execute(text("SELECT question, chat_id FROM audit_log")).all() == [("old question", None)]
