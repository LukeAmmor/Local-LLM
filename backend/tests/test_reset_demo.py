"""Tests of scripts/reset_demo.py: it deletes data, so check what goes, what stays and that the backup is whole."""
import importlib.util
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
from sqlmodel import Session

from app.config import REPO_ROOT
from app.db import AuditEntry, ChatTurn, Document, add_audit_entry, create_chat, get_engine, record_indexed, save_user

# scripts/ is not a package: load the file itself.
spec = importlib.util.spec_from_file_location("reset_demo", REPO_ROOT / "scripts" / "reset_demo.py")
reset_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reset_demo)

FULL = {"chats": 1, "chat_turns": 1, "audit_log": 1, "users": 1, "documents": 1, "indexed_documents": 1}
EMPTIED = {**FULL, "chats": 0, "chat_turns": 0, "audit_log": 0}


def audit_entry() -> AuditEntry:
    return AuditEntry(created_at=datetime.now(timezone.utc), username="hr.officer", role="employee", user_groups=["hr"],
                      groups=["hr", "public"], question="q", language="en", mode="hybrid", reranked=True,
                      retrieved=[], passages=[], status="ok", seconds=1.0)


@pytest.fixture
def db_path(tmp_path):
    """The app's real tables, with one row in each."""
    path = tmp_path / "app.db"
    engine = get_engine(path)
    with Session(engine) as session:
        save_user(session, "hr.officer", "HR Officer", "employee", ["hr"], "hash")
        session.add(Document(doc_id="d1", title="t", department="hr", language="en", allowed_groups=["hr"],
                             path="d1.pdf", source_url="https://example.org"))
        record_indexed(session, "d1", "kb", "sha", "key", 3)
        chat = create_chat(session, "hr.officer", "first chat")
        session.add(ChatTurn(chat_id=chat.id, created_at=chat.created_at, question="q", language="en", sources=[],
                             invalid_citations=[], status="ok", seconds=1.0))
        add_audit_entry(session, audit_entry())
    engine.dispose()
    return path


def counts(path) -> dict[str, int]:
    with closing(sqlite3.connect(path)) as connection:
        return reset_demo.count_rows(connection)


def test_reset_empties_chats_and_audit_log_only_and_keeps_a_full_backup(db_path):
    assert counts(db_path) == FULL
    backup_path = reset_demo.reset(db_path)
    assert counts(db_path) == EMPTIED
    assert counts(backup_path) == FULL

    engine = get_engine(db_path)
    with Session(engine) as session:  # the app still works on it, and the audit log counts from 1 again
        assert add_audit_entry(session, audit_entry()) == 1
    engine.dispose()


def test_nothing_is_deleted_when_the_backup_is_not_complete(db_path, monkeypatch):
    real_count = reset_demo.count_rows
    sizes = iter([{"chats": 0}, {"chats": 1}])  # the copy, then the original
    monkeypatch.setattr(reset_demo, "count_rows", lambda connection: next(sizes))
    with pytest.raises(RuntimeError, match="nothing was deleted"):
        reset_demo.reset(db_path)
    monkeypatch.setattr(reset_demo, "count_rows", real_count)
    assert counts(db_path) == FULL


def test_without_a_yes_nothing_changes(db_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(db_path.parent))
    reset_demo.get_settings.cache_clear()
    monkeypatch.setattr("sys.argv", ["reset_demo.py"])
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    try:
        assert reset_demo.main() == 1
    finally:
        reset_demo.get_settings.cache_clear()  # the other tests read the normal settings again
    assert counts(db_path) == FULL
    assert list(db_path.parent.glob("*backup*")) == []
