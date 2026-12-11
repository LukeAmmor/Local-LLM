"""Tests of the app.evaluate helpers that need no model: question kinds, and reading a stopped run back."""
from app.evaluate import question_kind, read_rows


def test_question_kind_separates_broad_and_precise_no_access_questions():
    assert question_kind({"id": "hw-01", "answerable": True}) == "answerable"
    assert question_kind({"id": "syn-broad-01", "answerable": False,
                          "unanswerable_reason": "no-access"}) == "no-access (broad)"
    assert question_kind({"id": "syn-noaccess-01", "answerable": False,
                          "unanswerable_reason": "no-access"}) == "no-access (precise)"
    assert question_kind({"id": "hw-23", "answerable": False,
                          "unanswerable_reason": "not-in-corpus"}) == "not-in-corpus"


def test_read_rows_keeps_whole_lines_and_drops_a_broken_last_line(tmp_path):
    path = tmp_path / "answers.jsonl"
    # A run stopped in the middle of writing its second row.
    path.write_text('{"id": "q1", "config": "c400:dense"}\n{"id": "q2", "con', encoding="utf-8")
    assert read_rows(path) == [{"id": "q1", "config": "c400:dense"}]
    assert read_rows(tmp_path / "missing.jsonl") == []  # nothing to resume: start from zero
