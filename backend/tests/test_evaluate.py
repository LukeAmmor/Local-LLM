"""Tests of the app.evaluate helpers that need no model: question kinds, reading a stopped run back,
what RAGAS reads, and the RAGAS judge adapter with a fake Ollama."""
import pytest
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.evaluate import question_kind, ragas_inputs, read_rows
from app.generation import LLMReply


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


def test_ragas_reads_the_answer_without_markers_and_the_passages_as_the_llm_read_them():
    row = {"question": "Who decides?", "answer": "The HRD decides [1]. It answers within a month [1, 2].",
           "passages": [{"label": "[1] ILO Circular 543, p. 2", "text": "The HRD decides."},
                        {"label": "[2] ILO Circular 543, p. 3", "text": "Within one month."}]}
    inputs = ragas_inputs(row, "The Human Resources Director.")
    assert inputs["response"] == "The HRD decides. It answers within a month."
    assert inputs["retrieved_contexts"] == ["[1] ILO Circular 543, p. 2\nThe HRD decides.",
                                            "[2] ILO Circular 543, p. 3\nWithin one month."]
    assert (inputs["user_input"], inputs["reference"]) == ("Who decides?", "The Human Resources Director.")


class Verdict(BaseModel):
    verdict: int


def fake_ollama(text: str, sent: dict, done_reason: str = "stop"):
    """A stand-in for generation.chat_stream that records the request and returns `text`."""
    def chat_stream(url, model, messages, num_ctx, num_predict, temperature, keep_alive, timeout, json_schema=None):
        sent.update(num_ctx=num_ctx, temperature=temperature, schema=json_schema, prompt=messages[0]["content"])
        yield "done", LLMReply(text=text, prompt_tokens=120, answer_tokens=5, prompt_seconds=0.04,
                               answer_seconds=0.1, load_seconds=0.0, done_reason=done_reason)
    return chat_stream


def test_the_judge_asks_ollama_for_the_reply_schema_and_records_the_call(monkeypatch):
    judge_module = pytest.importorskip("app.judge")  # needs ragas (the `eval` dependency group)
    sent = {}
    monkeypatch.setattr(judge_module, "chat_stream", fake_ollama('{"verdict": 1}', sent))
    judge = judge_module.OllamaJudge(Settings(judge_num_ctx=8192, llm_temperature=0.0))
    judge.metric = "context_precision"
    assert judge.generate("Is this passage useful?", Verdict).verdict == 1
    assert sent["schema"] == Verdict.model_json_schema()  # Ollama constrains the reply to this shape
    assert (sent["num_ctx"], sent["temperature"], sent["prompt"]) == (8192, 0.0, "Is this passage useful?")
    assert judge.calls[0]["metric"] == "context_precision" and judge.calls[0]["reply"] == '{"verdict": 1}'


def test_a_reply_cut_at_num_predict_is_an_error_not_a_score(monkeypatch):
    judge_module = pytest.importorskip("app.judge")
    monkeypatch.setattr(judge_module, "chat_stream", fake_ollama('{"verd', {}, done_reason="length"))
    judge = judge_module.OllamaJudge(Settings())
    with pytest.raises(ValidationError):
        judge.generate("prompt", Verdict)
    assert judge.calls[0]["done_reason"] == "length"  # still recorded, for the report
