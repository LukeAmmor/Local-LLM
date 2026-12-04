"""Tests of the Phase 5 test-set tools: the question checks (app.testset) and the draft helpers (app.synth).

The corpus is built in memory (no Qdrant, no PDF): an English HR policy
(PDF, 4 pages), a French procurement regulation (DOCX, sections only) and
an English public guide (PDF, 10 pages).
"""
import random
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.manifest import DocumentEntry
from app.synth import outsiders, sample_chunks, usable, where, write_review
from app.testset import Corpus, DraftQuestion, EvalQuestion, check, gather, normalize, record


def document(doc_id, department, language, group, path):
    return DocumentEntry(id=doc_id, title=f"Title of {doc_id}", path=path, department=department,
                         language=language, allowed_groups=[group], source_url="https://example.org")


DOCS = {
    "policy-en": document("policy-en", "hr", "en", "hr", "hr/policy-en.pdf"),
    "regs-fr": document("regs-fr", "procurement", "fr", "procurement", "procurement/regs-fr.docx"),
    "guide-en": document("guide-en", "public", "en", "public", "public/guide-en.pdf"),
}
CORPUS = Corpus(documents=DOCS, page_counts={"policy-en": 4, "guide-en": 10},
                sections={"regs-fr": {normalize("Délai de remise des Offres")}}, public_group="public")
S = Settings(_env_file=None)


def problems(**fields):
    base = {"id": "hw-01", "question": "Dans quel délai dois-je déposer une plainte ?", "language": "fr",
            "user_group": "hr", "reference_answer": "Dans les six mois.", "relevant_pages": {"policy-en": [3]}}
    return check(EvalQuestion(**(base | fields)), CORPUS, S)


def test_a_valid_answerable_question_has_no_problem():
    assert problems() == ([], [])


def test_answerable_questions_need_an_answer_and_existing_pages():
    errors, _ = problems(reference_answer="  ", relevant_pages={"policy-en": [3, 9]})
    assert "reference_answer is missing" in errors
    assert "policy-en has pages 1-4: invalid pages [9]" in errors
    errors, _ = problems(relevant_pages={})
    assert errors == ["give relevant_pages (PDF) or relevant_sections (DOCX)"]
    errors, _ = problems(relevant_pages={"nowhere-en": [1]})
    assert errors == ["unknown or excluded document 'nowhere-en'"]


def test_docx_documents_are_given_by_section_heading():
    ok = {"user_group": "procurement", "relevant_pages": {},
          "relevant_sections": {"regs-fr": ["délai de remise  des offres"]}}  # case and spaces do not matter
    assert problems(**ok) == ([], [])
    errors, _ = problems(user_group="procurement", relevant_pages={"regs-fr": [2]})
    assert errors == ["regs-fr is a DOCX (no pages): give relevant_sections"]
    errors, _ = problems(user_group="procurement", relevant_pages={}, relevant_sections={"regs-fr": ["Annexe"]})
    assert errors == ["regs-fr: no such section heading ['Annexe'] (copy it from a citation)"]


def test_the_asker_must_be_able_to_read_an_answerable_question_s_documents():
    errors, _ = problems(user_group="procurement")
    assert errors == ["user_group procurement cannot read policy-en (hr)"]
    assert problems(relevant_pages={"guide-en": [2]})[0] == []  # public documents: everyone
    assert problems(user_group="all")[0] == []  # "all" reads every group, like the admin
    assert problems(user_group="finance")[0][0].startswith("unknown user_group 'finance'")


def test_unanswerable_questions():
    no_access = {"answerable": False, "unanswerable_reason": "no-access", "department": "hr",
                 "user_group": "procurement", "reference_answer": None, "relevant_pages": {}}
    assert problems(**no_access) == ([], [])
    errors, _ = problems(**(no_access | {"relevant_pages": {"policy-en": [3]}, "reference_answer": "Six mois."}))
    assert "an unanswerable question has no relevant_pages or relevant_sections" in errors
    assert any(e.startswith("an unanswerable question has no reference_answer") for e in errors)
    errors, _ = problems(**(no_access | {"user_group": "hr"}))  # hr can read the hr documents
    assert errors == ["no-access, but user_group hr can read policy-en"]
    errors, _ = problems(**(no_access | {"unanswerable_reason": None, "department": None}))
    assert "unanswerable_reason is missing (no-access or not-in-corpus)" in errors
    assert any(e.startswith("department is required") for e in errors)


def test_a_language_that_does_not_match_the_question_is_a_warning():
    assert problems(language="en") == ([], ["language is 'en' but the question looks 'fr'"])


def test_a_misspelt_field_is_refused_and_text_is_stripped():
    with pytest.raises(ValidationError):
        EvalQuestion(id="hw-01", question="Quel délai ?", language="fr", user_group="hr", relevant_page={})
    q = EvalQuestion(id="hw-01", question="Quel délai ?", language="fr", user_group="hr",
                     reference_answer="Six mois.\n", relevant_pages={"policy-en": [4, 3, 3]})
    assert q.reference_answer == "Six mois."
    line = record(q, CORPUS, "handwritten")
    assert (line["relevant_doc_ids"], line["relevant_pages"], line["department"]) == (["policy-en"],
                                                                                       {"policy-en": [3, 4]}, "hr")
    assert "quote" not in line and "note" not in line


def test_a_question_s_own_origin_replaces_the_file_s_default(tmp_path):
    question = ('- id: {id}\n  question: "Dans quel délai ?"\n  language: fr\n  user_group: hr\n'
                '  reference_answer: Six mois.\n  relevant_pages: {{policy-en: [3]}}\n')
    (tmp_path / "handwritten.yaml").write_text(question.format(id="hw-01") + "  origin: assisted\n"
                                               + question.format(id="hw-02"), encoding="utf-8")
    records, errors, _, _ = gather(Settings(_env_file=None, eval_dir=tmp_path), CORPUS, approved_only=True)
    assert errors == []
    assert [(r["id"], r["origin"]) for r in records] == [("hw-01", "assisted"), ("hw-02", "handwritten")]


def test_drafts_carry_a_status():
    draft = DraftQuestion(id="syn-answer-01", question="Quel délai ?", language="fr", user_group="hr")
    assert (draft.status, draft.origin) == ("pending", "synthetic")
    with pytest.raises(ValidationError):
        DraftQuestion(id="syn-answer-01", question="Quel délai ?", language="fr", user_group="hr", status="ok")


def chunk(doc_id, index, text="Employees must file a written complaint within six months. " * 12,
          page=1, section="Rules"):
    payload = {"doc_id": doc_id, "chunk_index": index, "text": text, "page_start": page, "page_end": page,
               "section": section}
    return SimpleNamespace(id=index, payload=payload)


def test_usable_chunks_are_long_prose_not_tables_of_contents():
    assert usable(chunk("policy-en", 0).payload, 600)
    assert not usable(chunk("policy-en", 0, text="Short heading").payload, 600)
    assert not usable(chunk("policy-en", 0, text="Principle 7 … 9 Harassment … 9 Gifts … 10 " * 20).payload, 600)
    assert not usable(chunk("policy-en", 0, text="12.5 | 13.0 | 14.2 | " * 60).payload, 600)


def test_sampling_takes_each_department_s_documents_in_turn_and_is_repeatable():
    docs = DOCS | {"code-en": document("code-en", "hr", "en", "hr", "hr/code-en.pdf")}
    chunks = [chunk(d, i) for d in ("policy-en", "code-en") for i in range(5)] + [chunk("guide-en", 0)]
    first = sample_chunks(chunks, docs, 4, 600, random.Random(1))
    hr = [c.payload["doc_id"] for c in first if c.payload["doc_id"] in ("policy-en", "code-en")]
    assert sorted(hr) == ["code-en", "code-en", "policy-en", "policy-en"]  # 2 + 2: in turn
    assert [c.payload["doc_id"] for c in first].count("guide-en") == 1  # only one usable chunk there
    again = sample_chunks(chunks, docs, 4, 600, random.Random(1))
    assert [(c.payload["doc_id"], c.payload["chunk_index"]) for c in again] == \
           [(c.payload["doc_id"], c.payload["chunk_index"]) for c in first]


def test_where_gives_pages_for_a_pdf_and_the_section_for_the_docx():
    pdf = chunk("policy-en", 0).payload | {"page_end": 2}
    assert where(pdf) == ({"policy-en": [1, 2]}, {})
    docx = chunk("regs-fr", 0, page=None, section="Délai de remise des Offres").payload
    assert where(docx) == ({}, {"regs-fr": ["Délai de remise des Offres"]})


def test_no_access_drafts_are_asked_by_groups_that_cannot_read_the_document():
    assert outsiders(DOCS["policy-en"], ["hr", "it-security", "procurement", "public"]) == \
           ["it-security", "procurement", "public"]


def test_the_review_file_is_never_overwritten_by_accident(tmp_path):
    path = tmp_path / "synthetic_review.yaml"
    write_review(path, [{"id": "syn-answer-01", "status": "pending"}], "# header\n", force=False)
    path.write_text(path.read_text(encoding="utf-8").replace("pending", "approved"), encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_review(path, [{"id": "syn-answer-01", "status": "pending"}], "# header\n", force=False)
    assert "approved" in path.read_text(encoding="utf-8")  # the review is still there
