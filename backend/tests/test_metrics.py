"""Tests of the retrieval metrics (app.metrics), with values worked out by hand."""
import math

import pytest

from app.metrics import first_relevant_rank, is_relevant, ndcg_at, recall_at, reciprocal_rank

PAGES = {"policy-en": [3, 4]}
SECTIONS = {"regs-fr": ["Délai de remise des Offres"]}


def pdf_chunk(doc_id, first, last):
    return {"doc_id": doc_id, "page_start": first, "page_end": last, "section": "Rules"}


def test_a_pdf_chunk_is_relevant_when_its_pages_overlap_the_expected_pages():
    assert is_relevant(pdf_chunk("policy-en", 3, 3), PAGES, SECTIONS)
    assert is_relevant(pdf_chunk("policy-en", 2, 3), PAGES, SECTIONS)  # starts before, ends on page 3
    assert is_relevant(pdf_chunk("policy-en", 4, 6), PAGES, SECTIONS)
    assert not is_relevant(pdf_chunk("policy-en", 5, 6), PAGES, SECTIONS)
    assert not is_relevant(pdf_chunk("guide-en", 3, 3), PAGES, SECTIONS)  # right page, other document


def test_a_docx_chunk_is_relevant_when_its_section_is_expected():
    docx = {"doc_id": "regs-fr", "page_start": None, "page_end": None, "section": "délai de remise  des offres"}
    assert is_relevant(docx, PAGES, SECTIONS)  # case and spaces do not matter
    assert not is_relevant(docx | {"section": "Annexe"}, PAGES, SECTIONS)


def test_a_docx_chunk_that_runs_into_the_expected_section_is_relevant():
    # Labelled with the section it starts in, but it covers the expected one too.
    docx = {"doc_id": "regs-fr", "page_start": None, "page_end": None, "section": "Engagement précoce",
            "sections": ["Engagement précoce", "Délai de remise des Offres"]}
    assert is_relevant(docx, PAGES, SECTIONS)
    assert not is_relevant(docx | {"sections": ["Engagement précoce"]}, PAGES, SECTIONS)


def test_recall_and_reciprocal_rank():
    flags = [False, False, True, False, True]
    assert first_relevant_rank(flags) == 3
    assert (recall_at(flags, 2), recall_at(flags, 3), recall_at(flags, 5)) == (0.0, 1.0, 1.0)
    assert reciprocal_rank(flags) == pytest.approx(1 / 3)
    assert (first_relevant_rank([False] * 4), reciprocal_rank([False] * 4)) == (None, 0.0)


def test_ndcg_is_one_for_the_ideal_list_and_lower_when_relevant_chunks_come_late():
    assert ndcg_at([True, True, False], k=10, n_relevant=2) == pytest.approx(1.0)
    # One relevant chunk out of two found, at rank 2: (1/log2(3)) / (1 + 1/log2(3)).
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at([False, True, False], k=10, n_relevant=2) == pytest.approx(expected)
    assert ndcg_at([False, False, True], k=2, n_relevant=1) == 0.0  # outside the first k
    assert ndcg_at([True], k=10, n_relevant=0) == 0.0  # nothing relevant in the index: no score
    # More relevant chunks than k: the ideal list is k relevant chunks.
    assert ndcg_at([True] * 3, k=3, n_relevant=8) == pytest.approx(1.0)
