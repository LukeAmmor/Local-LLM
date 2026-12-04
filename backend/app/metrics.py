"""Retrieval metrics of the Phase 5 evaluation: which chunks hold the answer, and how well they are ranked.

What: plain functions, tested in backend/tests/test_metrics.py.
  is_relevant()          does a chunk hold the answer of a test question?
  recall_at(), reciprocal_rank(), ndcg_at()
                         one question's score; app.evaluate averages them.

Why relevance by document + page (or DOCX section), not by chunk: the test
questions are written once, by people reading pages, and must work for
every chunk size (256, 400 and 800 tokens). A chunk is relevant when it
comes from one of the question's documents and
  - PDF: its pages (page_start..page_end) overlap the question's pages;
  - DOCX: one of its sections is one of the question's headings. A chunk
    covers every section its sentences come from (payload "sections"): a
    big chunk that starts at the end of one section and runs into the next
    one holds both, and is labelled with the first one only.
A question may list two documents (the same rule in the English and the
French version): a chunk of either one counts.

The metrics look at the ranked list of the search (rank 1 = best). Each
function takes that list as relevant / not relevant flags:
  Recall@k   1 if at least one relevant chunk is in the first k, else 0.
             Each question has one answer (sometimes in two language
             versions), so what matters is whether it was found. Averaged,
             it is the share of questions whose answer is in the top k
             (also called hit rate). Recall@5 = what the LLM gets to read.
  MRR        1 / rank of the first relevant chunk (0 if there is none in
             the list), averaged: 1.0 = always first, 0.5 = second on average.
  nDCG@k     rewards having ALL the relevant chunks near the top. DCG adds
             1 / log2(rank + 1) for every relevant chunk in the first k
             (rank 1 counts 1.0, rank 3 counts 0.5). It is divided by the DCG
             of the ideal list (every relevant chunk the asker may read,
             first), so 1.0 = perfect. Small chunks split an answer into
             more relevant chunks: each index is divided by its own ideal.
"""

import math

from app.testset import normalize


def is_relevant(payload: dict, relevant_pages: dict[str, list[int]],
                relevant_sections: dict[str, list[str]]) -> bool:
    """Does this chunk (its Qdrant payload) come from the expected pages or section?"""
    doc_id = payload["doc_id"]
    if doc_id in relevant_pages and payload.get("page_start") is not None:
        first, last = payload["page_start"], payload.get("page_end") or payload["page_start"]
        return any(first <= page <= last for page in relevant_pages[doc_id])
    if doc_id in relevant_sections:
        expected = {normalize(h) for h in relevant_sections[doc_id]}
        covered = payload.get("sections") or [payload.get("section") or ""]
        return any(normalize(section) in expected for section in covered)
    return False


def first_relevant_rank(flags: list[bool]) -> int | None:
    """The rank (1 = first) of the first relevant result, None if there is none."""
    for rank, relevant in enumerate(flags, start=1):
        if relevant:
            return rank
    return None


def recall_at(flags: list[bool], k: int) -> float:
    """1.0 if a relevant result is in the first k, else 0.0."""
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: list[bool]) -> float:
    """1 / rank of the first relevant result, 0.0 if there is none."""
    rank = first_relevant_rank(flags)
    return 1.0 / rank if rank else 0.0


def dcg(flags: list[bool]) -> float:
    """Discounted cumulative gain: 1 / log2(rank + 1) for every relevant result."""
    return sum(1.0 / math.log2(rank + 1) for rank, relevant in enumerate(flags, start=1) if relevant)


def ndcg_at(flags: list[bool], k: int, n_relevant: int) -> float:
    """DCG of the first k results / DCG of the ideal list (n_relevant relevant results first)."""
    ideal = dcg([True] * min(n_relevant, k))
    return dcg(flags[:k]) / ideal if ideal else 0.0
