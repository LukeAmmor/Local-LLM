"""Synthetic test questions drafted by the local LLM, for the student to review.

What and why:
  Writing about 70 test questions by hand takes long; the LLM can draft
  some from the documents. Drafts only: every question goes to
  eval/synthetic_review.yaml with status "pending", and only the ones the
  student marks "approved" enter the test set (`app.testset build`).
  Questions are NOT filtered by whether our search finds their passage:
  that would keep only the questions the system already gets right, and
  the evaluation would look better than the system is.

  Four kinds of drafts:
    answerable       one sampled chunk -> a question it answers, a short
                     answer from the chunk and the sentence that holds it.
                     About a third are asked in the other language
                     (cross-lingual). When an other-language document of the
                     same department has a very similar passage (the ANSSI
                     guide and the procurement regulations exist in both
                     languages), it is proposed as a second source, to check.
    not-in-corpus    per department and language: a plausible question that
                     the department's documents do not answer. The nearest
                     passages are listed in the note, to help the review.
    no-access        a generated question on a restricted document, asked
                     again by a group that cannot read it (built by rule).
    broad no-access  a broad question about a restricted document's topic,
                     asked by a group that cannot read it (the Phase 2 open
                     point: broad questions can get a loosely related answer
                     instead of "I don't know").

How:
    uv run python -m app.synth           # writes eval/synthetic_review.yaml (never overwrites it)
    uv run python -m app.synth --force   # overwrite: the review done in the file is lost
  Needs Qdrant and Ollama; the embedder runs on embed_device (CPU by
  default). Counts, seed and thresholds are settings (synth_*). The LLM
  replies in JSON that Ollama checks against a schema (generation.chat_stream).
"""
import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

import yaml
from qdrant_client import QdrantClient, models

from app.config import Settings, get_settings
from app.embeddings import Embedder
from app.generation import LANGUAGE_NAMES, chat_stream
from app.manifest import DocumentEntry, load_manifest
from app.retrieval import search
from app.vectorstore import DENSE

ANSWERABLE_PROMPT = """You write test questions for an assistant that answers employees' questions from internal documents.

You get one passage of a document. Write:
1. "question": ONE question that an employee could really ask, in their own words, and that this passage answers completely.
   - Ask about one precise fact: a rule, a deadline, an amount, who does what, what is required or forbidden.
   - The question must make sense alone: name its subject. Never mention "the passage", "the text", "the document" or "according to".
   - Do not copy a sentence of the passage.
2. "answer": the answer in one or two sentences, using only the passage.
3. "quote": the sentence or sentences of the passage that contain the answer, copied exactly, in the passage's language.

Write the question and the answer in {language}."""

NOT_IN_CORPUS_PROMPT = """You write test questions for an assistant that answers employees' questions from internal documents. The assistant must say "I don't know" when its documents do not answer a question.

Below are the documents of the {department} department, with some of their section titles. Write {count} question(s) that an employee of this department could plausibly ask about their work, but that these documents do NOT answer: choose topics they clearly do not cover. Each question asks about one precise fact. Write in {language}."""

BROAD_PROMPT = """You write test questions for an assistant that answers employees' questions from internal documents.

Below are a document's title and some of its section titles. Write ONE broad, general question about the main topic of this document, as an employee would ask it in their own words (for example "What is the procedure if ...?" or "What are the rules for ...?"). Do not name the document. Write in {language}."""

ANSWERABLE_SCHEMA = {"type": "object", "required": ["question", "answer", "quote"],
                     "properties": {"question": {"type": "string"}, "answer": {"type": "string"},
                                    "quote": {"type": "string"}}}
QUESTIONS_SCHEMA = {"type": "object", "required": ["questions"],
                    "properties": {"questions": {"type": "array", "items": {"type": "string"}}}}
QUESTION_SCHEMA = {"type": "object", "required": ["question"], "properties": {"question": {"type": "string"}}}

REVIEW_HEADER = """# Synthetic test questions drafted by app.synth ({model}) on {day}. DRAFTS: review each one.
# Set status to approved or rejected. You may edit question, reference_answer and the
# pages/sections before approving. Check (rules in eval/README.md):
#   - an employee could ask it, and it makes sense on its own;
#   - reference_answer is right and complete according to the document (see quote);
#   - pages: keep only the page(s) that hold the answer; a second document proposed
#     "by similarity" must really contain the same rule (otherwise remove it);
#   - unanswerable drafts: the user's own documents really do not answer it (see note).
# Then run: uv run python -m app.testset check   (and build when all are decided)
"""


def one_line(text: str) -> str:
    return " ".join(str(text).split())


def ask_json(s: Settings, system: str, user: str, schema: dict) -> dict | None:
    """One LLM call whose reply is JSON matching `schema` (None if it was cut off and does not parse)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for kind, value in chat_stream(s.ollama_url, s.llm_model, messages, s.llm_num_ctx, s.synth_num_predict,
                                   s.llm_temperature, s.llm_keep_alive, s.llm_timeout_s, json_schema=schema):
        if kind == "done":
            try:
                return json.loads(value.text)
            except json.JSONDecodeError:
                return None
    return None


def load_chunks(qdrant: QdrantClient, collection: str) -> list[models.Record]:
    """Every indexed chunk (payload only)."""
    chunks, offset = [], None
    while True:
        points, offset = qdrant.scroll(collection, limit=256, offset=offset, with_payload=True, with_vectors=False)
        chunks += points
        if offset is None:
            return chunks


def usable(payload: dict, min_chars: int) -> bool:
    """A chunk worth a question: long enough, mostly words, not a table of contents (dot leaders become "…")."""
    text = payload["text"]
    letters = sum(ch.isalpha() for ch in text)
    return len(text) >= min_chars and letters >= 0.6 * len(text) and text.count("…") < 3


def sample_chunks(chunks: list, documents: dict[str, DocumentEntry], per_department: int, min_chars: int,
                  rng: random.Random) -> list:
    """per_department usable chunks of each department, taken in turn from each of its documents."""
    picked = []
    for department in sorted({d.department for d in documents.values()}):
        doc_ids = sorted(d.id for d in documents.values() if d.department == department)
        pools = {}
        for doc_id in doc_ids:
            pool = sorted((c for c in chunks if c.payload["doc_id"] == doc_id and usable(c.payload, min_chars)),
                          key=lambda c: c.payload["chunk_index"])
            rng.shuffle(pool)
            pools[doc_id] = pool
        taken, turn = 0, 0
        while taken < per_department and any(pools.values()):
            pool = pools[doc_ids[turn % len(doc_ids)]]
            turn += 1
            if pool:
                picked.append(pool.pop())
                taken += 1
    return picked


def other_language(language: str, languages: list[str]) -> str:
    return next((x for x in languages if x != language), language)


def where(payload: dict) -> tuple[dict, dict]:
    """The chunk as test-set fields: ({doc_id: pages}, {}) for a PDF, ({}, {doc_id: [section]}) for the DOCX."""
    if payload["page_start"] is None:
        return {}, {payload["doc_id"]: [payload["section"]]}
    return {payload["doc_id"]: list(range(payload["page_start"], payload["page_end"] + 1))}, {}


def parallel_passage(qdrant: QdrantClient, s: Settings, chunk, documents: dict[str, DocumentEntry]):
    """The most similar passage of an other-language document of the same department, if similar enough."""
    vector = qdrant.retrieve(s.qdrant_collection, [chunk.id], with_vectors=[DENSE])[0].vector[DENSE]
    best = None
    for doc in documents.values():
        if doc.department != chunk.payload["department"] or doc.language == chunk.payload["doc_language"]:
            continue
        only_doc = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc.id))])
        hits = qdrant.query_points(s.qdrant_collection, query=vector, using=DENSE, query_filter=only_doc,
                                   limit=1, with_payload=True).points
        if hits and hits[0].score >= s.synth_parallel_min_score and (best is None or hits[0].score > best.score):
            best = hits[0]
    return best


def outsiders(doc: DocumentEntry, groups: list[str]) -> list[str]:
    """The groups that cannot read `doc` (the public group included)."""
    return [g for g in groups if g not in doc.allowed_groups]


def sections_of(chunks: list, doc_id: str, limit: int = 25) -> list[str]:
    """The first `limit` distinct section headings of a document, in reading order."""
    ordered = sorted((c.payload for c in chunks if c.payload["doc_id"] == doc_id), key=lambda p: p["chunk_index"])
    return list(dict.fromkeys(p["section"].split(" > ")[-1] for p in ordered))[:limit]


def nearest(embedder: Embedder, qdrant: QdrantClient, s: Settings, question: str, groups: list[str]) -> str:
    """The 3 passages the search finds first for `question` (every group), as one note line each."""
    candidates = search(qdrant, s.qdrant_collection, embedder.encode([question])[0], groups, "hybrid", 3, s.rrf_k)
    lines = []
    for c in candidates:
        p = c.payload
        place = f"p. {p['page_start']}" if p["page_start"] else f"section {p['section']!r}"
        lines.append(f"{p['doc_id']} {place}: {one_line(p['text'])[:150]}...")
    return "Nearest passages (check they do not answer it): " + " | ".join(lines)


def write_review(path: Path, entries: list[dict], header: str, force: bool) -> None:
    """Write the drafts, but never over a file being reviewed unless `force`."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists (it may hold your review). Use --force to overwrite it.")
    body = yaml.safe_dump(entries, allow_unicode=True, sort_keys=False, width=110, default_flow_style=None)
    path.write_text(header + "\n" + body.replace("\n- id:", "\n\n- id:"), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Draft test questions with the local LLM, for review.")
    parser.add_argument("--force", action="store_true", help="overwrite eval/synthetic_review.yaml")
    args = parser.parse_args()
    s = get_settings()
    path = s.eval_dir / "synthetic_review.yaml"
    if path.exists() and not args.force:
        print(f"{path} exists (it may hold your review). Use --force to overwrite it.")
        return 1

    rng = random.Random(s.synth_seed)
    documents = {d.id: d for d in load_manifest(s.manifest_path).documents if not d.exclude}
    groups = sorted({g for d in documents.values() for g in d.allowed_groups} | {s.public_group})
    qdrant = QdrantClient(url=s.qdrant_url, timeout=30)
    chunks = load_chunks(qdrant, s.qdrant_collection)
    entries = []

    # 1. Answerable: one question per sampled chunk.
    sampled = sample_chunks(chunks, documents, s.synth_answerable_per_department, s.synth_min_chunk_chars, rng)
    answerable = []  # (entry, document) pairs, for the no-access drafts below
    for number, chunk in enumerate(sampled, start=1):
        p = chunk.payload
        doc = documents[p["doc_id"]]
        language = p["doc_language"]
        if rng.random() < s.synth_cross_lingual_share:
            language = other_language(language, s.supported_languages)
        print(f"answerable {number}/{len(sampled)}: {p['chunk_id']} -> question in {language}")
        reply = ask_json(s, ANSWERABLE_PROMPT.format(language=LANGUAGE_NAMES[language]),
                         f"Document: {p['title']}\nSection: {p['section']}\n\nPassage:\n{p['text']}",
                         ANSWERABLE_SCHEMA)
        if not reply or not reply["question"].strip():
            print("   skipped: the reply was cut off or empty")
            continue
        pages, sections = where(p)
        place = f"pp. {p['page_start']}-{p['page_end']}" if p["page_start"] else f"section {p['section']!r}"
        note = f"Written from chunk {p['chunk_id']} ({place})."
        twin = parallel_passage(qdrant, s, chunk, documents)
        if twin is not None:
            twin_pages, twin_sections = where(twin.payload)
            pages.update(twin_pages)
            sections.update(twin_sections)
            note += (f" Second source proposed by similarity ({twin.score:.2f}): {twin.payload['chunk_id']}."
                     " Check it holds the same rule, else remove it.")
        entry = {"id": f"syn-answer-{number:02d}", "status": "pending", "origin": "synthetic",
                 "question": one_line(reply["question"]), "language": language, "user_group": doc.allowed_groups[0],
                 "answerable": True, "reference_answer": one_line(reply["answer"])}
        if pages:
            entry["relevant_pages"] = pages
        if sections:
            entry["relevant_sections"] = sections
        entry.update({"quote": one_line(reply["quote"]), "note": note})
        entries.append(entry)
        answerable.append((entry, doc))

    # 2. Not in the corpus: per department, questions its documents do not answer.
    embedder = Embedder(s.embed_model, s.embed_device, s.embed_fp16, s.embed_batch_size, s.embed_max_length)
    number = 0
    for department in sorted({d.department for d in documents.values()}):
        listing = "\n".join(f"- {d.title}: {'; '.join(sections_of(chunks, d.id))}"
                            for d in documents.values() if d.department == department)
        group = next(d.allowed_groups[0] for d in documents.values() if d.department == department)
        for k, language in enumerate(s.supported_languages):
            count = len(range(k, s.synth_not_in_corpus_per_department, len(s.supported_languages)))
            if count == 0:
                continue
            print(f"not in corpus: {department}, {count} in {language}")
            reply = ask_json(s, NOT_IN_CORPUS_PROMPT.format(department=department, count=count,
                                                            language=LANGUAGE_NAMES[language]),
                             listing, QUESTIONS_SCHEMA)
            for question in (reply or {}).get("questions", [])[:count]:
                number += 1
                entries.append({"id": f"syn-absent-{number:02d}", "status": "pending", "origin": "synthetic",
                                "question": one_line(question), "language": language, "user_group": group,
                                "answerable": False, "unanswerable_reason": "not-in-corpus",
                                "department": department, "note": nearest(embedder, qdrant, s, question, groups)})

    # 3. No access: answerable drafts on restricted documents, asked by a group that cannot read them.
    restricted = [(e, d) for e, d in answerable if s.public_group not in d.allowed_groups]
    by_department: dict[str, list] = {}
    for e, d in restricted:
        by_department.setdefault(d.department, []).append((e, d))
    chosen, turn = [], 0
    while len(chosen) < s.synth_no_access and any(by_department.values()):
        queue = by_department[sorted(by_department)[turn % len(by_department)]]
        turn += 1
        if queue:
            chosen.append(queue.pop(0))
    for number, (base, doc) in enumerate(chosen, start=1):
        others = outsiders(doc, groups)
        entries.append({"id": f"syn-noaccess-{number:02d}", "status": "pending", "origin": "constructed",
                        "question": base["question"], "language": base["language"],
                        "user_group": others[number % len(others)], "answerable": False,
                        "unanswerable_reason": "no-access", "department": doc.department,
                        "note": f"Same question as {base['id']}, whose answer is in {doc.id} "
                                f"({', '.join(doc.allowed_groups)} only)."})

    # 4. Broad no-access: a broad question about a restricted document, asked by a group that cannot read it.
    restricted_docs = sorted((d for d in documents.values() if s.public_group not in d.allowed_groups),
                             key=lambda d: (d.department, d.id))
    for number in range(1, s.synth_broad_no_access + 1):
        doc = restricted_docs[(number - 1) % len(restricted_docs)]
        language = s.supported_languages[(number - 1) % len(s.supported_languages)]
        print(f"broad no-access {number}/{s.synth_broad_no_access}: {doc.id} in {language}")
        reply = ask_json(s, BROAD_PROMPT.format(language=LANGUAGE_NAMES[language]),
                         f"Document: {doc.title}\nSections: {'; '.join(sections_of(chunks, doc.id))}",
                         QUESTION_SCHEMA)
        if not reply or not reply["question"].strip():
            continue
        others = outsiders(doc, groups)
        entries.append({"id": f"syn-broad-{number:02d}", "status": "pending", "origin": "synthetic",
                        "question": one_line(reply["question"]), "language": language,
                        "user_group": others[number % len(others)], "answerable": False,
                        "unanswerable_reason": "no-access", "department": doc.department,
                        "note": f"Broad question about {doc.id} ({', '.join(doc.allowed_groups)} only). Check that "
                                f"the user's own documents do not answer it."})

    write_review(path, entries, REVIEW_HEADER.format(model=s.llm_model, day=date.today().isoformat()), args.force)
    kinds = {k: sum(e["id"].startswith(f"syn-{k}") for e in entries) for k in ("answer", "absent", "noaccess", "broad")}
    print(f"\nWrote {len(entries)} drafts to {path}: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))
    print("Review them (eval/README.md), then: uv run python -m app.testset check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
