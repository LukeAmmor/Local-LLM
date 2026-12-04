"""The Phase 5 test set: the question format, its checks, and the build of eval/testset.jsonl.

What and why:
  The evaluation asks every test question as a user of one group and
  compares what comes back with what should come back. A question is
  written once in YAML (easy to write and review by hand) and checked
  against the real corpus: the documents exist and are indexed, the pages
  exist in the PDF, the DOCX sections exist in the index, the asker's group
  can read the documents of an answerable question, and so on. `build`
  merges the three source files into eval/testset.jsonl (one JSON object
  per line), the file every evaluation step reads.

  Source files (eval/README.md explains how to write them):
    eval/candidates.yaml        questions found while building the app (Phases 2-4)
    eval/handwritten.yaml       the student's questions ("origin: assisted" when
                                drafted with an AI assistant from the documents
                                and checked against the pages by the student)
    eval/synthetic_review.yaml  drafts written by app.synth: only "approved" ones count

  What should be found is given by document and page (PDF) or section
  heading (DOCX), never by chunk: the same test set then works for every
  chunk size (256, 400 and 800 tokens).

How:
    uv run python -m app.testset check   # check the three files (pending drafts too); writes nothing
    uv run python -m app.testset build   # check, then write eval/testset.jsonl
  Needs Qdrant (the DOCX section headings are read from the index) and the
  PDFs in data/raw/ (their page counts).
"""
import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.langdetect import detect_language
from app.manifest import DocumentEntry, load_manifest
from app.retrieval import can_read, user_groups

SLUG = r"^[a-z0-9]+(-[a-z0-9]+)*$"
ALL_GROUPS = "all"  # user_group "all": every group, as the admin searches
SOURCES = (  # file in eval/, default origin in testset.jsonl (None: taken from each draft)
    ("candidates.yaml", "candidate"),
    ("handwritten.yaml", "handwritten"),
    ("synthetic_review.yaml", None),
)


class EvalQuestion(BaseModel):
    """One test question as written in the YAML files (same field names as eval/testset.jsonl)."""

    # extra="forbid": a misspelt field name is an error, not silently ignored.
    # str_strip_whitespace: YAML's folded text (">") ends with a newline.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=SLUG)
    question: str = Field(min_length=3)
    language: str = Field(pattern=r"^[a-z]{2}$")
    user_group: str  # the group it is asked as ("public": no department; "all": every group)
    answerable: bool = True
    unanswerable_reason: Literal["no-access", "not-in-corpus"] | None = None
    reference_answer: str | None = None
    relevant_pages: dict[str, list[int]] = {}  # PDF documents: doc_id -> pages, as the app cites them
    relevant_sections: dict[str, list[str]] = {}  # DOCX documents: doc_id -> section headings
    department: str | None = None  # taken from the documents when answerable
    quote: str | None = None  # the document's sentence(s) holding the answer: for checking, not in testset.jsonl
    note: str | None = None  # free text, not in testset.jsonl
    # Who wrote it, when it differs from the file's default ("assisted": drafted
    # with an AI assistant from the documents, then checked by the student).
    origin: Literal["candidate", "handwritten", "assisted"] | None = None


class DraftQuestion(EvalQuestion):
    """A question written by app.synth, waiting for the student's decision."""

    status: Literal["pending", "approved", "rejected"] = "pending"
    origin: Literal["synthetic", "constructed"] = "synthetic"


@dataclass
class Corpus:
    """What the checks need to know about the indexed documents."""

    documents: dict[str, DocumentEntry]  # indexed documents (in the manifest, not excluded)
    page_counts: dict[str, int]  # PDF documents only: doc_id -> number of pages
    sections: dict[str, set[str]]  # doc_id -> section headings of its chunks, normalized
    public_group: str

    @property
    def groups(self) -> set[str]:
        return {g for d in self.documents.values() for g in d.allowed_groups} | {self.public_group}

    @property
    def departments(self) -> set[str]:
        return {d.department for d in self.documents.values()}

    def asker_groups(self, user_group: str) -> list[str]:
        """The groups a question is asked with: its group + public; "all" = every group."""
        if user_group == ALL_GROUPS:
            return sorted(self.groups)
        return user_groups([user_group], self.public_group)


def normalize(text: str) -> str:
    """Compare headings without caring about case or spacing."""
    return " ".join(text.split()).casefold()


def load_corpus(s: Settings) -> Corpus:
    documents = {d.id: d for d in load_manifest(s.manifest_path).documents if not d.exclude}
    page_counts = {}
    for doc in documents.values():
        if doc.path.lower().endswith(".pdf"):
            with pymupdf.open(s.raw_dir / doc.path) as pdf:
                page_counts[doc.id] = pdf.page_count
    sections: dict[str, set[str]] = {doc_id: set() for doc_id in documents}
    qdrant = QdrantClient(url=s.qdrant_url, timeout=30)
    offset = None
    while True:  # read every chunk's doc_id and section, 256 at a time
        points, offset = qdrant.scroll(s.qdrant_collection, limit=256, offset=offset,
                                       with_payload=["doc_id", "section"], with_vectors=False)
        for point in points:
            sections.setdefault(point.payload["doc_id"], set()).add(normalize(point.payload["section"]))
        if offset is None:
            break
    return Corpus(documents, page_counts, sections, s.public_group)


def check(q: EvalQuestion, corpus: Corpus, s: Settings) -> tuple[list[str], list[str]]:
    """The problems of one question: (errors, warnings). Errors stop `build`."""
    errors, warnings = [], []
    if q.user_group != ALL_GROUPS and q.user_group not in corpus.groups:
        errors.append(f"unknown user_group {q.user_group!r} (one of: {', '.join(sorted(corpus.groups))}, all)")
    if q.language not in s.supported_languages:
        errors.append(f"language must be one of {s.supported_languages}")
    detected = detect_language(q.question)
    if detected not in (q.language, "unknown"):
        warnings.append(f"language is {q.language!r} but the question looks {detected!r}")
    if len(q.question) > s.question_max_chars:
        errors.append(f"question longer than {s.question_max_chars} characters")
    groups = corpus.asker_groups(q.user_group)

    if q.answerable:
        if q.unanswerable_reason:
            errors.append("an answerable question has no unanswerable_reason")
        if not (q.reference_answer or "").strip():
            errors.append("reference_answer is missing")
        if not q.relevant_pages and not q.relevant_sections:
            errors.append("give relevant_pages (PDF) or relevant_sections (DOCX)")
        for doc_id, pages in q.relevant_pages.items():
            doc = corpus.documents.get(doc_id)
            if doc is None:
                errors.append(f"unknown or excluded document {doc_id!r}")
                continue
            if doc_id not in corpus.page_counts:
                errors.append(f"{doc_id} is a DOCX (no pages): give relevant_sections")
                continue
            bad = [p for p in pages if not 1 <= p <= corpus.page_counts[doc_id]]
            if not pages or bad:
                errors.append(f"{doc_id} has pages 1-{corpus.page_counts[doc_id]}: invalid pages {bad or pages}")
            if not can_read(doc.allowed_groups, groups):
                errors.append(f"user_group {q.user_group} cannot read {doc_id} ({', '.join(doc.allowed_groups)})")
        for doc_id, headings in q.relevant_sections.items():
            doc = corpus.documents.get(doc_id)
            if doc is None:
                errors.append(f"unknown or excluded document {doc_id!r}")
                continue
            if doc_id in corpus.page_counts:
                errors.append(f"{doc_id} is a PDF: give relevant_pages")
                continue
            unknown = [h for h in headings if normalize(h) not in corpus.sections.get(doc_id, set())]
            if not headings or unknown:
                errors.append(f"{doc_id}: no such section heading {unknown or headings} (copy it from a citation)")
            if not can_read(doc.allowed_groups, groups):
                errors.append(f"user_group {q.user_group} cannot read {doc_id} ({', '.join(doc.allowed_groups)})")
        departments = {corpus.documents[d].department for d in relevant_doc_ids(q) if d in corpus.documents}
        if q.department and departments and q.department not in departments:
            errors.append(f"department {q.department!r} does not match the documents ({', '.join(departments)})")
    else:
        if q.unanswerable_reason is None:
            errors.append("unanswerable_reason is missing (no-access or not-in-corpus)")
        if q.relevant_pages or q.relevant_sections:
            errors.append("an unanswerable question has no relevant_pages or relevant_sections")
        if q.reference_answer:
            errors.append("an unanswerable question has no reference_answer (expected: \"I don't know\")")
        if q.department not in corpus.departments:
            errors.append(f"department is required: one of {', '.join(sorted(corpus.departments))}")
        elif q.unanswerable_reason == "no-access":
            readable = [d.id for d in corpus.documents.values()
                        if d.department == q.department and can_read(d.allowed_groups, groups)]
            if readable:
                errors.append(f"no-access, but user_group {q.user_group} can read {', '.join(readable)}")
    return errors, warnings


def relevant_doc_ids(q: EvalQuestion) -> list[str]:
    return list(dict.fromkeys([*q.relevant_pages, *q.relevant_sections]))


def record(q: EvalQuestion, corpus: Corpus, origin: str) -> dict:
    """The question as one line of eval/testset.jsonl."""
    doc_ids = relevant_doc_ids(q)
    return {
        "id": q.id, "question": q.question, "language": q.language, "reference_answer": q.reference_answer,
        "relevant_doc_ids": doc_ids,
        "relevant_pages": {d: sorted(set(pages)) for d, pages in q.relevant_pages.items()},
        "relevant_sections": q.relevant_sections,
        "department": q.department or corpus.documents[doc_ids[0]].department,
        "user_group": q.user_group, "answerable": q.answerable, "unanswerable_reason": q.unanswerable_reason,
        "origin": origin,
    }


def read_yaml_list(path: Path) -> list:
    """The entries of one source file ([] if the file is missing or holds only comments)."""
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"{path.name}: expected a list of questions (each starting with '- id:')")
    return data


def gather(s: Settings, corpus: Corpus, approved_only: bool) -> tuple[list[dict], list[str], list[str], Counter]:
    """Read and check the three source files: (records, errors, warnings, drafts per status)."""
    records, errors, warnings, drafts = [], [], [], Counter()
    seen_ids: dict[str, str] = {}
    seen_questions: dict[str, str] = {}
    for name, origin in SOURCES:
        for number, raw in enumerate(read_yaml_list(s.eval_dir / name), start=1):
            label = f"{name} #{number} ({raw.get('id', 'no id') if isinstance(raw, dict) else 'not a mapping'})"
            model = DraftQuestion if origin is None else EvalQuestion
            try:
                q = model.model_validate(raw)
            except ValidationError as exc:
                details = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'entry'}: {e['msg']}" for e in exc.errors())
                errors.append(f"{label}: {details}")
                continue
            if isinstance(q, DraftQuestion):
                drafts[q.status] += 1
                if q.status == "rejected" or (approved_only and q.status != "approved"):
                    continue
            problems, notes = check(q, corpus, s)
            errors += [f"{label}: {p}" for p in problems]
            warnings += [f"{label}: {n}" for n in notes]
            if q.id in seen_ids:
                errors.append(f"{label}: id already used in {seen_ids[q.id]}")
            seen_ids.setdefault(q.id, name)
            key = f"{normalize(q.question)} | {q.user_group}"  # the same question asked by two groups is fine
            if key in seen_questions:
                warnings.append(f"{label}: same question and user_group as {seen_questions[key]}")
            seen_questions.setdefault(key, f"{name} ({q.id})")
            if not problems:
                records.append(record(q, corpus, q.origin or origin))
    return records, errors, warnings, drafts


def summary(records: list[dict], corpus: Corpus) -> str:
    """Counts per department and language, the cross-lingual questions, the origins."""
    lines = ["department    language  answerable  unanswerable"]
    cells = Counter((r["department"], r["language"], r["answerable"]) for r in records)
    for department in sorted(corpus.departments):
        for language in sorted({r["language"] for r in records} or {"en"}):
            lines.append(f"{department:13} {language:9} {cells[department, language, True]:10}  "
                         f"{cells[department, language, False]:12}")
    cross = sum(1 for r in records if r["answerable"]
                and all(corpus.documents[d].language != r["language"] for d in r["relevant_doc_ids"]))
    reasons = Counter(r["unanswerable_reason"] for r in records if not r["answerable"])
    origins = Counter(r["origin"] for r in records)
    lines.append(f"total {len(records)}: answerable {sum(r['answerable'] for r in records)} "
                 f"(cross-lingual {cross}), unanswerable {sum(not r['answerable'] for r in records)} "
                 f"({', '.join(f'{k} {v}' for k, v in sorted(reasons.items()))})")
    lines.append("origin: " + ", ".join(f"{k} {v}" for k, v in sorted(origins.items())))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the test set source files and build eval/testset.jsonl.")
    parser.add_argument("command", choices=["check", "build"])
    args = parser.parse_args()
    s = get_settings()
    corpus = load_corpus(s)
    records, errors, warnings, drafts = gather(s, corpus, approved_only=args.command == "build")

    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"ERROR:   {error}")
    print(summary(records, corpus))
    if drafts:
        print("synthetic drafts: " + ", ".join(f"{k} {v}" for k, v in sorted(drafts.items())))
    if errors:
        print(f"\n{len(errors)} error(s): fix them in eval/ and run again.")
        return 1
    if args.command == "build":
        path = s.eval_dir / "testset.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        print(f"\nWrote {len(records)} questions to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
