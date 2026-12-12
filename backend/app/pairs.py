"""Phase 6, step 1: training pairs (question -> passage) for fine-tuning the dense part of bge-m3.

What: for each usable chunk of the TRAINING documents, the local LLM writes
one question per supported language (English and French) that the chunk
answers: one in the chunk's own language, one cross-lingual. Each (question,
passage) pair is one training example: the fine-tuned model must put the
question's vector close to its passage's vector (step 2, app.finetune).

Why these rules (Phase 6 plan, approved 2026-12-11):
  - Split by document: the documents of the setting finetune_test_docs are
    never used for training, so the Phase 5 questions on them measure the
    model on documents it never saw. A document and its translation are on
    the same side.
  - Overlap: a training chunk whose dense cosine to any test chunk is >=
    finetune_overlap_max is left out (the procurement regulations restate
    the anti-corruption guidelines; the ANSSI hygiene and ransomware guides
    share advice). The vectors already stored in Qdrant are used.
  - Test passages: a chunk that a Phase 5 test question lists (its page or
    DOCX section) is left out, so the questions on training documents can
    give a second, "seen documents" result.
  - Dev set: finetune_dev_share of the kept chunks (both their questions),
    used in step 2 to choose epochs and learning rate; the test documents
    are used once, at the end.
  - Not filtered by whether the base model already finds the passage (same
    choice as app.synth): that would remove the hard examples.
  A question is not used when it is empty, too short or too long, talks
  about "the passage" or "the text", names its source vaguely ("selon le
  document", "this regulation"), names the lender ("Prêteur", "Lender")
  when its passage names the Borrower ("Borrower", "Emprunteur"), is in the
  wrong language, or repeats an earlier question; the reason is kept in the
  file.
  Lender for Borrower (found in step 6.1, docs/finetune.md): qwen3 wrote
  "le Prêteur" (the lender, the opposite role) for the Borrower in 68
  French questions and "the Lender" for "l'Emprunteur" once. In these
  regulations the lender is the Bank; the Borrower runs the procurement.
  --fix-borrower repaired those 69 questions once in pairs.jsonl (le
  Prêteur -> l'Emprunteur, original text kept in the line); since then the
  check above keeps such questions out of a new generation. It is strict:
  a right question about lenders on a passage that also names the Borrower
  is lost too (none in our pairs).
  Consistency filter (--filter, asked by the student after reading the
  sample): the base reranker scores every pair; the pairs under the score
  of the lowest pairs_rerank_drop_share of the TRAINING pairs are not used
  (train and dev alike). One threshold per kind, same language and
  cross-lingual, because the reranker scores right cross-lingual pairs
  much lower (Phase 2: 0.019 for a right French/English pair): a single
  threshold would drop almost only cross-lingual pairs.

How:
    uv run python -m app.pairs                   # eval/finetune/pairs.jsonl + pairs_summary.md
    uv run python -m app.pairs --limit 10        # trial on 10 chunks: pairs_trial.* (gitignored)
    uv run python -m app.pairs --resume          # go on after a stop: keeps the chunks already done
    uv run python -m app.pairs --resume --stop-after 9   # stop cleanly after 9 minutes
    uv run python -m app.pairs --filter          # then: vague-source check + reranker filter (~1 min, GPU)
    uv run python -m app.pairs --fix-borrower    # repair "Prêteur" written for the Borrower (then --filter)
  Needs Qdrant (the app's collection) and Ollama (--filter: the reranker). One line per chunk: its
  passage exactly as the embedder reads it (with the "Title > Section"
  header when the index has one), its split (train or dev) and its
  questions with their check result. The summary ends with a random sample
  of pairs for the student to read.
"""
import argparse
import json
import random
import re
import sys
import time
from datetime import date

import torch
from qdrant_client import QdrantClient

from app.chunking import with_header
from app.config import Settings, get_settings
from app.db import get_engine
from app.evaluate import index_settings, load_testset, read_rows
from app.generation import LANGUAGE_NAMES
from app.langdetect import detect_language
from app.manifest import load_manifest
from app.metrics import is_relevant
from app.rerank import Reranker
from app.synth import ask_json, one_line, usable
from app.vectorstore import DENSE, all_chunks

PAIRS_PROMPT = """You write questions to train a search engine that finds passages of internal documents for employees.

You get one passage of a document. Write {count} questions that an employee could really ask, in their own words, and that this passage answers: {fields}.
- If the passage holds several facts, ask about different ones; otherwise the questions may ask about the same fact.
- Each question asks about one precise fact: a rule, a deadline, an amount, who does what, what is required or forbidden.
- Each question must make sense alone: name its subject. Never mention "the passage", "the text", "the document" or "according to".
- Do not copy a sentence of the passage."""

MENTIONS = ("passage", "this text", "the text", "ce texte", "le texte")  # a question that talks about its source
VAGUE_SOURCE = re.compile(  # "selon le document", "this regulation": which document? (51 of the first 1,033 pairs)
    r"\baccording to (the|this) (document|guide|guideline|regulation|text)"
    r"|\bselon (le|la|ce|les) (document|guide|ligne directrice|texte|règlement)\b"
    r"|\b(this|ce) (guide|document|regulation|règlement)", re.IGNORECASE)
# The lender named where the passage names the Borrower: qwen3 translates Borrower as "Prêteur" (lender).
LENDER = re.compile(r"\b(prêteurs?|preteurs?|lenders?)\b", re.IGNORECASE)
BORROWER = re.compile(r"\b(borrowers?|emprunteurs?)\b", re.IGNORECASE)
# --fix-borrower: an article before "Prêteur" becomes its elided form before "Emprunteur" (a vowel)
LENDER_FR = re.compile(r"\b(?:(le|du|au|de|ce)\s+)?(prêteur|preteur)(s?)\b", re.IGNORECASE)
ELIDED = {"le": "l{a}", "du": "de l{a}", "au": "à l{a}", "de": "d{a}", "ce": "cet "}  # {a}: the apostrophe
VAGUE, LOW_SCORE, WRONG_ROLE = "names its source vaguely", "low rerank score", "lender for the Borrower"
RECHECKED = (VAGUE, WRONG_ROLE, LOW_SCORE)  # statuses that --filter computes again
MIN_QUESTION_CHARS, MAX_QUESTION_CHARS = 15, 300
LEFT_OUT = {  # reason a training chunk gives no pairs -> how the summary names it
    "overlap": "close to a test chunk (dense cosine >= finetune_overlap_max)",
    "test passage": "listed by a Phase 5 test question",
    "unusable": "too short, or mostly not words (tables of contents)",
}


def prompt_and_schema(languages: list[str]) -> tuple[str, dict]:
    """The instructions and the JSON shape of the reply: one field "question_<language>" per language."""
    fields = [f"question_{lang}" for lang in languages]
    prompt = PAIRS_PROMPT.format(count=len(languages), fields=", ".join(
        f'"{field}" in {LANGUAGE_NAMES[lang]}' for field, lang in zip(fields, languages)))
    schema = {"type": "object", "required": fields, "properties": {field: {"type": "string"} for field in fields}}
    return prompt, schema


def closest_test_chunk(train: list, test: list) -> dict[str, tuple[float, str]]:
    """For each training chunk id: its highest dense cosine to a test chunk, and that test chunk's id.
    Qdrant stores the vectors normalised (cosine distance), so a dot product is the cosine."""
    if not test:
        raise SystemExit("no chunk of finetune_test_docs in the collection: index them first")
    scores = torch.tensor([c.vector[DENSE] for c in train]) @ torch.tensor([c.vector[DENSE] for c in test]).T
    best, where = scores.max(dim=1)
    return {c.payload["chunk_id"]: (best[i].item(), test[where[i]].payload["chunk_id"]) for i, c in enumerate(train)}


def select_chunks(chunks: list, test_docs: set[str], questions: list[dict], s: Settings) -> tuple[list, dict]:
    """The training chunks that give pairs, and the others with their reason (LEFT_OUT) and a detail."""
    test = [c for c in chunks if c.payload["doc_id"] in test_docs]
    train = [c for c in chunks if c.payload["doc_id"] not in test_docs]
    closest = closest_test_chunk(train, test)
    labelled = [q for q in questions if q["relevant_pages"] or q["relevant_sections"]]
    kept, left_out = [], {reason: [] for reason in LEFT_OUT}
    for chunk in train:
        p = chunk.payload
        score, test_id = closest[p["chunk_id"]]
        listed = [q["id"] for q in labelled if is_relevant(p, q["relevant_pages"], q["relevant_sections"])]
        if score >= s.finetune_overlap_max:
            left_out["overlap"].append((p["chunk_id"], f"{score:.3f} to {test_id}"))
        elif listed:
            left_out["test passage"].append((p["chunk_id"], ", ".join(listed)))
        elif not usable(p, s.pairs_min_chunk_chars):
            left_out["unusable"].append((p["chunk_id"], f"{len(p['text'])} characters"))
        else:
            kept.append(chunk)
    return kept, left_out


def dev_chunk_ids(kept: list, share: float, seed: int) -> set[str]:
    """The chunks kept apart for the dev set: a fixed random share (same seed = same chunks)."""
    ids = sorted(c.payload["chunk_id"] for c in kept)
    random.Random(seed).shuffle(ids)
    return set(ids[:round(share * len(ids))])


def check_question(text: str, language: str, languages: list[str], passage: str = "") -> str:
    """'ok', or why the question is not used for training. `passage`: as the embedder reads it, header
    included (one chunk's text says "Bor rower", split by the PDF; its header names the Borrowers)."""
    if not text:
        return "empty"
    if len(text) < MIN_QUESTION_CHARS:
        return "too short"
    if len(text) > MAX_QUESTION_CHARS:
        return "too long"
    if any(word in text.lower() for word in MENTIONS):
        return "mentions its source"
    if VAGUE_SOURCE.search(text):
        return VAGUE
    if LENDER.search(text) and BORROWER.search(passage):
        return WRONG_ROLE
    detected = detect_language(text)  # "unknown" (a tie) is accepted: short questions often tie
    if detected in languages and detected != language:
        return "wrong language"
    return "ok"


def borrower_for_lender(question: str) -> str:
    """The question with the Borrower in place of the lender. French: le Prêteur -> l'Emprunteur, du ->
    de l', au -> à l', de -> d', ce -> cet, Prêteurs -> Emprunteurs (les, des, aux stay); the question's
    own apostrophe (' or ’) is used. English: Lender -> Borrower."""
    apostrophe = "’" if "’" in question else "'"

    def french(match: re.Match) -> str:
        article, word, plural = match.groups()
        noun = ("E" if word[0].isupper() else "e") + "mprunteur" + plural
        if not article:
            return noun
        elided = ELIDED[article.lower()].format(a=apostrophe)
        return (elided[0].upper() + elided[1:] if article[0].isupper() else elided) + noun

    question = LENDER_FR.sub(french, question)
    return re.sub(r"\b([Ll])ender(s?)\b", lambda m: ("B" if m[1] == "L" else "b") + "orrower" + m[2], question)


def fix_borrower(rows: list[dict]) -> list[tuple[dict, str]]:
    """--fix-borrower, in place: every question that names the lender while its passage names the Borrower
    is rewritten with borrower_for_lender(); its text before the repair is kept as "original". Returns the
    (question, text before) pairs repaired. Running it again repairs nothing."""
    repaired = []
    for row in rows:
        for q in row["questions"]:
            if LENDER.search(q["question"]) and BORROWER.search(row["passage"]):
                repaired.append((q, q["question"]))
                q.setdefault("original", q["question"])
                q["question"] = borrower_for_lender(q["question"])
    return repaired


def chunk_row(payload: dict, split: str, reply: dict | None, header: bool, languages: list[str],
              seen: set[str]) -> dict:
    """One line of pairs.jsonl: the passage as the embedder reads it, and the chunk's checked questions.
    `seen` holds the questions already accepted (lower case), to drop repeats; it is updated."""
    language = payload["language"] if payload["language"] in languages else payload["doc_language"]
    passage = with_header(payload["title"], payload["section"], payload["text"]) if header else payload["text"]
    questions = []
    for lang in languages:
        text = one_line((reply or {}).get(f"question_{lang}", ""))
        status = check_question(text, lang, languages, passage) if reply else "no reply"
        if status == "ok" and text.lower() in seen:
            status = "repeat"
        if status == "ok":
            seen.add(text.lower())
        questions.append({"language": lang, "cross_lingual": lang != language, "question": text, "status": status})
    return {"chunk_id": payload["chunk_id"], "doc_id": payload["doc_id"], "split": split, "language": language,
            "page_start": payload["page_start"], "page_end": payload["page_end"], "section": payload["section"],
            "passage": passage,
            "text_start": len(passage) - len(payload["text"]),  # where the chunk's text starts, after the header
            "questions": questions}


def ok_pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """Every usable (chunk row, question) pair."""
    return [(r, q) for r in rows for q in r["questions"] if q["status"] == "ok"]


def generated_pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """The pairs that passed the checks at generation time, before --filter (the review sample is drawn
    from these, so it stays the sample the student read)."""
    return [(r, q) for r in rows for q in r["questions"] if q["status"] in ("ok", *RECHECKED)]


def lowest_share_threshold(scores: list[float], share: float) -> float:
    """The score under which the lowest `share` of the scores lie (0.1 of 464 scores: the 46 lowest)."""
    ordered = sorted(scores)
    return ordered[int(share * len(ordered))]


def filter_pairs(rows: list[dict], score, share: float, languages: list[str]) -> dict[bool, float]:
    """The two cleanups, in place. `score(question, passage)` is the base reranker's score. Returns the
    threshold per kind (key: cross_lingual). Running it again gives the same result."""
    for row in rows:
        for q in row["questions"]:
            if q["status"] in RECHECKED:  # a previous --filter
                q["status"] = "ok"
            if q["status"] == "ok":  # now with VAGUE_SOURCE and LENDER
                q["status"] = check_question(q["question"], q["language"], languages, row["passage"])
    pairs = ok_pairs(rows)
    for row, q in pairs:
        q["rerank"] = round(score(q["question"], row["passage"]), 4)
    thresholds = {}
    for cross in (False, True):
        train = [q["rerank"] for row, q in pairs if row["split"] == "train" and q["cross_lingual"] == cross]
        thresholds[cross] = lowest_share_threshold(train, share)
    for row, q in pairs:
        if q["rerank"] < thresholds[q["cross_lingual"]]:
            q["status"] = LOW_SCORE
    return thresholds


def excerpt(row: dict, limit: int = 170) -> str:
    """The start of the chunk's text (after the header), on one line."""
    text = one_line(row["passage"][row["text_start"]:])
    return text if len(text) <= limit else text[: limit - 3] + "..."


def place(row: dict) -> str:
    if row["page_start"] is None:
        return f"section {row['section']!r}"
    return f"p. {row['page_start']}" if row["page_start"] == row["page_end"] else \
        f"pp. {row['page_start']}-{row['page_end']}"


def filter_section(rows: list[dict], thresholds: dict[bool, float], share: float) -> list[str]:
    """The summary's account of --filter: how many pairs each cleanup removed, and the removed pairs."""
    kinds = {False: "same language", True: "cross-lingual"}
    questions = [q for r in rows for q in r["questions"]]
    lines = ["## Filters (after the review of the sample)", "",
             f"0. Lender written for the Borrower (\"le Prêteur\" for \"the Borrower\"): "
             f"{sum('original' in q for q in questions)} questions repaired by --fix-borrower (le Prêteur -> "
             f"l'Emprunteur; the text before is kept as \"original\" in pairs.jsonl); "
             f"{sum(q['status'] == WRONG_ROLE for q in questions)} still naming the lender, not used.",
             f"1. Names its source vaguely: {sum(q['status'] == VAGUE for q in questions)} questions not used.",
             f"2. Base reranker ({'header + ' if rows and rows[0]['text_start'] else ''}passage): per kind, the "
             f"threshold is the score of the lowest {share:.0%} of the training pairs; the pairs of both splits "
             "under it are not used.", "",
             "| kind | threshold | train pairs scored | not used (train) | dev pairs scored | not used (dev) | "
             "median score (train) |", "|---|---|---|---|---|---|---|"]
    scored = [(r, q) for r in rows for q in r["questions"] if "rerank" in q]
    for cross, threshold in thresholds.items():
        cells = []
        for split in ("train", "dev"):
            chosen = [q for r, q in scored if r["split"] == split and q["cross_lingual"] == cross]
            cells += [str(len(chosen)), str(sum(q["status"] == LOW_SCORE for q in chosen))]
        train = sorted(q["rerank"] for r, q in scored if r["split"] == "train" and q["cross_lingual"] == cross)
        median = f"{train[len(train) // 2]:.3f}" if train else "-"
        lines.append(f"| {kinds[cross]} | {threshold:.4f} | " + " | ".join(cells) + f" | {median} |")
    dropped = sorted(((q["rerank"], r, q) for r, q in scored if q["status"] == LOW_SCORE), key=lambda x: x[0])
    lines += ["", "Pairs not used for their reranker score (lowest first):", ""]
    lines += [f"- {value:.4f} ({q['language']}{', cross-lingual' if q['cross_lingual'] else ''}, {r['split']}) "
              f"{r['chunk_id']}: {q['question']}" for value, r, q in dropped]
    return lines + [""]


def pairs_summary(rows: list[dict], planned: int, chunks: list, left_out: dict, s: Settings, time_note: str,
                  trial: bool, thresholds: dict[bool, float] | None = None) -> str:
    """The Markdown summary: the split, the chunks left out, the questions, and the review sample."""
    count = {}
    for c in chunks:
        count[c.payload["doc_id"]] = count.get(c.payload["doc_id"], 0) + 1
    lines = [
        "# Training pairs (Phase 6, step 1)" + (" (trial)" if trial else ""), "",
        f"Generated by `uv run python -m app.pairs` on {date.today().isoformat()} with {s.llm_model} "
        f"(temperature {s.llm_temperature}), from the collection `{s.qdrant_collection}`: {len(rows)} of "
        f"{planned} chunks done" + (" (stopped: run again with --resume)" if len(rows) < planned else "") + ".", "",
        "## Split by document", "",
        "| side | document | chunks |", "|---|---|---|",
    ]
    test_docs = set(s.finetune_test_docs)
    for side, keep in (("train", lambda d: d not in test_docs), ("test", lambda d: d in test_docs)):
        lines += [f"| {side} | {doc} | {n} |" for doc, n in sorted(count.items()) if keep(doc)]

    n_train = sum(n for doc, n in count.items() if doc not in test_docs)
    lines += ["", "## Training chunks left out", "", "| reason | chunks |", "|---|---|"]
    lines += [f"| {LEFT_OUT[reason]} | {len(items)} |" for reason, items in left_out.items()]
    kept = n_train - sum(len(items) for items in left_out.values())
    lines += [f"| **kept** (dev: {round(s.finetune_dev_share * kept)}) | **{kept}** of {n_train} |", ""]
    for reason in ("overlap", "test passage"):
        lines += [f"{LEFT_OUT[reason].capitalize()}:", ""]
        lines += [f"- {chunk_id}: {detail}" for chunk_id, detail in left_out[reason]] or ["- none"]
        lines.append("")

    questions = [q for r in rows for q in r["questions"]]
    pairs = ok_pairs(rows)
    lines += ["## Questions", "",
              "| split | chunks | pairs | same language | cross-lingual |", "|---|---|---|---|---|"]
    for split in ("train", "dev"):
        chosen = [(r, q) for r, q in pairs if r["split"] == split]
        lines.append(f"| {split} | {sum(r['split'] == split for r in rows)} | {len(chosen)} | "
                     f"{sum(not q['cross_lingual'] for _, q in chosen)} | {sum(q['cross_lingual'] for _, q in chosen)} |")
    reasons = {}
    for q in questions:
        if q["status"] != "ok":
            reasons[q["status"]] = reasons.get(q["status"], 0) + 1
    lines += ["", f"Questions not used: {sum(reasons.values())} of {len(questions)}"
              + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) + ")" if reasons else "") + ".", "",
              "| document | pairs |", "|---|---|"]
    per_doc = {}
    for r, _ in pairs:
        per_doc[r["doc_id"]] = per_doc.get(r["doc_id"], 0) + 1
    lines += [f"| {doc} | {n} |" for doc, n in sorted(per_doc.items())]
    lines += ["", time_note, ""]
    if thresholds:
        lines += filter_section(rows, thresholds, s.pairs_rerank_drop_share)

    generated = generated_pairs(rows)
    sample = random.Random(s.finetune_seed).sample(generated, min(s.pairs_review_sample, len(generated)))
    lines += [f"## Review sample ({len(sample)} pairs drawn at random, seed {s.finetune_seed})", "",
              "Each line: the question (its language; cross-lingual when it differs from the passage's), then "
              "the chunk, its place and the start of its text. Full passages: pairs.jsonl. Drawn before the "
              "filters, so it stays the sample that was read; after --filter each line ends with its fate.", ""]
    for number, (r, q) in enumerate(sample, start=1):
        kind = f"{q['language']}, cross-lingual" if q["cross_lingual"] else q["language"]
        fate = "" if "rerank" not in q and q["status"] == "ok" else \
            f" (rerank {q['rerank']:.4f})" if q["status"] == "ok" else \
            f" **(not used: {q['status']}" + (f", {q['rerank']:.4f}" if "rerank" in q else "") + ")**"
        lines.append(f"{number}. ({kind}) {q['question']}{fate}  \n   {r['chunk_id']} ({r['language']}, "
                     f"{place(r)}): {excerpt(r)}")
    return "\n".join(lines) + "\n"


def split_chunks(s: Settings) -> tuple[list, list, dict, set[str], bool]:
    """Every indexed chunk, the training chunks kept, the others with their reason, the dev chunk ids,
    and whether the index embeds the "Title > Section" header."""
    documents = {d.id for d in load_manifest(s.manifest_path).documents if not d.exclude}
    unknown = set(s.finetune_test_docs) - documents
    if unknown:
        raise SystemExit(f"finetune_test_docs: not indexable documents of the manifest: {', '.join(sorted(unknown))}")
    header = index_settings(get_engine(s.db_path), s.qdrant_collection, s.embed_model)["header"]
    qdrant = QdrantClient(url=s.qdrant_url, timeout=30)
    chunks = sorted((c for c in all_chunks(qdrant, s.qdrant_collection, dense=True) if c.payload["doc_id"] in documents),
                    key=lambda c: (c.payload["doc_id"], c.payload["chunk_index"]))
    kept, left_out = select_chunks(chunks, set(s.finetune_test_docs), load_testset(s), s)
    return chunks, kept, left_out, dev_chunk_ids(kept, s.finetune_dev_share, s.finetune_seed), header


def write_rows(path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def run(s: Settings, limit: int | None, resume: bool, stop_after: float | None) -> int:
    chunks, kept, left_out, dev, header = split_chunks(s)
    todo = kept[:limit] if limit else kept

    s.finetune_dir.mkdir(parents=True, exist_ok=True)
    stem = "pairs_trial" if limit else "pairs"
    path = s.finetune_dir / f"{stem}.jsonl"
    planned = {c.payload["chunk_id"] for c in todo}
    rows = [r for r in read_rows(path) if r["chunk_id"] in planned] if resume else []
    done = {r["chunk_id"] for r in rows}
    seen = {q["question"].lower() for _, q in ok_pairs(rows)}
    if resume:
        print(f"--resume: {len(rows)} chunks kept, {len(planned) - len(rows)} to go")
    prompt, schema = prompt_and_schema(s.supported_languages)

    start = time.perf_counter()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)  # the kept rows (drops a broken line)
        f.flush()
        for chunk in todo:
            p = chunk.payload
            if p["chunk_id"] in done:
                continue
            if stop_after and time.perf_counter() - start > stop_after * 60:
                print(f"stopped after {stop_after} min: run again with --resume")
                break
            asked = time.perf_counter()
            reply = ask_json(s, prompt, f"Document: {p['title']}\nSection: {p['section']}\n\nPassage:\n{p['text']}",
                             schema, s.pairs_num_predict)
            row = chunk_row(p, "dev" if p["chunk_id"] in dev else "train", reply, header, s.supported_languages, seen)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            statuses = ", ".join(q["status"] for q in row["questions"])
            print(f"[{len(rows)}/{len(planned)}] {p['chunk_id']}: {statuses} ({time.perf_counter() - asked:.1f} s)",
                  flush=True)

    minutes = (time.perf_counter() - start) / 60
    summary = pairs_summary(rows, len(planned), chunks, left_out, s, f"Time: {minutes:.1f} min of LLM calls in this run.",
                            bool(limit))
    (s.finetune_dir / f"{stem}_summary.md").write_text(summary, encoding="utf-8", newline="\n")
    print(f"\n{len(ok_pairs(rows))} pairs from {len(rows)} chunks. Written: {path}, "
          f"{s.finetune_dir / f'{stem}_summary.md'}\nNext: uv run python -m app.pairs --filter")
    return 0


def run_filter(s: Settings, trial: bool) -> int:
    """--filter: the two cleanups on the generated pairs (no LLM call), then pairs.jsonl and the summary again."""
    chunks, kept, left_out, _, _ = split_chunks(s)
    stem = "pairs_trial" if trial else "pairs"
    path = s.finetune_dir / f"{stem}.jsonl"
    rows = read_rows(path)
    if not rows:
        raise SystemExit(f"{path}: no pairs yet, run `uv run python -m app.pairs` first")
    reranker = Reranker(s.rerank_model, s.rerank_device, s.rerank_fp16, s.rerank_batch_size, s.rerank_max_length)
    start = time.perf_counter()
    thresholds = filter_pairs(rows, lambda question, passage: reranker.score(question, [passage])[0],
                              s.pairs_rerank_drop_share, s.supported_languages)
    seconds = time.perf_counter() - start
    write_rows(path, rows)
    summary = pairs_summary(rows, len(rows) if trial else len(kept), chunks, left_out, s,
                            f"Filters: {seconds:.0f} s of reranker scoring on {s.rerank_device}.", trial, thresholds)
    (s.finetune_dir / f"{stem}_summary.md").write_text(summary, encoding="utf-8", newline="\n")
    statuses = [q["status"] for r in rows for q in r["questions"]]
    print(f"thresholds: same language {thresholds[False]:.4f}, cross-lingual {thresholds[True]:.4f}; "
          f"{statuses.count(VAGUE)} vague, {statuses.count(LOW_SCORE)} low score; {statuses.count('ok')} pairs left. "
          f"Written: {path}, {s.finetune_dir / f'{stem}_summary.md'}")
    return 0


def run_fix_borrower(s: Settings, trial: bool) -> int:
    """--fix-borrower: repair the questions that name the lender for the Borrower (no model runs)."""
    path = s.finetune_dir / f"{'pairs_trial' if trial else 'pairs'}.jsonl"
    rows = read_rows(path)
    repaired = fix_borrower(rows)
    write_rows(path, rows)
    for q, before in repaired:
        print(f"{before}\n  -> {q['question']}")
    print(f"\n{len(repaired)} questions repaired. Written: {path}\nNext: uv run python -m app.pairs --filter")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # questions contain accents; Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Training pairs for fine-tuning the dense embedder (Phase 6).")
    parser.add_argument("--limit", type=int, help="only the first N chunks (a trial): writes pairs_trial.*")
    parser.add_argument("--resume", action="store_true", help="keep the chunks already done, do the rest")
    parser.add_argument("--stop-after", type=float, metavar="MINUTES",
                        help="stop cleanly after this many minutes (then --resume)")
    parser.add_argument("--filter", action="store_true",
                        help="after the generation: drop vague questions and the lowest reranker scores")
    parser.add_argument("--fix-borrower", action="store_true",
                        help="repair the questions that say lender (Prêteur) for the Borrower; then --filter")
    args = parser.parse_args()
    if args.fix_borrower:
        return run_fix_borrower(get_settings(), trial=bool(args.limit))
    if args.filter:
        return run_filter(get_settings(), trial=bool(args.limit))
    return run(get_settings(), args.limit, args.resume, args.stop_after)


if __name__ == "__main__":
    sys.exit(main())
