"""Tests of app.pairs (Phase 6, step 1) that need no LLM and no Qdrant: which training chunks are
kept, the dev split, the checks of a generated question, and one line of pairs.jsonl."""
import json
from types import SimpleNamespace

from app.config import Settings
from app.pairs import (LOW_SCORE, VAGUE, WRONG_ROLE, borrower_for_lender, check_question, chunk_row, dev_chunk_ids,
                       excerpt, filter_pairs, fix_borrower, prompt_and_schema, select_chunks)

LANGUAGES = ["en", "fr"]
LONG_TEXT = "The supplier shall deliver the goods within thirty days of the signature of the contract. " * 5


def chunk(chunk_id: str, doc_id: str, vector: list[float], page: int = 1, text: str = LONG_TEXT):
    """A chunk as Qdrant returns it: a payload and its (normalised) dense vector."""
    return SimpleNamespace(vector={"dense": vector}, payload={
        "chunk_id": chunk_id, "doc_id": doc_id, "page_start": page, "page_end": page, "text": text})


def test_training_chunks_close_to_a_test_chunk_listed_by_a_test_question_or_too_short_are_left_out():
    chunks = [
        chunk("test:0", "test-doc", [1.0, 0.0]),
        chunk("train:0", "train-doc", [0.8, 0.6]),  # cosine 0.8 to test:0 -> overlap
        chunk("train:1", "train-doc", [0.0, 1.0], page=3),  # its page is listed by a test question
        chunk("train:2", "train-doc", [0.0, 1.0], text="Too short."),
        chunk("train:3", "train-doc", [0.0, 1.0], page=4),
    ]
    question = {"id": "hw-99", "relevant_pages": {"train-doc": [3]}, "relevant_sections": {}}
    unanswerable = {"id": "hw-98", "relevant_pages": {}, "relevant_sections": {}}  # lists nothing: ignored
    kept, left_out = select_chunks(chunks, {"test-doc"}, [question, unanswerable],
                                   Settings(finetune_overlap_max=0.75, pairs_min_chunk_chars=300))
    assert [c.payload["chunk_id"] for c in kept] == ["train:3"]  # test chunks are never training chunks
    assert left_out["overlap"] == [("train:0", "0.800 to test:0")]
    assert left_out["test passage"] == [("train:1", "hw-99")]
    assert left_out["unusable"] == [("train:2", "10 characters")]


def test_the_dev_chunks_are_a_fixed_share_chosen_by_the_seed():
    kept = [chunk(f"doc:{i}", "doc", [1.0, 0.0]) for i in range(40)]
    dev = dev_chunk_ids(kept, 0.1, seed=2026)
    assert len(dev) == 4 and dev <= {c.payload["chunk_id"] for c in kept}
    assert dev == dev_chunk_ids(list(reversed(kept)), 0.1, seed=2026)  # same seed, same chunks, any order
    assert dev != dev_chunk_ids(kept, 0.1, seed=1)


def test_a_question_is_used_only_if_it_is_long_enough_in_its_language_and_does_not_talk_about_its_source():
    assert check_question("How long is the standstill period?", "en", LANGUAGES) == "ok"
    assert check_question("", "en", LANGUAGES) == "empty"
    assert check_question("Why?", "en", LANGUAGES) == "too short"
    assert check_question("What does the passage say about bids?", "en", LANGUAGES) == "mentions its source"
    # a French question written where the English one was asked for
    assert check_question("Quelle est la durée de la période d'attente ?", "en", LANGUAGES) == "wrong language"
    assert check_question("Incoterms 2020?", "en", LANGUAGES) == "ok"  # no stop word: "unknown", accepted


def test_one_line_holds_the_passage_as_embedded_and_the_checked_questions():
    payload = {"chunk_id": "regs-fr:7", "doc_id": "regs-fr", "language": "fr", "doc_language": "fr",
               "title": "Règlement", "section": "Plaintes", "text": "Une plainte est déposée par écrit.",
               "page_start": None, "page_end": None}
    seen = {"how is a complaint filed?"}  # already accepted for an earlier chunk
    reply = {"question_en": "How is a complaint filed?", "question_fr": "Comment déposer une plainte ?"}
    row = chunk_row(payload, "train", reply, header=True, languages=LANGUAGES, seen=seen)
    assert row["passage"] == "Règlement > Plaintes\n\nUne plainte est déposée par écrit."  # what the embedder reads
    assert excerpt(row) == "Une plainte est déposée par écrit."  # the text without its header
    assert [(q["language"], q["cross_lingual"], q["status"]) for q in row["questions"]] == [
        ("en", True, "repeat"), ("fr", False, "ok")]
    assert "comment déposer une plainte ?" in seen
    no_reply = chunk_row(payload, "dev", None, header=False, languages=LANGUAGES, seen=set())
    assert no_reply["passage"] == payload["text"] and {q["status"] for q in no_reply["questions"]} == {"no reply"}


def test_the_reply_has_one_question_field_per_language():
    prompt, schema = prompt_and_schema(LANGUAGES)
    assert schema["required"] == ["question_en", "question_fr"]
    assert '"question_en" in English, "question_fr" in French' in prompt


def test_a_question_that_names_its_source_vaguely_is_not_used():
    assert check_question("What is a Working Day according to the document?", "en", LANGUAGES) == VAGUE
    assert check_question("Quels types de projets ce règlement couvre-t-il ?", "fr", LANGUAGES) == VAGUE
    assert check_question("What do the Procurement Regulations say about joint ventures?", "en", LANGUAGES) == "ok"


def test_a_question_that_names_the_lender_when_its_passage_names_the_borrower_is_not_used():
    borrower = "The Borrower shall respond to a complaint within 15 Business Days."
    question = "Combien de jours le Prêteur a-t-il pour répondre à une plainte ?"
    assert check_question(question, "fr", LANGUAGES, borrower) == WRONG_ROLE
    assert check_question("How many days does the Lender have to respond?", "en", LANGUAGES,
                          "L'Emprunteur répond à la plainte dans un délai de 15 jours ouvrables.") == WRONG_ROLE
    assert check_question(question.replace("le Prêteur", "l'Emprunteur"), "fr", LANGUAGES, borrower) == "ok"
    assert check_question(question, "fr", LANGUAGES, "The Bank lends to the project.") == "ok"  # no Borrower


def test_the_borrower_replaces_the_lender_with_french_elision():
    assert borrower_for_lender("Que doit faire le Prêteur ?") == "Que doit faire l'Emprunteur ?"
    assert borrower_for_lender("Le Prêteur peut-il refuser ?") == "L'Emprunteur peut-il refuser ?"
    assert borrower_for_lender("Dans le pays du Prêteur ?") == "Dans le pays de l'Emprunteur ?"
    assert borrower_for_lender("Permettre au Prêteur de comparer") == "Permettre à l'Emprunteur de comparer"
    assert borrower_for_lender("Les Prêteurs et des prêteurs") == "Les Emprunteurs et des emprunteurs"
    assert borrower_for_lender("Avec qui le prêteur négocie-t-il ?") == "Avec qui l'emprunteur négocie-t-il ?"
    assert borrower_for_lender("ce Prêteur, une liste de prêteurs") == "cet Emprunteur, une liste d'emprunteurs"
    assert borrower_for_lender("Les documents que le Prêteur conserve pour l’examen") == \
        "Les documents que l’Emprunteur conserve pour l’examen"  # the question's own apostrophe
    assert borrower_for_lender("How many days does the Lender have?") == "How many days does the Borrower have?"


def test_fix_borrower_repairs_only_questions_on_a_borrower_passage_and_keeps_the_original():
    def row(passage: str, question: str, title: str = "Regulations") -> dict:
        return {"passage": f"{title} > Complaints\n\n{passage}", "text_start": len(title) + 15,
                "questions": [{"question": question, "status": "ok"}]}
    rows = [row("The Borrower shall respond.", "Que doit faire le Prêteur ?"),
            row("The Bank lends to the project.", "Qui est le prêteur du projet ?"),  # no Borrower: kept as is
            # the PDF split the word in the text; the header (what the embedder reads too) names the Borrowers
            row("The Bor rower shall report.", "Quand le Prêteur fait-il rapport ?", "Regulations for Borrowers")]
    repaired = fix_borrower(rows)
    assert [(before, q["question"]) for q, before in repaired] == [
        ("Que doit faire le Prêteur ?", "Que doit faire l'Emprunteur ?"),
        ("Quand le Prêteur fait-il rapport ?", "Quand l'Emprunteur fait-il rapport ?")]
    assert rows[0]["questions"][0]["original"] == "Que doit faire le Prêteur ?"
    assert "original" not in rows[1]["questions"][0]
    assert fix_borrower(rows) == []  # a second run repairs nothing


def pair_row(chunk_id: str, split: str, questions: list[tuple[str, bool]]) -> dict:
    return {"chunk_id": chunk_id, "split": split, "passage": "P", "text_start": 0, "questions": [
        {"language": "fr" if cross else "en", "cross_lingual": cross, "question": text, "status": "ok"}
        for text, cross in questions]}


def test_the_filter_drops_the_lowest_training_scores_per_kind_and_applies_the_thresholds_to_dev():
    same = [f"How long does step {n} of the procedure take?" for n in range(10)]
    cross = [f"Quel est le délai de l'étape {n} de la procédure ?" for n in range(10)]
    rows = [pair_row(f"train:{n}", "train", [(same[n], False), (cross[n], True)]) for n in range(10)]
    rows.append(pair_row("dev:0", "dev", [("What is a Working Day according to the document?", False),
                                          ("Quel est le délai de recours de la procédure ?", True)]))
    # same language scores 0.90..0.99, cross-lingual 0.01..0.10: one threshold would drop only cross-lingual
    scores = {q: 0.90 + n / 100 for n, q in enumerate(same)} | {q: 0.01 + n / 100 for n, q in enumerate(cross)}
    scores["Quel est le délai de recours de la procédure ?"] = 0.015  # dev pair under the cross-lingual threshold
    thresholds = filter_pairs(rows, lambda question, passage: scores[question], 0.1, LANGUAGES)
    assert thresholds == {False: 0.91, True: 0.02}  # the score of the 2nd lowest of 10: the lowest 10% is under it
    statuses = {q["question"]: q["status"] for r in rows for q in r["questions"]}
    assert statuses[same[0]] == statuses[cross[0]] == LOW_SCORE
    assert statuses[same[1]] == statuses[cross[1]] == "ok"
    assert statuses["What is a Working Day according to the document?"] == VAGUE  # not scored
    assert statuses["Quel est le délai de recours de la procédure ?"] == LOW_SCORE
    before = json.dumps(rows)
    filter_pairs(rows, lambda question, passage: scores[question], 0.1, LANGUAGES)  # a second run: same result
    assert json.dumps(rows) == before
