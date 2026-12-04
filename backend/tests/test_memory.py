"""Tests for app.memory: chat titles, the history and topic the rewrite reads, the token
estimate, the clean-up of the rewritten question and the list of cited documents.

No LLM is called: these are the plain-code parts of the chat memory (the
LLM calls are tested through the API in test_api.py, with a fake LLM).
"""

from types import SimpleNamespace

from app.memory import (chat_language, chat_title, cited_documents, clean_rewrite, estimate_tokens, history_text,
                        memory_used, page_list, rewrite_messages, search_text, strip_citations)


def turn(question: str, answer: str | None, status: str = "ok", language: str = "en", sources=()) -> SimpleNamespace:
    """A stand-in for an app.db.ChatTurn row (only the fields app.memory reads)."""
    return SimpleNamespace(question=question, answer=answer, status=status, language=language, sources=list(sources))


PDF_SOURCE = {"title": "ILO Circular 543", "page_start": 3, "page_end": 4, "section": "Procedure",
              "text": "A written complaint must be filed within six months."}


def test_title_is_the_question_cut_at_a_word_boundary():
    assert chat_title("  What is   the deadline? ", 60) == "What is the deadline?"
    title = chat_title("Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel ?", 60)
    assert title == "Dans quel délai dois-je déposer une plainte écrite pour…"
    assert len(title) <= 61
    assert chat_title("x" * 100, 10) == "x" * 10 + "…"  # one long word: cut inside it


def test_history_holds_questions_and_answers_without_citations_or_passages():
    turns = [
        turn("What is the deadline?", "Six months [2]. It starts at the last incident [1][3].", sources=[PDF_SOURCE]),
        turn("Broken question?", None, status="error"),  # failed: left out
        turn("And for gifts?", "I don't know: the documents you have access to do not answer this question."),
    ]
    text = history_text("Earlier: harassment procedure.", turns)
    assert text == ("Summary of an earlier chat:\nEarlier: harassment procedure.\n\n"
                    "User: What is the deadline?\nAssistant: Six months. It starts at the last incident.\n\n"
                    "User: And for gifts?\nAssistant: I don't know: the documents you have access to do not answer "
                    "this question.")
    assert "within six months" not in text  # the passage text never goes into the history
    assert history_text(None, []) == ""


def test_strip_citations_removes_the_markers_and_their_spaces():
    assert strip_citations("Six months [2]. Then [1, 3] HR [4][5].") == "Six months. Then HR."


def test_memory_is_estimated_on_the_history_text():
    assert estimate_tokens("", 3.0) == 0
    assert estimate_tokens("abcd", 3.0) == 2  # rounded up
    turns = [turn("Q?", "A [1].")]
    assert memory_used(None, turns, 3.0) == estimate_tokens("User: Q?\nAssistant: A.", 3.0)


def test_clean_rewrite_keeps_only_the_question():
    assert clean_rewrite("Standalone question: Who receives the complaint?", 1000) == "Who receives the complaint?"
    assert clean_rewrite("Question reformulée : « À qui adresser la plainte ? »", 1000) == "À qui adresser la plainte ?"
    assert clean_rewrite('"Who receives it?"\nThis rewrite replaces "it".', 1000) == "Who receives it?"
    assert clean_rewrite("   \n ", 1000) is None
    assert clean_rewrite("x" * 1001, 1000) is None  # an answer, not a question
    # The label of the prompt's examples, when the model copies it.
    assert clean_rewrite("Rewritten question: Who reviews a report?", 1000) == "Who reviews a report?"
    assert clean_rewrite("Rewritten: Who reviews a report?", 1000) == "Who reviews a report?"


def test_rewrite_prompt_gives_the_topic_then_the_conversation():
    system, user = rewrite_messages("User: Q1?\nAssistant: A.", "et après ?", "Dans quel délai ?")
    assert "Write it in French." in system["content"] and "Example 1" in system["content"]
    # Example 3: a message that is not a question is copied, not replaced by an earlier question.
    example = "Last question: ok thanks, I have another question\nRewritten question: ok thanks, I have another question"
    assert example in system["content"]
    assert user["content"] == ("Topic of the conversation (its first question): Dans quel délai ?\n\n"
                               "Conversation:\n\nUser: Q1?\nAssistant: A.\n\nLast question: et après ?")
    _, no_topic = rewrite_messages("User: Q1?\nAssistant: A.", "and then?", None)
    assert no_topic["content"].startswith("Conversation:")


def test_search_text_puts_the_previous_searched_question_first():
    def turn(question, rewritten=None, status="ok", answer="A."):
        return SimpleNamespace(question=question, rewritten_question=rewritten, status=status, answer=answer)

    first = turn("Dans quel délai dois-je déposer une plainte ?")
    assert search_text([first], "À qui adresser la plainte ?") == ("Dans quel délai dois-je déposer une plainte ?\n"
                                                                    "À qui adresser la plainte ?")
    # The previous turn was rewritten: its rewritten question is what it searched with.
    second = turn("et à qui ?", rewritten="À qui adresser la plainte ?")
    assert search_text([first, second], "Q3") == "À qui adresser la plainte ?\nQ3"
    # A failed turn is skipped, as in the history; no answered turn at all -> None.
    assert search_text([first, turn("broken", status="error", answer=None)], "Q3").startswith("Dans quel délai")
    assert search_text([], "Q1") is None


def test_page_list_merges_and_sorts_the_pages():
    assert page_list({4}) == "p. 4"
    assert page_list({3, 4}) == "pp. 3-4"
    assert page_list({28, 29, 13, 30, 1, 14, 2, 33, 34}) == "pp. 1-2, 13-14, 28-30, 33-34"
    assert page_list({4, 7}) == "pp. 4, 7"


def test_cited_documents_merge_the_places_of_each_document():
    docx = {"title": "Règlement", "page_start": None, "page_end": None, "section": "Plan de passation"}
    page_4 = {**PDF_SOURCE, "page_start": 4, "page_end": 4}
    turns = [turn("Q1?", "A.", sources=[PDF_SOURCE, docx]), turn("Q2?", "B.", sources=[PDF_SOURCE, page_4, docx])]
    assert cited_documents(turns) == ["ILO Circular 543 (pp. 3-4)", "Règlement (section: Plan de passation)"]


def test_cited_documents_sort_the_pages_cited_in_any_order():
    """The case of the screenshot check: pages cited out of order and overlapping, over several answers."""
    guide = {"title": "Guide anti-corruption", "section": "S"}
    cited = [(28, 29), (29, 30), (13, 14), (1, 2), (33, 34)]
    turns = [turn(f"Q{i}?", "A.", sources=[{**guide, "page_start": a, "page_end": b}]) for i, (a, b) in enumerate(cited)]
    assert cited_documents(turns) == ["Guide anti-corruption (pp. 1-2, 13-14, 28-30, 33-34)"]


def test_chat_language_is_the_most_frequent_one():
    assert chat_language([turn("a", "b", language="fr"), turn("c", "d", language="fr"), turn("e", "f")]) == "fr"
    assert chat_language([turn("a", "b", language="unknown")]) == "en"
