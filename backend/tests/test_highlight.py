"""Tests for app.highlight: the passage is found on its page although cleaning changed its text."""

import pymupdf

from app.highlight import find_run, letters_of, mark_passage, passage_rects


def make_page(lines: list[str]) -> pymupdf.Page:
    """A PDF page with these lines, one every 20 points."""
    page = pymupdf.open().new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 100 + 20 * i), line)
    return page


def marked_lines(page: pymupdf.Page, text: str) -> list[str]:
    return [page.get_textbox(rect).strip() for rect in passage_rects(page, text)]


def test_letters_ignore_case_spaces_punctuation_and_ligatures():
    assert letters_of("Dé\ufb01ni : l\u2019Offre n\u00b0 2") == "définiloffren2"


def test_passage_is_found_across_lines_and_cut_words():
    page = make_page(["Complaints", "The complaint is sent in writ-", "ing to the HR department.", "Another paragraph."])
    # Cleaning joined the lines and the cut word.
    passage = "The complaint is sent in writing to the HR department."
    assert marked_lines(page, passage) == ["The complaint is sent in writ-", "ing to the HR department."]


def test_only_the_words_of_the_passage_are_marked():
    page = make_page(["Gifts are refused. Report every offer at once."])
    (rect,) = passage_rects(page, "Report every offer at once.")
    words = {w[4]: pymupdf.Rect(w[:4]) for w in page.get_text("words")}
    assert rect.contains(words["Report"]) and rect.contains(words["once."])
    assert not rect.intersects(words["refused."])


def test_a_passage_over_two_pages_is_marked_on_both():
    first = make_page(["HR reviews the complaint first.", "It answers within one month."])
    second = make_page(["Running title", "The person can then ask for an investigation."])
    passage = ("It answers within one month.\nThe person can then ask for an investigation.")
    assert marked_lines(first, passage) == ["It answers within one month."]
    assert marked_lines(second, passage) == ["The person can then ask for an investigation."]


def test_short_pieces_alone_are_not_searched():
    # "a" and "5.81" are everywhere on a page; next to a longer sentence they are part of its run.
    assert find_run(["a", "581"], "a581" + "x" * 50) is None
    assert find_run(["581", "onreceiptofthenotification"], "xx581onreceiptofthenotificationyy") == (2, 31)


def test_marking_changes_the_image_only_when_the_passage_is_there():
    page = make_page(["Passwords have at least twelve characters."])
    before = page.get_pixmap().samples
    mark_passage(page, "A sentence of another document.")
    assert page.get_pixmap().samples == before
    mark_passage(page, "Passwords have at least twelve characters.")
    assert page.get_pixmap().samples != before
