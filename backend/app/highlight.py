"""Mark a cited passage on the image of its PDF page.

What: `mark_passage(page, text)` draws a highlighter over the words of the
passage on this page. The API calls it just before it renders the page, so the
user sees at once where the answer comes from. The PDF file is never changed:
the marks exist only in memory.

Why search again: a chunk keeps its text and its page numbers, not the position
of its words. Cleaning also changed the text (line breaks, words cut by a
hyphen, ligatures), so a plain text search on the page would fail.

How:
  1. Both texts are reduced to their letters and digits, in lowercase:
     "infor-\\nmation" on the page and "information" in the chunk become the
     same letters. For each letter of the page we remember its word, and
     PyMuPDF gives the rectangle of every word.
  2. A passage can run over two pages. It is a list of consecutive sentences,
     so each page holds a run of them: we mark the longest run of sentences
     whose letters are on this page. Only that one: searching the other
     sentences too mostly marked the running headers, which repeat the
     chapter titles on every page.
  3. One yellow rectangle per line is added as a PDF annotation. Its colour is
     multiplied with the page, like a real highlighter: white becomes yellow
     and black text stays black. (The ready-made "highlight" annotation has
     rounded ends, which grow into big ovals on large or vertical text.)
If nothing is found, the page is shown without marks.
"""

import unicodedata

import pymupdf

from app.chunking import split_sentences

MIN_LETTERS = 12  # a shorter run ("a)", "5.81", "Yes.") could be anywhere on the page
COLOR = (1.0, 0.87, 0.45)  # highlighter yellow (red, green, blue between 0 and 1)


def letters_of(text: str) -> str:
    """Only the letters and digits, in lowercase (NFKC: the ligature "ﬁ" becomes "fi")."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def find_run(sentences: list[str], page: str) -> tuple[int, int] | None:
    """The longest run of consecutive sentences found in the page's letters, as (start, end) positions.

    `sentences` and `page` are already reduced by letters_of().
    """
    runs = ["".join(sentences[first:last])
            for first in range(len(sentences)) for last in range(first + 1, len(sentences) + 1)]
    for run in sorted(runs, key=len, reverse=True):
        if len(run) < MIN_LETTERS:
            break
        start = page.find(run)
        if start >= 0:
            return start, start + len(run)
    return None


def passage_rects(page: pymupdf.Page, text: str) -> list[pymupdf.Rect]:
    """The rectangles that cover the passage on this page, one per line of text."""
    words = page.get_text("words")  # (x0, y0, x1, y1, word, block number, line number, word number)
    letters, word_of = "", []  # word_of[i] = the word that letter i belongs to
    for word in words:
        key = letters_of(word[4])
        letters += key
        word_of += [word] * len(key)

    run = find_run([letters_of(s) for s in split_sentences(text)], letters)
    if run is None:
        return []
    lines: dict[tuple[int, int], pymupdf.Rect] = {}  # (block, line) -> rectangle around its marked words
    for word in word_of[run[0]:run[1]]:
        line, rect = (word[5], word[6]), pymupdf.Rect(word[:4])
        lines[line] = lines[line] | rect if line in lines else rect  # | = the rectangle around both
    return list(lines.values())


def mark_passage(page: pymupdf.Page, text: str) -> None:
    for rect in passage_rects(page, text):
        annotation = page.add_rect_annot(rect)
        annotation.set_colors(stroke=(), fill=COLOR)  # (): no outline (the default is a red one)
        annotation.update(blend_mode="Multiply")
