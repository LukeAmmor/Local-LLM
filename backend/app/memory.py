"""Chat memory: chat titles, the history of a chat, the follow-up rewrite and the summary.

What and why:
  A follow-up like "And who do I send it to?" cannot be searched as it is:
  "it" means nothing to the search. So before the search, the LLM rewrites
  the follow-up into a standalone question using the chat's history ("Who do
  I send a written complaint about sexual harassment to?"). The search and
  the answer then use that question. The answer step itself is the normal
  single-turn step (app.pipeline, 5 passages, the same prompt): every claim
  still comes from this turn's passages, and the Phase 5 evaluation (single
  turn) measures exactly what a chat answers.

  The history holds questions and answers only, never the old passages, and
  the citation markers are removed from the old answers: their [n] pointed
  to passages that are not in the next prompt.

  The rewrite also gets the conversation's topic: the chat's first question
  (for a chat continued from a locked one, the first question of the chat it
  all started from: app.db.chat_topic). Measured on the real stack: without
  it, qwen3 copied short follow-ups like "et après les 6 mois ?" unchanged,
  and the search drifted to another document. The prompt has a French and an
  English example for the same reason (a small model follows examples better
  than rules), and a third example for a message that is not a question
  (thanks, "another question"): without it, qwen3 replaced such messages by
  an earlier question or added the chat's subject to them.

  The search also reads the previous question (`search_text`): it embeds the
  previous turn's searched question + the rewritten question, while the
  reranker and the answer read the rewritten question alone. When the
  rewrite still forgets the subject, the previous question usually names
  it. Measured on the real stack (docs/followup-rewrite.md): prompt and
  previous question together gave 6 acceptable answers out of 7 follow-ups,
  versus 3 for the earlier prompt alone.

Memory limit: the history goes into the rewrite prompt, and the LLM context
is llm_num_ctx (4096) tokens. Python has no qwen3 tokenizer here, so the size
is ESTIMATED: characters / chat_chars_per_token (3.0 overestimates prose on
purpose, see config.py). The estimate is computed on exactly the text the
rewrite reads (`history_text`). A question is accepted while the history is
within chat_memory_tokens; when an answer pushes it over, the chat locks
(app.api). The user can then start a new chat whose starting context is a
summary of the locked one (`summarize`).

Both LLM calls use the same num_ctx as the answers: Ollama would reload the
model for another context size. Temperature and model come from the settings.
"""

import math
import re
from collections import Counter

from app.config import Settings
from app.generation import CITATION, LANGUAGE_NAMES, LLMReply, chat_stream, location
from app.langdetect import detect_language

REWRITE_PROMPT = """You rewrite the last message of a conversation so that it can be understood without the conversation. The result is used to search internal documents.

Rules:
1. The rewritten question must name its subject in full, so that someone who has not seen the conversation understands it: "the annual leave", not "it", "this" or "the 30 days". If the last message does not name its subject, take it from the topic given or from the previous questions.
2. Replace the words that refer to the conversation ("it", "they", "this procedure", "and for managers?") with what they refer to.
3. If the last message already names its subject, copy it unchanged.
4. If the last message is not a question (thanks, a greeting, "another question"), copy it unchanged: do not add a subject, and never repeat an earlier question of the conversation instead.
5. Do not answer the question and do not add facts.
6. {language_rule}
7. Reply with the rewritten question only, on one line.

Example 1
Topic: Combien de jours de congé annuel ai-je par an ?
Last question: et à temps partiel ?
Rewritten question: Combien de jours de congé annuel a-t-on par an à temps partiel ?

Example 2
Topic: How do I report a conflict of interest?
Last question: who reviews it?
Rewritten question: Who reviews a conflict of interest report?

Example 3
Topic: How do I report a conflict of interest?
Last question: ok thanks, I have another question
Rewritten question: ok thanks, I have another question"""

SUMMARY_PROMPT = """You summarize a conversation between an employee and an assistant that answers from internal documents. The summary is the starting context of a new conversation.

Rules:
1. Keep the main questions and the facts of the answers: deadlines, amounts, names of procedures and services.
2. Use only what is in the conversation. Do not add facts.
3. Write at most {max_words} words, as a short list with one line per topic.
4. {language_rule}"""

CITED_LABEL = {"en": "Documents cited", "fr": "Documents cités"}

# What a small model sometimes writes before the rewritten question.
REWRITE_PREFIX = re.compile(
    r"^(?:rewritten|(?:(?:standalone|rewritten|reformulated|last)\s+)?question(?:\s+(?:reformulée|autonome))?)\s*:\s*",
    re.IGNORECASE)
QUOTES = "\"'«»“”‘’   "


def chat_title(question: str, max_chars: int) -> str:
    """A new chat's title: its first question, whitespace collapsed, cut at a word boundary."""
    text = " ".join(question.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if text[max_chars] != " " and " " in cut:  # do not cut a word in two
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:.-") + "…"


def strip_citations(answer: str) -> str:
    """The answer without its [n] markers (and the spaces before them)."""
    return CITATION.sub("", answer)


def history_text(summary: str | None, turns: list) -> str:
    """The chat's history as the rewrite reads it: the summary it started from, then each question and answer.

    `turns` are app.db.ChatTurn rows. Failed questions are left out; "I don't
    know" answers stay (they tell the rewrite which topics found nothing).
    """
    parts = [f"Summary of an earlier chat:\n{summary}"] if summary else []
    for turn in turns:
        if turn.status == "ok" and turn.answer:
            parts.append(f"User: {turn.question}\nAssistant: {strip_citations(turn.answer)}")
    return "\n\n".join(parts)


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token)


def memory_used(summary: str | None, turns: list, chars_per_token: float) -> int:
    """The chat memory in estimated tokens: the size of the history the next rewrite would read."""
    return estimate_tokens(history_text(summary, turns), chars_per_token)


def language_rule(language: str, what: str) -> str:
    if language in LANGUAGE_NAMES:
        return f"Write {what} in {LANGUAGE_NAMES[language]}."
    return f"Write {what} in the language of the last question."


def complete(s: Settings, messages: list[dict], num_predict: int) -> LLMReply:
    """One LLM call read to the end (no streaming needed for a rewrite or a summary)."""
    for kind, value in chat_stream(s.ollama_url, s.llm_model, messages, s.llm_num_ctx, num_predict,
                                   s.llm_temperature, s.llm_keep_alive, s.llm_timeout_s):
        if kind == "done":
            return value
    raise RuntimeError("the LLM stream ended without its last message")


# --- The follow-up rewrite ---

def rewrite_messages(history: str, question: str, topic: str | None) -> list[dict]:
    system = REWRITE_PROMPT.format(language_rule=language_rule(detect_language(question), "it"))
    user = f"Conversation:\n\n{history}\n\nLast question: {question}"
    if topic:
        user = f"Topic of the conversation (its first question): {topic}\n\n{user}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def clean_rewrite(text: str, max_chars: int) -> str | None:
    """The rewritten question from the LLM's reply: first line, no "Question:" prefix, no quotes.

    None when nothing usable is left, or when it is too long to be a question
    (the model answered instead of rewriting): the caller then searches the
    question as typed.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    line = REWRITE_PREFIX.sub("", lines[0]).strip(QUOTES)
    return line if line and len(line) <= max_chars else None


def rewrite_question(s: Settings, history: str, question: str, topic: str | None) -> tuple[str | None, LLMReply]:
    """Rewrite a follow-up into a standalone question: (rewritten question or None, the LLM's reply)."""
    reply = complete(s, rewrite_messages(history, question, topic), s.rewrite_num_predict)
    return clean_rewrite(reply.text, s.question_max_chars), reply


def search_text(turns: list, question: str) -> str | None:
    """What a follow-up's search embeds: the previous searched question, a new line, then `question`.

    The previous searched question is what the chat's last answered turn
    searched with: its rewritten question, or its typed question when it was
    not rewritten (the first question). Failed turns are skipped, as in the
    history. None when there is no such turn (a continued chat's first
    question): the search then reads `question` alone.
    """
    previous = [t for t in turns if t.status == "ok" and t.answer]
    if not previous:
        return None
    return f"{previous[-1].rewritten_question or previous[-1].question}\n{question}"


# --- The summary of a locked chat ---

def chat_language(turns: list) -> str:
    """The most frequent language of the chat's questions ("en" when none is known)."""
    languages = Counter(t.language for t in turns if t.language in LANGUAGE_NAMES)
    return languages.most_common(1)[0][0] if languages else "en"


def page_list(pages: set[int]) -> str:
    """Pages as a citation: {4} -> "p. 4"; {1, 2, 13, 14, 28, 29, 30} -> "pp. 1-2, 13-14, 28-30"."""
    runs: list[list[int]] = []  # consecutive pages, as [first, last]
    for page in sorted(pages):
        if runs and page == runs[-1][1] + 1:
            runs[-1][1] = page
        else:
            runs.append([page, page])
    if len(runs) == 1 and runs[0][0] == runs[0][1]:
        return f"p. {runs[0][0]}"
    return "pp. " + ", ".join(f"{first}-{last}" if first != last else f"{first}" for first, last in runs)


def cited_documents(turns: list) -> list[str]:
    """The documents the chat's answers cite, in the order first cited: "Title (pp. 1-2, 28-30)".

    Written by code, not by the LLM: a list of titles and pages is exactly the
    kind of detail a small model may change. A PDF's cited pages are merged
    and sorted ("pp. 3-4" and "p. 4" give "pp. 3-4"). A DOCX has no pages: its
    cited sections are listed instead, in the order first cited.
    """
    pages: dict[str, set[int]] = {}  # PDF title -> cited pages
    places: dict[str, list[str]] = {}  # every title, in the order first cited -> DOCX sections
    for turn in turns:
        for source in turn.sources:
            title, start = source["title"], source.get("page_start")
            sections = places.setdefault(title, [])
            if start is not None:
                pages.setdefault(title, set()).update(range(start, (source.get("page_end") or start) + 1))
            elif (where := location(source)) and where not in sections:  # "section: ..."
                sections.append(where)
    lines = []
    for title, sections in places.items():
        where = ([page_list(pages[title])] if title in pages else []) + sections
        lines.append(f"{title} ({'; '.join(where)})" if where else title)
    return lines


def summary_messages(history: str, language: str, max_words: int) -> list[dict]:
    system = SUMMARY_PROMPT.format(max_words=max_words, language_rule=language_rule(language, "the summary"))
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Conversation:\n\n{history}"}]


def summarize(s: Settings, summary: str | None, turns: list) -> str:
    """The starting context of "New chat with summary": the LLM's summary, then the documents cited."""
    language = chat_language(turns)
    max_words = s.summary_num_predict // 2  # about 1.5 tokens per word, with room to finish the list
    reply = complete(s, summary_messages(history_text(summary, turns), language, max_words), s.summary_num_predict)
    text = strip_citations(reply.text).strip()
    documents = cited_documents(turns)
    if documents:
        text += f"\n\n{CITED_LABEL.get(language, CITED_LABEL['en'])}:\n" + "\n".join(f"- {d}" for d in documents)
    return text
