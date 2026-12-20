# Chats and chat memory

How follow-up questions work, and why a chat has a memory limit. Modules
`memory`, `db` (tables `chats`, `chat_turns`), `api` (`/api/ask`,
`/api/chats/...`); in the web app `hooks/useChats.ts`. Phase 4, prompt v3
measured in docs/followup-rewrite.md, demo settings in step 7.4.

## What it does

- **Chats are stored** in SQLite, one owner each. The title is the first
  question, cut at a word boundary (60 characters, no LLM call); a user can
  rename (up to 80 characters) or delete a chat (its audit rows stay).
- **A follow-up is rewritten before the search.** "Et à qui dois-je
  l'adresser ?" means nothing to a search engine. One short LLM call
  (`memory.rewrite_question`, at most 128 tokens) reads:
  - the topic: the chat's first question (for a continued chat, the first
    question of the chat it all started from);
  - the history: the questions and answers of the turns that ended well,
    citation markers removed, never the old passages; a continued chat's
    summary first;
  - the new message;

  and writes a standalone question, for example "À qui dois-je adresser une
  plainte écrite pour harcèlement sexuel ?". The UI shows it under the question
  ("Searched as"), the audit log stores it.
- **The search reads the previous question too.** It embeds the previous
  turn's searched question, a new line, then the rewritten question. The
  reranker and the answer read the rewritten question alone.
- **The answer step stays single-turn:** the same prompt and 5 passages, no
  history. Its language follows the question as typed.
- **A memory limit.** The memory is the size of the history the next rewrite
  would read, estimated as characters / 3.0. While it is within 2,000
  estimated tokens a question is accepted; the answer that pushes it over
  locks the chat (a new question gets 409). The composer shows a meter.
- **"New chat with summary".** The LLM summarises the locked chat in bullet
  points (at most 300 tokens); the code adds the list "Documents cited"
  (titles and pages from the stored sources, so it cannot be invented). The
  new chat is titled "Continued: <old title>" and starts from that summary.

## Why this way

- **Rewrite rather than give the history to the answer prompt**: every claim
  still comes from this turn's passages and is checked the same way; the
  single-turn evaluation measures exactly what a chat answers; and the answer
  prompt keeps the same size.
- **The topic and three examples in the rewrite prompt**: without them, qwen3
  copied short follow-ups ("et après les 6 mois ?") unchanged, and replaced a
  message such as "ah oui une autre question" by an earlier question. A small
  model follows examples better than rules.
- **An estimate, not a count**: there is no qwen3 tokenizer in Python here.
  Measured with qwen3: French prose about 4.0 characters per token, English
  5.4, the worst text seen 2.0. Dividing by 3.0 overestimates prose; 2,000
  estimated tokens = 6,000 characters, at most 3,000 real tokens even at 2.0,
  which fits the rewrite's room (about 3,400 tokens of the 4,096).
- **Lock, then continue from a summary**, rather than silently dropping old
  turns: the user sees what happens and keeps the essentials.

## Measured

Follow-up rewrite, a controlled replay of 7 follow-ups of one real chat
(hr.officer, the harassment complaint), answers graded by hand against the
policy:

| Rewrite version | Acceptable answers |
|---|---|
| v1: history + "copy a clear question" | 2 / 7 |
| v2: + topic, rules, one French and one English example | 3 / 7 |
| A: + "name the subject in full", a third example | 5 / 7 + 1 partial |
| B: v2 + the previous question in the search | 3 / 7 |
| **A + B (kept)** | **6 / 7** |

Demo settings (`RAG_CHAT_MEMORY_TOKENS=600`, `RAG_SUMMARY_NUM_PREDICT=200`):
the demo chat locked after question 5 in 12 runs of 12; the continued chat
started at 168 to 183 of 600 (28 to 31%). A summary of 100 tokens was cut in
4 cases of 7; 150 and 200 never.

## Limits

- The Phase 5 evaluation is single-turn: chats are measured only by the small
  study above (docs/followup-rewrite.md).
- Still failing in that study: some follow-ups keep no subject, and "si
  l'email ne répond pas" gets an answer the policy does not support.
- One extra LLM call per follow-up (shown in the audit log as
  `rewrite_prompt_tokens`).

## Likely jury questions

**What if the rewrite is wrong?** The user sees it ("Searched as") and can ask
again in other words; the audit log keeps it. An unusable rewrite (empty, or
too long to be a question) is ignored: the typed question is searched, with a
warning in the audit row.

**Why not a long-term memory, or a vector store of past chats?** Old answers,
rather than the documents, would then feed new ones. Every answer must come
from this turn's passages and cite them; the summary on demand covers long
chats.

**Why does the search also read the previous question?** When the rewrite
still forgets the subject, the previous question usually names it. It helped
together with the new prompt (6 of 7) but once hurt alone (B: World Bank
passages mixed into an HR answer).

**Can someone read another user's chat?** No. `db.get_own_chat` is the only
way a chat is read; another user's chat answers 404, like a missing one, for
the admin too.

**Why does the summary list its documents by code?** Titles and page numbers
are exactly the details a small model may change; the code builds the list
from the sources stored with each turn.
