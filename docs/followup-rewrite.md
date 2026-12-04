# Finding: follow-up questions in a chat (the rewrite step)

Phase 4, measured on 2026-12-04 on the real stack (qwen3:8b, bge-m3,
bge-reranker-v2-m3, Qdrant). One chat of eight messages: a small qualitative
study, not a benchmark. The Phase 5 evaluation is single-turn and does not
measure this.

## The problem

The search reads one question at a time. A follow-up such as "Et à qui
dois-je l'adresser ?" has no subject, so the search finds nothing useful or
drifts to another document.

## The design

Before the search, one short LLM call rewrites the follow-up into a
standalone question, shown as "Searched as" under the question. The answer
step stays single-turn: 5 passages and no chat history, so every claim still
comes from this turn's passages (`app.memory`, `app.api`).

## The test chat

User hr.officer (groups hr + public), typed by the student, typos kept. The
right document is ILO Circular 543 (`ilo-harassment-policy-en`), "Formal
resolution", pp. 3-4.

| # | Message |
|---|---|
| 12 | Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel ? (first question: the topic) |
| 13 | Et à qui dois-je l'adresser ? |
| 14 | et apres les 6 mois ? |
| 15 | je peut faire plainte pour une autre persone ? |
| 16 | pourquoi il faut faire pleinte ? |
| 17 | si l'email ne repond pas , a qui il faut faire plainte |
| 18 | merci beaucoup |
| 19 | ah oui une autre question |

The policy does not answer 15 (a formal complaint is "a written application"
by "the individual"; a third party appears only for telling the harasser and
for informal help) or 17 (nothing about an email that gets no reply): for
those, "I don't know" is the right answer.

## Three versions of the rewrite

- **v1** (first Phase 4 version): the history and the rule "if the question
  is already clear, copy it".
- **v2**: plus the topic (the chat's first question), the rules "add the
  subject when the message does not name it" and "a message that is not a
  question is copied, never replaced by an earlier question", one French and
  one English example.
- **v3**, one round, three options:
  - **A**: the rule "the rewritten question must name its subject in full"
    and a third example: a message that is not a question, copied unchanged.
  - **B**: the v2 rewrite, but the search embeds the previous turn's searched
    question + the rewritten question (one text, two lines). The reranker and
    the answer read the rewritten question alone.
  - **A+B**: both.

## Method: a controlled replay

Every version rewrites each message from the same history (the original
chat's questions and answers), so the only difference is the change tested.
Each searched question then goes through the real search, reranker and
answer step. v1 is the original live chat (same history; its reranker ran on
the GPU, the replay's on the CPU).

## What was searched

| # | v1 | v2 (and B) | v3 A (and A+B) |
|---|---|---|---|
| 13 | À qui dois-je adresser la plainte écrite pour harcèlement sexuel ? | Et à qui dois-je adresser la plainte écrite pour harcèlement sexuel ? | *(same as v2)* |
| 14 | Et après les 6 mois ? | Et après les six mois ? | Et après les six mois, dois-je déposer une plainte écrite pour harcèlement sexuel ? |
| 15 | Peut-on déposer une plainte pour une autre personne ? | *(same)* | Puis-je déposer une plainte pour une autre personne ? |
| 16 | pourquoi il faut faire une plainte ? | Pourquoi faut-il déposer une plainte pour harcèlement sexuel ? | *(same as v2)* |
| 17 | *(copied as typed)* | A qui faut-il adresser la plainte si l'email ne répond pas ? | *(same as v2)* |
| 18 | merci beaucoup | merci beaucoup pour l'information sur la plainte pour harcèlement sexuel | merci beaucoup |
| 19 | Pourquoi il faut faire une plainte ? *(an earlier question)* | ah oui, une autre question sur la procédure de plainte pour harcèlement sexuel ? | ah oui une autre question |

## Answers

✓ acceptable, ✗ wrong or unsupported, ~ partly right. Graded by hand against
the policy text.

| # | v1 | v2 | A | B | A+B |
|---|---|---|---|---|---|
| 13 | ✗ the email address | ✓ HRD | ✓ HRD | ✓ HRD | ✓ HRD |
| 14 | ✗ one-month rule tied to the end of the six months | ✗ same misreading | ✓ six-month deadline, no formal procedure after it | ✗ mixes in the World Bank guide | ✓ deadline + both one-month rules (best answer) |
| 15 | ✓ I don't know | ✓ I don't know | ~ I don't know, after a World Bank preamble | ✓ I don't know | ✓ I don't know |
| 16 | ✗ World Bank guide (fraud reporting) | ✓ ILO policy | ✓ ILO policy | ✓ ILO policy | ✓ ILO policy |
| 17 | ✗ World Bank guide | ✗ "the Director-General" | ✗ "the Director-General" | ✗ "the Ethics Officer" (another document) | ✗ "the Ethics Officer" |
| 18 | ✓ "you're welcome", no citation | ✗ advice on taking notes | ✓ "you're welcome", no citation | ✗ advice on taking notes | ✓ "you're welcome", no citation |
| 19 | ✗ answers the earlier question from the World Bank guide | ✗ an answer nobody asked for | ✓ I don't know | ✗ an answer nobody asked for | ✓ I don't know |

| | v1 | v2 | A | B | A+B |
|---|---|---|---|---|---|
| Subject named (13-17) | 1/5 | 2/5 | 3/5 | 2/5 | 3/5 |
| Non-questions copied (18-19) | 1/2 | 0/2 | 2/2 | 0/2 | 2/2 |
| Acceptable answers (13-19) | 2/7 | 3/7 | 5/7 + 1 partial | 3/7 | **6/7** |

## Decision

A+B is kept (setting `rewrite_search_with_previous`, default true). The audit
log shows the exact search text of each follow-up ("Search text").

## Limits

- B alone helped nothing and once hurt: on 14 the previous question pulled
  World Bank passages into the top 5 and the answer mixed the two documents.
  It only paid off together with A.
- Topic change: if the user changes subject, the previous question pulls the
  old subject into the search. The reranker reads the new question alone,
  which limits the damage. This case was not tested.
- 15 and 17 still lack the subject, and 17 gets an unsupported answer in
  every version. The policy says nothing about it, so the model should say
  "I don't know". That is a refusal problem, measured in Phase 5.
- Seven messages in one chat: a difference of one message is anecdotal.

## Lessons for the presentation

1. A small local model follows examples more than rules: "copy a message
   that is not a question" was already a rule in v2 and was ignored; one
   example fixed both messages.
2. A fix on the search side (B) did nothing alone and helped combined with
   the prompt fix: test combinations, not only single changes.
3. Compare versions with a controlled replay: in a live chat, each change
   also changes the rest of the conversation.
