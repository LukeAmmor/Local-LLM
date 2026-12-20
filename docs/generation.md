# Generation and citations

How the answer is written and checked. Module `generation`, called by
`pipeline.generate_stream` (Phase 2; rule 4 added in Phase 5).

## What it does

1. **Build the prompt** (`build_messages`): a system message with the rules,
   and a user message with the 5 numbered passages, then the question:

   ```text
   Passages:

   [1] ILO Circular 543: Sexual harassment policy and procedures, pp. 3-4
   <chunk text>

   [2] Règlement de passation des marchés (6e éd., fév. 2025), section: Plan de Passation des Marchés
   <chunk text>
   ...
   Question: <the question>
   ```

2. **Ask qwen3:8b** through Ollama's `/api/chat`, over plain HTTP (httpx),
   as a stream: each piece of text is passed on while the model writes.
3. **Check the citations** (`check_citations`): find the `[n]` markers
   (`[2]`, `[1][3]`, `[1, 3]`), remove the numbers that are not a passage
   (with a warning), and mark each passage cited or not.
4. **Recognise a refusal** (`is_refusal`): the fixed sentence, or an answer
   that starts like it and cites nothing.

If the search found no passage at all, the LLM is not called: the answer is
the refusal sentence.

## The rules given to the LLM

1. Use only the information in the passages.
2. Cite the passage after each sentence, like `[2]` or `[1][3]`.
3. If the passages do not contain the answer, reply with exactly this
   sentence: "I don't know: the documents you have access to do not answer
   this question." (French: "Je ne sais pas : les documents auxquels vous
   avez accès ne répondent pas à cette question.")
4. Answer only if the passages answer the question asked: a passage about a
   related but different subject or procedure does not. (Added in Phase 5.)
5. Write the answer in the question's language (detected by
   `app.langdetect`), even when the passages are in the other one.
6. Be concise.

## Ollama options, and why

| Option | Value | Why |
|---|---|---|
| `think` | false | qwen3 would first write a long reasoning text |
| `truncate` | false | by default Ollama cuts a long prompt silently (measured: 5,126 tokens cut to 2,050); with false it returns an error |
| `temperature` | 0 | always the most likely token: repeatable answers for the evaluation |
| `num_ctx` | 4,096 | the context that fits the 8 GB GPU next to the reranker; every call (answer, rewrite, summary) uses the same value, or Ollama reloads the model |
| `num_predict` | 768 | the longest answer |
| `keep_alive` | -1 (the number) | keeps the model loaded; the string "-1" is refused by Ollama |

## Why this way

- **A fixed refusal sentence**: the program, the UI and the evaluation can
  tell a refusal from an answer. It says "the documents you have access to",
  so it does not reveal that another department's documents would answer.
- **Citations checked by code**, not trusted: an invalid number is removed,
  so a chip never points to a passage that was not given.
- **All 5 passages are kept in the result**, each marked cited or not: the UI
  shows the cited ones, RAGAS needs all of them, the audit log stores both.
- **The question's language is named in the prompt**: a small model tends to
  answer in the language of the passages.
- **The checked answer replaces the streamed text** at the end (the `done`
  event), so a removed citation disappears from the screen too.

## Measured (Phase 5, the app's configuration, 77 questions)

| What | Result |
|---|---|
| Answerable questions refused | 0 / 53 (0 / 14 cross-lingual) |
| Unanswerable questions refused | 20 / 24 (19 / 24 before rule 4) |
| Answers that cite a passage / a passage from an expected page | 98% / 94% |
| Citation precision (cited passages that are relevant) | 83% |
| Faithfulness (RAGAS, qwen3:8b judge): as judged / after our hand check | 0.939 / 0.967 |
| Prompt size | instructions 234 tokens; largest prompt 2,488 of 4,096 |
| Speed (RTX 5060) | reading the prompt about 3,000 tokens/s (0.61 s), writing about 68 tokens/s (0.81 s) |
| Only invalid citation of the run | `[10]`, a footnote number copied from a passage: removed |

Rule 4 was written before its test, with no example from the test
questions, run once, and kept because refusals of unanswerable questions
went up (19 to 20 of 24) while no answerable question was refused.

## Likely jury questions

**How do you limit hallucinations?** The rules allow only the passages; every
sentence must cite one; citations are checked by code; a fixed sentence
replaces a guess. Measured: 0.967 faithfulness after the hand check. Not
solved: 3 of 24 unanswerable questions still get a rule from a related
domain as the answer (from passages the user may read; nothing leaks).

**Why switch thinking off?** qwen3 would write a reasoning text before every
answer: more tokens to write (about 68 per second) and less room in the
4,096-token context, for short answers that only restate 5 passages.

**What if the prompt is too long?** Ollama refuses it (`truncate: false`):
the user gets an error message, and the audit row records the error. With 5
passages of at most 400 tokens it never happened in the test runs.

**Does temperature 0 give exactly the same answer every time?** On the test
runs, yes (the app's 77 answers were identical in two runs). In the app the
wording sometimes changes with the questions asked just before, probably
because Ollama reuses a cached prompt start.

**Why not use the rerank score to decide when to refuse?** See
[search.md](search.md): right cross-lingual passages can score 0.019.

**Why Ollama?** It serves quantised models on Windows and Linux, on the GPU or
the CPU, behind a small HTTP API; our client is about 40 lines of httpx.
