# Evaluation (Phase 5)

Status: in progress. The results (retrieval, access test, answers, RAGAS)
are added step by step.

## Test set

`app.testset` checks and merges three source files into `eval/testset.jsonl`
(how to write and review questions: `eval/README.md`). All questions are
single-turn. Each one is asked as a user of one group, and says what should
be found by document and page (PDF) or section heading (DOCX), never by
chunk: the same test set works for every chunk size.

| Origin | Questions | How they were written |
|---|---|---|
| candidate | 6 | typed by the student while using the app (Phases 2-4): the access test, the cross-lingual harassment question, two answer-quality failures |
| assisted | 24 | drafted with Claude (an AI assistant, not the system's own LLM) from the source documents, then checked by the student against the pages |
| synthetic | to come | drafted by qwen3:8b (`app.synth`) from sampled passages, reviewed and approved by the student |
| constructed | to come | an approved synthetic question asked again by a group that cannot read its document (built by rule) |

Checks of the assisted questions (2026-12-04): every quote was found on the
page or in the section given; the six second sources in the other language
(ANSSI guide, procurement regulations, anti-corruption guidelines) were
checked by keywords on their page.

## Limitations

- **The judge grades its own model.** RAGAS uses qwen3:8b, the model that
  wrote the answers, as its judge (local only, no external judge). A model
  judging its own answers may be lenient, so the RAGAS scores may be too high.
- **Almost every question was drafted with an LLM.** Only the 6 candidates
  were typed by a person; the 24 assisted questions were drafted with Claude
  and the synthetic ones by qwen3:8b. An LLM tends to reuse the document's
  wording, which helps the search (sparse search most) and may overestimate
  retrieval quality. Each question was checked by the student, and the
  cross-lingual questions share no wording with their document. The results
  are also reported per origin, to see the effect.
- **Small test set.** About 70 questions (about 55 answerable): differences
  under about 10 points between two configurations are within noise.
- **Single-turn only.** The chat follow-up rewrite is not measured here
  (see docs/followup-rewrite.md).
