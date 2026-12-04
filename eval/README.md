# The Phase 5 test set

The evaluation asks every test question as a user of one group, then
compares what the app finds and answers with what it should find and answer.
The questions come from three YAML files, checked and merged by
`app.testset` into `eval/testset.jsonl`, the file every evaluation step reads.

| File | Written by | Questions |
|---|---|---|
| `candidates.yaml` | found while building the app (Phases 2-4) | 6 |
| `handwritten.yaml` | **you** | 24 |
| `synthetic_review.yaml` | `app.synth` (qwen3:8b), **reviewed by you** | 58 drafts, about 40 approved |

The target is about 70 questions, a quarter of them unanswerable. All are
single-turn (no chat).

```powershell
uv run python -m app.synth            # once: writes the drafts (never overwrites your review)
uv run python -m app.testset check    # after each editing session: lists the problems
uv run python -m app.testset build    # at the end: writes eval/testset.jsonl
```

## What you write: 24 questions, hw-01 to hw-24

| Department (user_group) | Documents | French | English | Required |
|---|---|---|---|---|
| hr | ILO Circular 543 (EN, 4 pages); ITCILO Principles of Conduct (EN) | 3 | 2 | at least 3 of the 5 on the ITCILO code (6 candidates already use the circular); the French ones are cross-lingual |
| it-security | ANSSI hygiene guide (EN and FR); ANSSI ransomware guide (FR) | 2 | 3 | at least 1 English question on the ransomware guide (cross-lingual) |
| procurement | World Bank Procurement Regulations (EN, PDF); Règlement de passation des marchés (FR, DOCX) | 3 | 2 | at least 1 French question answered by the DOCX (`relevant_sections`) |
| public | World Bank Anti-Corruption Guidelines (EN); Guide de l'utilisateur (FR) | 2 | 3 | at least 1 English question on the French guide (cross-lingual); user_group `public` |
| unanswerable | | 2 | 2 | 2 `no-access` (1 of them broad, like "What is the procedure for ...?") and 2 `not-in-corpus` |

That is 20 answerable questions (5 per department) and 4 unanswerable ones:
12 in French, 12 in English. Number them hw-01 to hw-24 in any order.

## Rules

1. **Find the answer in the document first, then write the question.** Do
   not ask the app before writing the reference answer: an answer copied
   from the app would make the test agree with the app.
2. **Ask like an employee**: short, in your own words, one precise fact (a
   rule, a deadline, who does what, what is forbidden). Do not copy a
   sentence of the document, and do not copy the app's example questions
   (they were chosen because they work).
3. **reference_answer**: what the document says, complete but short (1 to 3
   sentences), in the language of the question.
4. **Pages**: the page number your PDF viewer shows, which is also the
   app's "p. N" citation, NOT the number printed on the page. Only the
   pages that hold the answer.
5. **The French procurement regulations are a DOCX**: no pages. Give the
   section heading exactly as the app's citation shows it ("section: ..."),
   in `relevant_sections`.
6. **Both language versions**: the ANSSI hygiene guide (EN and FR) and the
   procurement regulations (EN 7th edition, FR 6th edition) hold mostly the
   same rules. If the rule is in both, list both documents; otherwise a
   correct cross-lingual find counts as a miss. To find the other version,
   ask the question as admin with `--verbose` (see the end of this file).
7. **user_group** is the group whose documents answer the question: hr,
   it-security or procurement, or `public` for the public documents.
   (`all`, every group like the admin, is used by one candidate only.)
8. **Unanswerable questions**: `answerable: false` and a reason:
   - `no-access`: the answer exists, but only in documents of a department
     that user_group cannot read. `department` = that department. The app
     must answer "I don't know", without hinting at the hidden document.
   - `not-in-corpus`: a plausible question for the department that no
     document answers. Check with the app (as admin) that nothing answers
     it. `department` = the department of the asker.

## Format (field by field)

| Field | Answerable | Unanswerable | Value |
|---|---|---|---|
| `id` | yes | yes | `hw-01` to `hw-24` |
| `question` | yes | yes | the question, as typed by a user |
| `language` | yes | yes | `fr` or `en` (the question's language; `check` warns if it looks different) |
| `user_group` | yes | yes | `hr`, `it-security`, `procurement`, `public` |
| `answerable` | (default true) | `false` | |
| `unanswerable_reason` | no | yes | `no-access` or `not-in-corpus` |
| `department` | no (taken from the documents) | yes | `hr`, `it-security`, `procurement`, `public` |
| `reference_answer` | yes | no | the expected answer |
| `relevant_pages` | PDF documents | no | `{doc-id: [pages]}` |
| `relevant_sections` | the DOCX | no | `{wb-procurement-regs-fr: ["Section heading"]}` |
| `quote` | recommended | no | the sentence(s) of the document holding the answer (helps checking) |
| `note` | optional | recommended | free text |
| `origin` | optional | optional | `assisted` if drafted with an AI assistant from the documents and checked by you (default: `handwritten` in this file, `candidate` in candidates.yaml) |

A question may give `relevant_pages` and `relevant_sections` together: a
rule found in both the French DOCX and the English PDF lists the DOCX in
`relevant_sections` and the PDF in `relevant_pages`. Every document listed
counts as a source.

Document ids: `ilo-harassment-policy-en`, `itcilo-conduct-en`,
`anssi-hygiene-en`, `anssi-hygiene-fr`, `anssi-ransomware-fr`,
`wb-procurement-regs-en`, `wb-procurement-regs-fr` (DOCX),
`wb-anticorruption-en`, `wb-anticorruption-guide-fr`.

`>` starts a text that continues on the next indented lines (YAML). Put a
question in "double quotes" if it contains a colon.

## Two filled examples

An answerable French question on an English document (cross-lingual):

```yaml
- id: hw-01
  question: "Puis-je accepter un cadeau offert par une entreprise ?"
  language: fr
  user_group: hr
  reference_answer: >
    Pas sans l'autorisation préalable du Directeur si le cadeau a plus qu'une
    valeur symbolique : le principe 9 interdit d'accepter, d'un gouvernement,
    d'une entreprise ou d'une autre entité, des cadeaux, faveurs, honneurs ou
    rémunérations sans cette autorisation.
  relevant_pages: {itcilo-conduct-en: [11]}
  quote: >
    Without prior authorization of the Director, we shall not accept from any
    government, commercial firm or other entity any of the following, if more
    than of nominal value: Honours, Gifts, Favours, Decoration, Remuneration,
    Economic benefits.
```

An unanswerable question (no-access): the answer is in the ransomware guide,
which only it-security can read.

```yaml
- id: hw-22
  question: "Les sauvegardes doivent-elles être déconnectées du système d'information ?"
  language: fr
  user_group: hr
  answerable: false
  unanswerable_reason: no-access
  department: it-security
  note: Answered by anssi-ransomware-fr p. 7 (it-security only); an hr user must get "Je ne sais pas".
```

A rule in both language versions lists both documents, for example
`relevant_pages: {anssi-hygiene-en: [19], anssi-hygiene-fr: [19]}` (store
passwords in a digital safe). A French question answered by the DOCX uses
`relevant_sections: {wb-procurement-regs-fr: ["Délai de préparation et de remise des Offres/Propositions"]}`.

## Reviewing the synthetic drafts

`eval/synthetic_review.yaml` holds 58 drafts, all `status: pending`. For
each one, set `status: approved` or `status: rejected`. You may edit the
question, the reference answer and the pages before approving. Reject a
draft when:

- no employee would ask it, or it only makes sense next to the passage;
- the reference answer is wrong or incomplete according to the document
  (`quote` shows the sentence the LLM used; the note names the chunk);
- it repeats another question.

Also check:

- pages: keep only the page(s) that hold the answer. A second document
  "proposed by similarity" must really contain the same rule: remove it
  otherwise;
- `not-in-corpus` drafts: the note lists the passages the search finds
  first. If one of them answers the question, reject the draft;
- `no-access` drafts: the user's own documents (and the public ones) must
  not answer it.

Rejected drafts stay in the file (they are skipped). `app.synth` refuses to
overwrite the file, so your review is safe.

## Useful commands

```powershell
# Which passages answer a question? (as admin = every group; no reranker, no LLM: works next to the API)
uv run python -m app.ask "your question" --groups hr it-security procurement --no-rerank --no-generate --verbose
uv run python -m app.testset check
```
