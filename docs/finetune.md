# Fine-tuning the dense embedder (Phase 6)

Status: done and approved (2026-12-12). Decision: the app keeps the base
bge-m3. This page is the Phase 6 report: the summary first, then each step
(training pairs, training, index, final test) and the limitations.

## Summary

The dense part of bge-m3 was fine-tuned on 803 question -> passage pairs
written by qwen3:8b from the procurement regulations and the ANSSI hygiene
guide, then tested once on the Phase 5 questions.

**Result in three lines:**

- **New questions about the training documents: a gain** (dev MRR 0.638 ->
  0.702; the dev set also chose the epoch, so this number is optimistic).
- **Questions about unseen documents: no gain** (held-out MRR 0.891 ->
  0.893), because the base model is already at the ceiling there.
- **No overfitting to the training documents**: dense search loses nothing
  on unseen documents, and questions about them are not pulled towards the
  training documents.

| Questions (dense search) | Searched in | MRR base -> fine-tuned | R@1 | R@5 | nDCG@10 |
|---|---|---|---|---|---|
| **dev**: 82 new questions about the training documents, LLM-written | 545 training passages | 0.638 -> **0.702** | 0.524 -> 0.549 | 0.780 -> 0.878 | - |
| **held-out**: 32 Phase 5 questions about unseen documents | user's groups | 0.891 -> 0.893 | 0.812 -> 0.812 | 1.000 -> 1.000 | 0.708 -> 0.710 |
| held-out (32) | whole corpus | 0.864 -> 0.867 | 0.781 -> 0.781 | 0.969 -> 1.000 | 0.683 -> 0.680 |
| **seen**: 21 Phase 5 questions about the training documents (their pages kept out of training) | user's groups | 0.905 -> 0.888 | 0.810 -> 0.810 | 1.000 -> 0.952 | 0.693 -> 0.638 |

The dev row and the others are not on the same scale: dev counts only the
chunk the question was written from, the Phase 5 questions accept any chunk
of the expected page.

1. **Gain on new questions about the training documents (dev).** The 82
   questions and their 54 chunks were never trained on. MRR +0.064, the
   answer in the top 5 for 88% of the questions instead of 78%; 32 questions
   ranked better, 8 worse. *The dev set also chose the learning rate and the
   epoch*, the best of 6 settings, so 0.702 is an optimistic number. The
   gain itself does not come from that choice: all 6 settings beat the base
   model, by 0.030 to 0.064 (0.048 on average). These questions come from
   the same LLM and the same prompt as the training pairs. The 21 "seen"
   Phase 5 questions, on the same documents but written another way, do not
   show the gain: the base model already ranks the answer 1st (17) or 2nd
   (4) there, so they could hardly show one.
2. **No gain on unseen documents (held-out): the base model is at the
   ceiling.** It already finds the answer in the top 5 for all 32
   questions, first for 26 of them, 2nd or 3rd for the other 6. Only those
   6 could improve: 3 did, 2 got worse, 1 did not move, and one question
   fell from 1st to 2nd. With the reranker (the app), both models give the
   same MRR (0.924 held-out, 0.944 seen). So this test shows that
   fine-tuning does not help *here*; it cannot show what it would do on
   harder questions or a larger corpus.
3. **No overfitting to the training documents.** A model that had learned to
   prefer them would lose on the unseen documents, and would return training
   chunks for their questions. Neither happens in dense search: held-out
   MRR does not drop, and over the whole corpus the held-out questions get
   *fewer* training chunks in their top 5 (0.56 instead of 0.84 on
   average). Two details against it, both small: one of the 21 seen
   questions, syn-answer-21, falls from rank 2 to 7 behind training chunks
   about the same kind of deadline, and hybrid search without the reranker
   (not the app's mode) goes from 0.818 to 0.794 on the held-out questions
   (step 6.4).
4. **Decision (student, 2026-12-12): the app keeps the base bge-m3.** Nothing
   in the test favours the fine-tuned model, and keeping the base avoids a
   second 2.3 GB model and the re-indexing that a retrained model needs. The
   fine-tuned model and the `kb_ft` index stay as the Phase 6 experiment.

## Plan (approved 2026-12-11)

- Only the dense part of bge-m3 is fine-tuned; the sparse vectors keep
  coming from the base model (a fine-tuned folder has no sparse head, and
  FlagEmbedding would silently make a random one).
- Split by document family, so the test questions are on documents the
  model never saw: training = the World Bank procurement regulations (EN,
  FR) and the ANSSI hygiene guide (EN, FR); test = setting
  `finetune_test_docs` (ANSSI ransomware guide, ITCILO code of conduct, ILO
  harassment policy, World Bank anti-corruption guidelines and guide). A
  training chunk with dense cosine >= 0.75 to a test chunk is left out,
  and so are the pages listed by Phase 5 test questions.
- Training pairs written by the local LLM (step 6.1), training with a plain
  PyTorch loop, settings chosen on a dev set of training-document chunks
  (step 6.2), an index with the fine-tuned dense vectors (step 6.3), and the
  final test, run once (step 6.4).

## Step 6.1: training pairs

`uv run python -m app.pairs` (then `--filter`; details and a review sample
of 30 pairs: `eval/finetune/pairs_summary.md`). qwen3:8b wrote one English
and one French question for each of the 545 kept training chunks (54 of
them dev chunks). After the checks and the two cleanups asked by the
student (vague source names, lowest 10% of the base reranker's scores per
kind) and the repair below: **885 pairs**, train 803 (418 same language,
385 cross-lingual), dev 82 (41 + 41).

### Finding: "Prêteur" (the lender) written for the Borrower

**What happened.** The World Bank procurement regulations are written for
the *Borrower* (French: *l'Emprunteur*), the country that runs the
procurement; the lender is the Bank. Asked for a French question on an
English passage ("The Borrower shall..."), qwen3:8b translated Borrower as
**"le Prêteur", the lender: the opposite party**. 61 cross-lingual French
questions have it, 7 French questions on French passages (which say
"l'Emprunteur") too, and one English question does the reverse ("the
Lender" for "l'Emprunteur"): **69 of the 1,090 generated questions**, all
on the procurement regulations. Every one of the 69 passages names the
Borrower. (The first count, in step 6.1, said 67 of 68 French questions
were wrong; reading the 68 again, all are: the one that looked right asks
what "le Prêteur" must make available for an independent review, and its
passage says the Borrower; it mentions "lenders" only as PPP financiers, in
another sentence.)

Examples (before -> after the repair):

- Quel est le délai imparti **au Prêteur** pour informer la Banque de
  l'attribution du marché ? -> ... **à l'Emprunteur** ...
- Quelles sont les conditions pour que les entreprises publiques soient
  éligibles à des contrats dans le pays **du Prêteur** ? -> ... **de
  l'Emprunteur** ?
- **Le Prêteur** peut-il sélectionner une ONG directement sans procédure de
  sélection compétitive ? -> **L'Emprunteur** peut-il ...
- Combien de jours ouvrés **le Prêteur** a-t-il pour publier l'avis
  d'attribution du contrat ... ? -> ... **l'Emprunteur** ...
- How many working days does **the Lender** have to respond to a complaint
  after receiving it? -> ... **the Borrower** ...

**Why the filters did not catch it.** The consistency filter of step 6.1
scores each pair with the base reranker. On the 61 cross-lingual pairs the
reranker scored the *wrong* question higher than the corrected one (median
0.426 with "Prêteur", 0.308 with "Emprunteur"; the corrected one higher in
only 3 of 61). The base bge-m3 dense vectors do the same (median cosine to
the passage 0.670 wrong, 0.665 corrected; corrected closer in 16 of 61).
Within French (French question, French passage) both models prefer the
corrected question (reranker 0.907 -> 0.997, 8 of 8; dense 7 of 8). Across
languages, models that match a question to a passage by its subject treat
"Prêteur" and "Borrower" as the same subject (a loan); who does what is
lost. A score threshold cannot find a role swap; only reading or a rule on
the words can.

**What it would have taught.** 61 of the 69 were used for training (53)
and in the dev set (8 of 83 dev questions): the model learned that "le
Prêteur" asks about the Borrower, and the dev set, written by the same LLM
with the same error, would have rewarded it.

**Repair (2026-12-12).** `uv run python -m app.pairs --fix-borrower`
rewrote the 69 questions with French elision (le Prêteur -> l'Emprunteur,
du Prêteur -> de l'Emprunteur, au Prêteur -> à l'Emprunteur, Prêteurs ->
Emprunteurs; Lender -> Borrower), keeping each question's own apostrophe;
the text before the repair stays in pairs.jsonl as `original`. No repaired
question repeats another one. Then `--filter` ran again on the corrected
text (same rules): thresholds 0.8093 -> 0.8097 (same language) and 0.0208
-> 0.0177 (cross-lingual); of the 69, 61 are used (train 54, dev 7), 8 are
under the threshold (6 were already, 2 fell under it, 2 others rose above
it); 3 other pairs right at the threshold changed status. Total 886 -> 885
pairs (train 803, unchanged; dev 83 -> 82).

**Filter, so it cannot come back.** `app.pairs.check_question`: a question
that names the lender ("Prêteur", "Lender") while its passage names the
Borrower ("Borrower", "Emprunteur") is not used (status "lender for the
Borrower"), at generation and in `--filter`. The passage is read with its
"Title > Section" header, as the embedder reads it: one chunk's text says
"Bor rower" (a word split by the PDF), and its header ("World Bank
Procurement Regulations for IPF Borrowers") names the Borrowers. The rule
is strict on purpose: a right question about lenders on a passage that
also names the Borrower would be lost too (none in our pairs).

## Step 6.2: training

`uv run python -m app.finetune train` (details, every step's loss:
`eval/finetune/training_summary.md`; memory: `eval/finetune/memory_b*.md`).

**Method.** A plain PyTorch loop; sentence-transformers only loads and saves
the model. The dense vector is bge-m3's: the last layer's [CLS] token,
normalised (checked: our encoding of the 545 training passages equals the
vectors stored in Qdrant, cosine min 0.99971). Contrastive loss at
temperature 0.02 (bge-m3's own value): each question must score its own
passage above the other passages of the batch and one hard negative,
mined once with the base model among the training passages (found for all
803 questions). Two rules keep false negatives out: a passage with dense
cosine >= 0.80 to the answer is never a negative (1,117 such pairs among
the 545 passages, 93% inside one document: overlapping neighbours), and a
hard negative must score below 0.95 x the answer. bf16 autocast, float32
weights and AdamW, warm-up 10% then a constant learning rate (so "epoch k"
is exactly k epochs), seed 2026.

**Memory (8 GB GPU).** Gradient checkpointing is required (without it batch
8 already pages to RAM); fused AdamW saves about 0.5 GiB. Batch 16 with the
token embeddings and the lowest 18 of 24 layers frozen (76M of 568M weights
trained) uses 6.86 of 7.93 GiB at the worst batch, leaving 1 GiB for the
desktop; peak 6.2 GiB reserved by PyTorch during training.

**Grid and choice.** Learning rates 1e-5 and 2e-5, up to 3 epochs each, all
from the base model; the dev set (82 questions on 54 chunks of the training
documents that are never trained on) is scored after each epoch, by the
rank of the chunk each question was written from among the 545 passages
(strict: a neighbouring chunk holding the same sentence counts as a miss).
Re-run after the repair above (2026-12-12, 8.2 min):

| learning rate | epoch | train loss | dev MRR | R@1 | R@5 | R@10 | MRR same language | MRR cross-lingual |
|---|---|---|---|---|---|---|---|---|
| base model | 0 | - | 0.638 | 0.524 | 0.780 | 0.829 | 0.701 | 0.575 |
| 1e-5 | 1 | 0.432 | 0.678 | 0.524 | 0.878 | 0.927 | 0.750 | 0.607 |
| 1e-5 | 2 | 0.181 | 0.691 | 0.549 | 0.854 | 0.939 | 0.745 | 0.637 |
| 1e-5 | 3 | 0.105 | 0.683 | 0.537 | 0.854 | 0.951 | 0.727 | 0.640 |
| **2e-5** | **1** | **0.391** | **0.702** | **0.549** | **0.878** | **0.939** | **0.775** | **0.628** |
| 2e-5 | 2 | 0.122 | 0.696 | 0.537 | 0.854 | 0.927 | 0.741 | 0.651 |
| 2e-5 | 3 | 0.070 | 0.668 | 0.512 | 0.854 | 0.927 | 0.710 | 0.627 |

**Chosen: learning rate 2e-5, 1 epoch** (the rule: highest dev MRR). Dev
MRR 0.638 -> 0.702, R@5 0.780 -> 0.878, R@10 0.829 -> 0.939; 32 dev
questions ranked better, 8 worse, 42 the same. The gain is largest on
same-language questions in MRR (0.701 -> 0.775) and steady across languages
(0.575 -> 0.628).

**The choice is within noise.** One dev question moving from rank 2 to rank
1 changes MRR by 0.006; the three best settings (0.702, 0.696, 0.691) are
about one question apart. The training before the repair chose 2e-5 with
3 epochs (dev MRR 0.710; base 0.645 on 83 questions); after the repair,
3 epochs fell to 0.668. On the 82 dev questions both runs share, the 7
repaired ones explain about 0.013 of that 0.045 drop (they are also harder
for the base model once corrected: 0.680 -> 0.576, so the wrong wording
made the dev set look easier); the rest is spread over other questions,
from the slightly different training data and GPU nondeterminism (two runs
of the same command give step losses up to 0.014 apart). What both runs
agree on: fine-tuning adds about 0.05-0.07 dev MRR, and the training loss
(0.07 after 3 epochs at 2e-5) shows the model can memorise these 803 pairs,
so more epochs are not safer. The model is saved to `models/bge-m3-ft/`
(fp32 safetensors, 2.27 GB, not in git; no sparse head).

## Step 6.3: the index `kb_ft`

`uv run python -m app.ingest --collection kb_ft --dense-model models/bge-m3-ft`
(about 30 s on the GPU): the app's 789 chunks (400 tokens, header), with
dense vectors from the fine-tuned model and sparse vectors from the base
model. `Embedder(..., dense_model=folder)` loads the fine-tuned folder as a
second model and reads only its dense vectors: FlagEmbedding would give
that folder a random sparse head. The folder is part of the registry's
settings key (`...|dense=models/bge-m3-ft`), its weights are not: after
training again, re-index with `--force`.

Checked before the test (`app.finetune evaluate` stops if any check fails):
the same 789 chunks with the same text as `kb`; sparse vectors identical
to the base model's (largest weight gap 0.0); stored dense vectors equal to
our own sentence-transformers encoding with the fine-tuned model (cosine
min 0.9995), so FlagEmbedding reads the folder as it was trained. The
fine-tuned vector of a chunk has cosine 0.908 on average (min 0.849) with
its base vector: the model moved, without being retrained from scratch.

## Step 6.4: final test

`uv run python -m app.finetune evaluate`, run once on 2026-12-12 (2.6 min;
results: `eval/finetune/test_summary.md`, one line per question x model x
scope x mode in `test.jsonl`). The 53 answerable Phase 5 questions, split
by their expected documents: **held-out** (32, all on test documents, the
main result) and **seen** (21, on training documents; their pages were
kept out of the training pairs). No question mixes the two. Each question
is asked as its user (scope "user", the app) and with every group (scope
"corpus": the training documents compete with the answer). Relevance and
metrics as in Phase 5 (page or DOCX section; rank among the 30
candidates). The reranker scores each passage once per question, so a
rerank mode differs between the two models only by its candidates.

Check that the test is the Phase 5 one: the base dense results on the
held-out questions equal the numbers measured before training (MRR 0.891,
R@1 0.812, R@5 1.000 with the user's groups; 0.864 / 0.781 / 0.969 over
the corpus).

| Questions | Scope | Mode | MRR base | MRR fine-tuned | R@1 base | R@1 fine-tuned | R@5 base | R@5 fine-tuned |
|---|---|---|---|---|---|---|---|---|
| held-out (32) | user | dense | 0.891 | 0.893 | 0.812 | 0.812 | 1.000 | 1.000 |
| held-out (32) | user | dense + rerank | 0.924 | 0.924 | 0.875 | 0.875 | 1.000 | 1.000 |
| held-out (32) | user | hybrid | 0.818 | 0.794 | 0.719 | 0.688 | 0.938 | 0.906 |
| held-out (32) | user | hybrid + rerank (app) | 0.924 | 0.924 | 0.875 | 0.875 | 1.000 | 1.000 |
| held-out (32) | corpus | dense | 0.864 | 0.867 | 0.781 | 0.781 | 0.969 | 1.000 |
| held-out (32) | corpus | dense + rerank | 0.918 | 0.918 | 0.875 | 0.875 | 0.969 | 0.969 |
| held-out (32) | corpus | hybrid | 0.751 | 0.742 | 0.656 | 0.656 | 0.844 | 0.812 |
| held-out (32) | corpus | hybrid + rerank | 0.922 | 0.922 | 0.875 | 0.875 | 1.000 | 1.000 |
| seen (21) | user | dense | 0.905 | 0.888 | 0.810 | 0.810 | 1.000 | 0.952 |
| seen (21) | user | dense + rerank | 0.944 | 0.944 | 0.905 | 0.905 | 1.000 | 1.000 |
| seen (21) | user | hybrid | 0.869 | 0.862 | 0.810 | 0.810 | 0.905 | 0.905 |
| seen (21) | user | hybrid + rerank (app) | 0.944 | 0.944 | 0.905 | 0.905 | 1.000 | 1.000 |

(The seen questions give the same numbers over the whole corpus; nDCG@10
and R@10 are in test_summary.md.)

**Rank changes (dense).** Held-out: 3 better, 3 worse, 26 the same, in both
scopes. Better: syn-answer-01 3 -> 2 and syn-answer-32 2 -> 1 in both
scopes, ilo-complaint-recipient 3 -> 2 with the user's groups, hw-20 7 -> 3
over the corpus (a French anti-corruption guide page rises above
procurement chunks). Worse, in both scopes: phase2-deadline-hr 3 -> 4,
hw-06 2 -> 3, syn-answer-33 1 -> 2. Seen: one
question worse, syn-answer-21 2 -> 7 ("Quelle est la durée maximale pour
que le Borrower réponde à une plainte concernant la transmission de
l'intention d'attribuer le contrat ?", answer on an English page): the
fine-tuned model fills ranks 2-5 with French complaint-deadline chunks of
the regulations, the chunks of many near-identical training questions
("Combien de jours ouvrables l'Emprunteur a-t-il pour répondre à une
plainte..."). It is the one local sign of memorised pairs in the test: a
question in the training style is pulled to the training chunks.

**By kind (dense, held-out, MRR base -> fine-tuned).** Same language (20):
0.917 -> 0.925 (user), 0.874 -> 0.892 (corpus). Cross-lingual (12): 0.847
-> 0.840 (user), 0.847 -> 0.826 (corpus). The dev set showed its largest
gain on same-language questions too; across languages the test shows none.

**Training documents in the top 5** (held-out questions, whole corpus, mean
number of the 5 first chunks that come from a training document): dense
0.844 -> 0.562, dense + rerank 0.531 -> 0.438, hybrid and hybrid + rerank
unchanged (1.094, 0.562).

## Limitations

- **Small test, at its ceiling.** 32 held-out questions; with the user's
  groups the base model puts the answer first for 26 and 2nd or 3rd for the
  other 6, so only one or two ranks of 6 questions can be won. A gain
  smaller than about 0.03 MRR cannot be told from noise here.
- **Dev set and training pairs share their author.** Both were written by
  qwen3:8b with one prompt, from the same documents: the dev set rewards
  the training style (it also carried the "Prêteur" error until the
  repair). The choice of learning rate and epochs rests on 82 such
  questions and moved from 3 epochs to 1 after a small data change.
- **One domain shift.** Training documents are procurement and IT hygiene;
  test documents are HR, ransomware, conduct and anti-corruption. The test
  measures transfer to new documents, which is what an assistant whose
  corpus grows needs; it does not measure a model trained on the same
  documents as its questions (the "seen" set comes closest, and shows no
  gain either).
- **Only the top 6 of 24 layers were trained** (8 GB GPU), for at most 3
  epochs, with LLM-written questions. A larger model share, more varied
  questions or human-written pairs might give a different result.

## How to reproduce

```powershell
uv run python -m app.pairs                     # pairs (~11 min, Ollama), then:
uv run python -m app.pairs --fix-borrower      # repair "Prêteur" written for the Borrower
uv run python -m app.pairs --filter            # vague names, lender for the Borrower, lowest reranker scores
uv run python -m app.finetune train            # dev grid -> models/bge-m3-ft (~8 min)
uv run python -m app.ingest --collection kb_ft --dense-model models/bge-m3-ft --force
uv run python -m app.finetune evaluate         # the final test (~3 min)
```

Training on a GPU is not exactly repeatable (step losses up to 0.014 apart
between two runs), so a new run may choose another epoch.
