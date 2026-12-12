# Fine-tuning the dense embedder (Phase 6)

Status: steps 6.1 (training pairs) and 6.2 (training) done; 6.3 (index)
and 6.4 (final test) next. This page collects the findings of Phase 6.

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
