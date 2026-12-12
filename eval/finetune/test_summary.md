# Final test of the fine-tuned embedder (Phase 6, step 4)

Run once by `uv run python -m app.finetune evaluate` on 2026-12-12 (2.6 min): the 53 answerable Phase 5 questions, 32 held-out, 21 seen (held-out: on the test documents, never trained on; seen: on training documents, whose test pages were kept out of the training pairs). Base index `kb` (base dense + base sparse) vs `kb_ft` (fine-tuned dense + base sparse), same chunks. Scope user = the asker's groups + public (as in the app); corpus = every group. Rank of the first relevant chunk among the 30 candidates (relevance as in Phase 5: page or DOCX section). Rerank modes reorder those candidates with the base reranker.

Index check: 789 chunks, same text; sparse vectors equal to the base model's (largest weight gap 0.0); stored dense vectors = our encoding with the fine-tuned model (cosine min 0.99953); cosine to the base dense vector of the same chunk: mean 0.9078, min 0.8489.

## Results

| questions | scope | mode | model | MRR | R@1 | R@5 | R@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| held-out (32) | user | dense | base | 0.891 | 0.812 | 1.000 | 1.000 | 0.708 |
| held-out (32) | user | dense | fine-tuned | 0.893 | 0.812 | 1.000 | 1.000 | 0.710 |
| held-out (32) | user | dense+rerank | base | 0.924 | 0.875 | 1.000 | 1.000 | 0.725 |
| held-out (32) | user | dense+rerank | fine-tuned | 0.924 | 0.875 | 1.000 | 1.000 | 0.727 |
| held-out (32) | user | hybrid | base | 0.818 | 0.719 | 0.938 | 1.000 | 0.654 |
| held-out (32) | user | hybrid | fine-tuned | 0.794 | 0.688 | 0.906 | 1.000 | 0.645 |
| held-out (32) | user | hybrid+rerank | base | 0.924 | 0.875 | 1.000 | 1.000 | 0.730 |
| held-out (32) | user | hybrid+rerank | fine-tuned | 0.924 | 0.875 | 1.000 | 1.000 | 0.730 |
| held-out (32) | corpus | dense | base | 0.864 | 0.781 | 0.969 | 1.000 | 0.683 |
| held-out (32) | corpus | dense | fine-tuned | 0.867 | 0.781 | 1.000 | 1.000 | 0.680 |
| held-out (32) | corpus | dense+rerank | base | 0.918 | 0.875 | 0.969 | 1.000 | 0.705 |
| held-out (32) | corpus | dense+rerank | fine-tuned | 0.918 | 0.875 | 0.969 | 1.000 | 0.699 |
| held-out (32) | corpus | hybrid | base | 0.751 | 0.656 | 0.844 | 0.906 | 0.562 |
| held-out (32) | corpus | hybrid | fine-tuned | 0.742 | 0.656 | 0.812 | 0.938 | 0.574 |
| held-out (32) | corpus | hybrid+rerank | base | 0.922 | 0.875 | 1.000 | 1.000 | 0.704 |
| held-out (32) | corpus | hybrid+rerank | fine-tuned | 0.922 | 0.875 | 1.000 | 1.000 | 0.705 |
| seen (21) | user | dense | base | 0.905 | 0.810 | 1.000 | 1.000 | 0.693 |
| seen (21) | user | dense | fine-tuned | 0.888 | 0.810 | 0.952 | 1.000 | 0.638 |
| seen (21) | user | dense+rerank | base | 0.944 | 0.905 | 1.000 | 1.000 | 0.702 |
| seen (21) | user | dense+rerank | fine-tuned | 0.944 | 0.905 | 1.000 | 1.000 | 0.704 |
| seen (21) | user | hybrid | base | 0.869 | 0.810 | 0.905 | 1.000 | 0.624 |
| seen (21) | user | hybrid | fine-tuned | 0.862 | 0.810 | 0.905 | 1.000 | 0.619 |
| seen (21) | user | hybrid+rerank | base | 0.944 | 0.905 | 1.000 | 1.000 | 0.687 |
| seen (21) | user | hybrid+rerank | fine-tuned | 0.944 | 0.905 | 1.000 | 1.000 | 0.687 |
| seen (21) | corpus | dense | base | 0.905 | 0.810 | 1.000 | 1.000 | 0.693 |
| seen (21) | corpus | dense | fine-tuned | 0.888 | 0.810 | 0.952 | 1.000 | 0.638 |
| seen (21) | corpus | dense+rerank | base | 0.944 | 0.905 | 1.000 | 1.000 | 0.708 |
| seen (21) | corpus | dense+rerank | fine-tuned | 0.944 | 0.905 | 1.000 | 1.000 | 0.704 |
| seen (21) | corpus | hybrid | base | 0.869 | 0.810 | 0.905 | 1.000 | 0.624 |
| seen (21) | corpus | hybrid | fine-tuned | 0.862 | 0.810 | 0.905 | 1.000 | 0.617 |
| seen (21) | corpus | hybrid+rerank | base | 0.944 | 0.905 | 1.000 | 1.000 | 0.698 |
| seen (21) | corpus | hybrid+rerank | fine-tuned | 0.944 | 0.905 | 1.000 | 1.000 | 0.687 |

## Rank changes, dense (fine-tuned vs base)

| questions | scope | better | worse | same |
|---|---|---|---|---|
| held-out | user | 3 | 3 | 26 |
| held-out | corpus | 3 | 3 | 26 |
| seen | user | 0 | 1 | 20 |
| seen | corpus | 0 | 1 | 20 |

Questions whose rank changed (rank base -> fine-tuned; '-' = not in the candidates):

- held-out, user: ilo-complaint-recipient (cross-lingual, candidate) 3 -> 2: À qui dois-je adresser une plainte écrite pour harcèlement sexuel ?
- held-out, user: phase2-deadline-hr (cross-lingual, candidate) 3 -> 4: Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel ?
- held-out, user: hw-06 (cross-lingual, assisted) 2 -> 3: Should we pay the ransom after a ransomware attack?
- held-out, user: syn-answer-01 (synthetic) 3 -> 2: What happens if someone makes a false accusation of sexual harassment?
- held-out, user: syn-answer-32 (synthetic) 2 -> 1: Who is considered a recipient of Loan proceeds according to the World Bank Anti-Corruption Guidelines?
- held-out, user: syn-answer-33 (synthetic) 1 -> 2: Quelles mesures peut prendre la Banque en cas de fraude ou de corruption par un bénéficiaire des fonds du Prêt ?
- held-out, corpus: phase2-deadline-hr (cross-lingual, candidate) 3 -> 4: Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel ?
- held-out, corpus: hw-06 (cross-lingual, assisted) 2 -> 3: Should we pay the ransom after a ransomware attack?
- held-out, corpus: hw-20 (assisted) 7 -> 3: Une entreprise qui refuse aux enquêteurs de la Banque l'accès à ses états financiers commet-elle une faute ?
- held-out, corpus: syn-answer-01 (synthetic) 3 -> 2: What happens if someone makes a false accusation of sexual harassment?
- held-out, corpus: syn-answer-32 (synthetic) 2 -> 1: Who is considered a recipient of Loan proceeds according to the World Bank Anti-Corruption Guidelines?
- held-out, corpus: syn-answer-33 (synthetic) 1 -> 2: Quelles mesures peut prendre la Banque en cas de fraude ou de corruption par un bénéficiaire des fonds du Prêt ?
- seen, user: syn-answer-21 (cross-lingual, synthetic) 2 -> 7: Quelle est la durée maximale pour que le Borrower réponde à une plainte concernant la transmission de l'intention d'attribuer le contrat ?
- seen, corpus: syn-answer-21 (cross-lingual, synthetic) 2 -> 7: Quelle est la durée maximale pour que le Borrower réponde à une plainte concernant la transmission de l'intention d'attribuer le contrat ?

## MRR by kind of question, dense, held-out

| kind | questions | base (user) | fine-tuned (user) | base (corpus) | fine-tuned (corpus) |
|---|---|---|---|---|---|
| cross-lingual | 12 | 0.847 | 0.840 | 0.847 | 0.826 |
| same language | 20 | 0.917 | 0.925 | 0.874 | 0.892 |
| assisted | 13 | 0.962 | 0.949 | 0.896 | 0.897 |
| candidate | 4 | 0.667 | 0.688 | 0.667 | 0.646 |
| synthetic | 15 | 0.889 | 0.900 | 0.889 | 0.900 |

## MRR by kind of question, dense, seen

| kind | questions | base (user) | fine-tuned (user) | base (corpus) | fine-tuned (corpus) |
|---|---|---|---|---|---|
| cross-lingual | 2 | 0.750 | 0.571 | 0.750 | 0.571 |
| same language | 19 | 0.921 | 0.921 | 0.921 | 0.921 |
| assisted | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| synthetic | 14 | 0.857 | 0.832 | 0.857 | 0.832 |

## Chunks of training documents in the top 5 (held-out questions, whole corpus)

Mean number of the 5 first chunks that come from a training document (the answer is never there): does the fine-tuned model pull the documents it was trained on to the top?

| mode | base | fine-tuned |
|---|---|---|
| dense | 0.844 | 0.562 |
| dense+rerank | 0.531 | 0.438 |
| hybrid | 1.094 | 1.094 |
| hybrid+rerank | 0.562 | 0.562 |
