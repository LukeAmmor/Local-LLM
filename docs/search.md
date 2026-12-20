# Search and reranking

How the 5 passages given to the LLM are chosen. Modules `retrieval`,
`rerank`, `pipeline` (Phase 2; measured in Phase 5).

```powershell
uv run python -m app.ask "Quelle est la procédure en cas de harcèlement sexuel ?" --groups hr --no-generate --verbose
uv run python -m app.ask "..." --groups hr --mode sparse --no-rerank --verbose   # one stage switched off
```

## What it does

```mermaid
flowchart LR
    Qn["question"] --> E["bge-m3<br/>dense + sparse"]
    E --> D["dense search<br/>top 30"]
    E --> S["sparse search<br/>top 30"]
    D --> F["RRF fusion<br/>k = 60"]
    S --> F
    F --> R["reranker<br/>30 pairs scored"] --> T["best 5<br/>passages 1 to 5"]
```

1. **Embed** the question with bge-m3 (CPU): one dense and one sparse vector.
2. **Search** Qdrant twice, 30 results each. Both queries carry the access
   filter "`allowed_groups` contains one of the user's groups"
   ([access-control.md](access-control.md)). A Python re-check
   (`check_access`) raises an error if a result breaks the rule: a tripwire
   that never fired.
3. **Fuse** with Reciprocal Rank Fusion. A chunk's score is the sum, over the
   searches that found it, of 1 / (k + rank), with k = 60 and rank 1 the
   best. Example: rank 1 in dense and rank 4 in sparse gives 1/61 + 1/64 =
   0.0320; rank 1 in dense only gives 0.0164. Only ranks are used, so the
   two searches need no comparable scores. The best 30 are kept.
4. **Rerank** with bge-reranker-v2-m3 (GPU, fp16): each (question, passage)
   pair is read together and scored between 0 and 1 (a sigmoid on the model's
   output). The passage is read as "Title > Section" + text, the same text
   the embedder saw. Pairs are scored 8 at a time.
5. **Keep the best 5** (`context_passages`): the LLM's context.

Every stage is a switch for the experiments: `--mode dense|sparse|hybrid`,
`--rerank/--no-rerank`, `--no-generate`. `--verbose` shows each candidate's
dense rank, sparse rank and rerank score; the audit log stores them too.

## Why this way

- **Two searches**, because each misses what the other finds: dense finds
  paraphrases and translations, sparse finds exact terms (paragraph numbers,
  names, "SEA/SH").
- **Our own RRF** (a few lines) instead of Qdrant's built-in fusion: it keeps
  each chunk's dense and sparse ranks, which the experiments and the audit
  log show.
- **A cross-encoder after the search.** The search compares vectors computed
  separately for the question and the passage (a bi-encoder): fast enough for
  the whole collection, but approximate. The reranker reads both together,
  so every word of the question meets every word of the passage: more
  accurate, but one model run per pair, so only for the 30 candidates.
- **30 candidates, 5 passages.** 30 pairs take under a second on the GPU;
  5 passages fit the LLM's 4,096-token context with the instructions.

## Measured (Phase 5, 53 answerable questions, the app's index)

| Mode | Recall@5 | MRR | Answer ranked first |
|---|---|---|---|
| dense | 1.000 | 0.896 | 43 / 53 |
| sparse | 0.849 | 0.732 | - |
| hybrid | 0.925 | 0.838 | 40 / 53 |
| **hybrid + rerank (the app)** | **1.000** | **0.932** | **47 / 53** |
| dense + rerank | 1.000 | 0.932 | 47 / 53 |

- Recall is at a ceiling (the access filter leaves 51 to 598 chunks per
  user); the order is what differs, so MRR decides.
- Sparse fails across languages: Recall@5 0.50 on the 14 cross-lingual
  questions. Fused without the reranker, its bad list pulls hybrid below
  dense (0.71 cross-lingual); the reranker repairs it (1.00).
- Dense + rerank ties the app: on this test set the sparse half adds nothing
  measurable. It stays for exact-term questions, which the test set has few
  of. The CPU profile of Docker uses dense alone (no reranker).
- Reranker time: 0.7 to 1.0 s for 30 passages on the GPU, 50 to 54 s on the
  CPU. With batches of 32, some questions took 12.8 s (Windows had put part
  of the reranker's memory in RAM); batches of 8 fixed it, median 0.38 s,
  same MRR (docs/vram-budget.md, lesson 7).

## Likely jury questions

**Why keep hybrid if dense + rerank does as well?** Sparse search is meant for
exact terms, names and numbers, and this test set has few questions that
depend on them, so it can show neither its value nor its uselessness. Dense
+ rerank is documented as the simpler alternative.

**Why not answer "I don't know" when the best rerank score is low?** Right
answers across languages can score very low: 0.019 for a French question on
the right English passage. On the test set a cut-off at 0.05 refused 3 right
answers, and choosing a threshold on the test questions would be tuning to
the test. No cut-off.

**What is k in RRF?** A constant that softens the first ranks: with k = 60,
rank 1 is worth 1/61 and rank 2 1/62, so a chunk found by both searches
usually beats a chunk found by one only. 60 is the value of the original
paper (Cormack et al., 2009).

**Why does the reranker read the header?** The passage text alone often does
not say which document or chapter it comes from; the header gives the same
context the embedder had.

**Why 5 passages and not 10?** The context budget. The 5 longest passages
measured take 2,475 tokens, the instructions 234 and the answer up to 768: 10
passages would not fit in 4,096 tokens, and a larger context does not fit
next to the reranker on 8 GB. The 800-token test (twice the text per
passage, 8k context) did not answer better.
