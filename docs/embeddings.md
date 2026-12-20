# Embeddings and the vector database

How a chunk becomes vectors, and where they are kept. Modules `embeddings`,
`vectorstore`, `model_files` (Phases 1-2; the fine-tuned variant: Phase 6).

## What it does

One pass of **bge-m3** (`BAAI/bge-m3`, a 24-layer multilingual transformer
encoder, 568M parameters) gives two vectors per text:

| Vector | What it is | Good at |
|---|---|---|
| dense | 1,024 numbers, normalised (length 1), from the first token of the last layer | meaning, across languages: a French question and an English passage that say the same thing are close |
| sparse | a few `{token id: weight}` pairs, weights learned by the model | exact words, names, numbers (like BM25 keyword search, with learned weights) |

The embedder reads at most 1,024 tokens (`embed_max_length`); a chunk is at
most 400 tokens plus its "Title > Section" header.

**Qdrant** (v1.20.2, in Docker) stores one point per chunk in the collection
`kb`:
- vector `dense`, compared with cosine similarity;
- vector `sparse`, compared with a dot product;
- the payload: chunk id, document id, title, department, chunk and document
  language, `allowed_groups`, section(s), pages, text, token count, source URL.
  The search returns it; the access filter reads it.

Payload indexes on `allowed_groups`, `doc_id`, `department` and `language`
make filtering on them fast. A point's id is a UUID5 of the chunk id
(`<doc_id>:<index>`), so the same chunk always gets the same id. Indexing a
document deletes its old points first, then inserts the new ones: no
duplicates, and no leftovers when the new version has fewer chunks.

## Why this way

- **One multilingual model for both searches.** The corpus mixes English and
  French, and users ask in either language. Dense and sparse vectors come
  from the same pass, so hybrid search needs no second model.
- **The embedder runs on the CPU at question time.** One question takes 0.25
  to 0.35 s on the CPU; on the GPU it would take 1.3 GB that the reranker and
  the LLM need (docs/vram-budget.md). Ingestion is the opposite (about 0.05 s
  per chunk on the GPU, 1.8 s on the CPU), so it runs on the GPU in its own
  process, after asking Ollama to unload the LLM.
- **Models resolved once, then offline** (`model_files.local_model_path`).
  Only the PyTorch weights are downloaded (the 2.1 GiB ONNX copy in the bge-m3
  repository is skipped); a cached model never triggers a request to Hugging
  Face.
- **Qdrant**: dense and sparse vectors in the same point, the access filter
  inside the query, payload indexes, a dashboard, and a pinned Docker image.
  Its storage is a Docker named volume (not a Windows folder), its ports are
  bound to 127.0.0.1 (no authentication by default).

## Other collections (experiments)

| Collection | Built with | Used for |
|---|---|---|
| `kb` | 400 tokens, header | the app |
| `kb_c256`, `kb_c800` | `--chunk-size 256 / 800` | Phase 5 chunk-size comparison |
| `kb_c400_nohead` | `--no-header` | Phase 5 header comparison |
| `kb_ft` | `--dense-model models/bge-m3-ft` | Phase 6: fine-tuned dense + base sparse |

## Measured

| What | Result |
|---|---|
| Search mode, c400, 53 answerable questions (Phase 5) | MRR: dense 0.896, sparse 0.732, hybrid 0.838 |
| Across languages (14 questions whose documents are in the other language) | sparse Recall@5 0.50, against 0.97 on the others: keywords do not cross languages, dense does |
| bge-m3 on the GPU | about 1,255 MiB (peak about 1.5 GB while ingesting a batch of 16) |
| Our dense encoding against the vectors stored in Qdrant (Phase 6 check) | cosine at least 0.99971 over 545 passages |
| Fine-tuned dense (Phase 6), held-out questions | MRR 0.891 -> 0.893: no gain, the base model is at the ceiling ([finetune.md](finetune.md)) |

## A trap found in Phase 6

FlagEmbedding silently creates a **random** sparse head when a model folder has
no `sparse_linear.pt`. A fine-tuned folder saved by sentence-transformers has
none. So `Embedder(..., dense_model=folder)` loads the fine-tuned folder as a
second model and reads only its dense vectors; the sparse vectors always come
from the base model. The `kb_ft` check confirmed identical sparse vectors to
`kb` (gap 0.0).

## Likely jury questions

**What is the difference between a dense and a sparse vector?** Dense: 1,024
numbers that describe the meaning; nearly every number is non-zero. Sparse:
one weight per vocabulary token, almost all zero, so only the important words
of the text are stored. Dense finds paraphrases and translations, sparse finds
exact terms.

**Why cosine similarity?** It compares directions, not lengths. bge-m3's dense
vectors are normalised, so cosine equals the dot product.

**Why Qdrant and not FAISS?** FAISS is a vector index without a payload store
or filters: we would have to keep the metadata elsewhere and write the access
filter ourselves. Qdrant filters inside the search and stores sparse vectors
next to the dense ones.

**bge-m3 has a third output (ColBERT, one vector per token). Why not use it?**
It stores hundreds of vectors per chunk. Dense + sparse + the reranker already
put the answer in the top 5 for every answerable test question.

**Why did fine-tuning not help?** The base model already finds the answer in
the top 5 for all 32 held-out questions, first for 26: there was almost
nothing left to gain on this corpus.

**What if bge-m3 is replaced by another model?** The model name is a setting
(`RAG_EMBED_MODEL`); it is part of the registry's settings key, so the next
`app.ingest` re-indexes every document. A model with another vector size
also needs a new collection: the size (1,024) is fixed in `vectorstore.py`.
