# Overview: the whole system on one page

Folio answers employees' questions from internal documents, with a language
model that runs on the same machine. Each answer cites its passages down to
the page, and the search only ever sees the documents of the user's own
departments. Documents and questions are in English and French; a French
question can find an English passage, and the other way round.

## What a user sees

1. They sign in (for example as `hr.officer`) and type a question.
2. The answer appears word by word, with citation chips `[1]`, `[2]`.
3. A chip opens the passage and, for a PDF, the page image with the passage
   marked in yellow.
4. When the documents they may read do not answer, they get one fixed
   sentence: "I don't know: the documents you have access to do not answer
   this question." It does not say whether another department's documents
   would have answered.
5. A follow-up ("Et à qui dois-je l'adresser ?") is understood from the
   chat. When the chat's memory is full, the chat locks and can be continued
   in a new chat that starts from a summary.
6. Admins see every question in the audit log; a manager sees the questions
   of their own department.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Ingestion, once per document (app.ingest)"]
        M["data/manifest.yaml<br/>documents + allowed groups"] --> P["parse<br/>PyMuPDF, python-docx"]
        P --> C["clean"] --> K["chunk<br/>at most 400 tokens"] --> E1["embed<br/>bge-m3: dense + sparse"]
    end
    E1 --> Q[("Qdrant<br/>789 chunks")]
    subgraph online["A question (app.api)"]
        B["Folio web app"] --> A["FastAPI<br/>login, roles"]
        A --> R["rewrite a follow-up<br/>qwen3:8b"]
        R --> E2["embed the question<br/>bge-m3 on the CPU"]
        E2 --> S["search with the access filter<br/>dense + sparse, RRF"]
        S --> RR["rerank 30, keep 5<br/>bge-reranker-v2-m3 on the GPU"]
        RR --> G["answer with citations<br/>qwen3:8b in Ollama"]
        G -->|"streamed (SSE)"| B
    end
    Q --- S
    A --- DB[("SQLite<br/>users, chats, audit log")]
```

## The path of one question

| Step | Module | Where it runs | Time (median, Phase 5) |
|---|---|---|---|
| Check the login token, read the user's groups | `auth`, `api` | Python + SQLite | negligible |
| Follow-ups only: rewrite into a standalone question | `memory` | qwen3:8b (one short call) | not in the Phase 5 test (single-turn) |
| Embed the question | `embeddings` | bge-m3, CPU | 0.24 s |
| Search 30 dense + 30 sparse candidates, access filter inside the query, fuse with RRF | `retrieval` | Qdrant | 0.03 s |
| Rerank the 30 candidates, keep the best 5 | `rerank` | bge-reranker-v2-m3, GPU | 0.78 s (0.38 s since step 7.4, batch 8) |
| The LLM reads the prompt | `generation` | qwen3:8b, GPU | 0.61 s |
| The LLM writes the answer | `generation` | qwen3:8b, GPU | 0.81 s |
| Check the citations, write the audit row and the chat turn | `generation`, `api`, `db` | Python + SQLite | negligible |
| **Whole question** | | | **3.0 s** (90% under 4.2 s) |

`app.pipeline.RagPipeline` ties the middle steps together. The command line
(`app.ask`), the API and the evaluation all call it, so the evaluation
measures exactly the code the app runs.

## Design choices, one line each

- **Everything local.** Documents, search and LLM stay on the machine. The
  models are downloaded once, then used offline. Every port is bound to
  127.0.0.1.
- **The access filter is inside the search query**, not applied afterwards:
  the LLM can never receive a passage the user may not read
  ([access-control.md](access-control.md)).
- **Hybrid search, then a reranker.** Meaning (dense) and keywords (sparse)
  give 30 candidates each; a cross-encoder picks the best 5
  ([search.md](search.md)).
- **A short, checked answer.** Fixed rules, citations checked by code, a fixed
  refusal sentence ([generation.md](generation.md)).
- **Chat memory only rewrites the question.** The answer step always reads
  this turn's 5 passages and nothing else ([chats.md](chats.md)).
- **Small, readable code.** No LangChain or LlamaIndex: about 7,200 lines of
  Python in `backend/app` (2,200 more of tests) and 3,800 of TypeScript in
  the web app, each module starting with what it does, why and how.
- **Every setting in one place.** `backend/app/config.py`, overridable with
  `RAG_...` variables in `.env`.
- **Measured before decided.** The 8 GB GPU budget (Phase 0), the chunk size,
  the header, the search mode, the prompt rule and the fine-tuning were all
  decided on measurements; the decisions log is in `CLAUDE.md`.

## The corpus

Nine public documents from the World Bank, the ILO, the ITCILO and the
French cybersecurity agency ANSSI, given to three departments and a public
area: 789 chunks, 393 in English and 396 in French
([corpus.md](corpus.md)).

| Group | Documents |
|---|---|
| hr | ILO harassment policy (EN), ITCILO code of conduct (EN) |
| it-security | ANSSI hygiene guide (EN and FR), ANSSI ransomware guide (FR) |
| procurement | World Bank procurement regulations (EN PDF, FR DOCX) |
| public | World Bank anti-corruption guidelines (EN) and guide (FR) |

## Results in short

- 0 chunks leaked out of 103,545 checked by the access test.
- 0 of 53 answerable test questions refused; 20 of 24 unanswerable ones
  refused; 94% of the answers cite a passage from an expected page.
- Median 3.0 s per question on an RTX 5060 (8 GB).
- Fine-tuning the embedder: a gain on new questions about the training
  documents, none on unseen documents (the base model is at the ceiling).

Details: [evaluation.md](evaluation.md), [finetune.md](finetune.md).

## The other pages

| Page | Component |
|---|---|
| [ingestion.md](ingestion.md) | manifest, download, parsing, cleaning, chunking |
| [embeddings.md](embeddings.md) | bge-m3 dense and sparse vectors, Qdrant |
| [search.md](search.md) | hybrid search, RRF, reranking |
| [generation.md](generation.md) | prompt, Ollama, citations, "I don't know" |
| [access-control.md](access-control.md) | login, roles, the filter, the audit log |
| [chats.md](chats.md) | chats, follow-up rewrite, memory limit, summaries |
| [api-webapp.md](api-webapp.md) | FastAPI endpoints, streaming, the Folio web app |
| [deployment.md](deployment.md) | Docker Compose, GPU and CPU profiles |
| [vram-budget.md](vram-budget.md) | fitting three models in 8 GB of GPU memory |
| [evaluation.md](evaluation.md), [finetune.md](finetune.md) | Phase 5 and Phase 6 reports |

## Likely jury questions

**Why retrieval (RAG) and not a language model fine-tuned on the documents?**
RAG cites where each claim comes from, applies access rights per question
(a fine-tuned model would mix every department's documents in its weights,
and cannot forget one for one user), and takes a new document by indexing
it, without training.

**Where is the deep learning?** Three neural networks: bge-m3 (a 24-layer
transformer encoder, 568M parameters) turns text into vectors; the reranker,
a cross-encoder, scores a question and a passage read together; qwen3:8b, a
decoder LLM (8 billion parameters, 4-bit), writes the answer. In Phase 6 we
fine-tuned the top layers of bge-m3 with a contrastive loss (in-batch
negatives and mined hard negatives), in our own PyTorch training loop.

**Why qwen3:8b?** It writes English and French, its thinking mode can be
switched off, and at 4-bit (4.6 GB of weights) it fits next to the reranker
on an 8 GB GPU with a 4,096-token context, measured in Phase 0.

**Does anything leave the machine?** Not at question time. The models are
downloaded once (Hugging Face, Ollama), RAGAS's usage statistics are switched
off in code, and Qdrant, the API and the web app listen on 127.0.0.1 only.

**What happens when a document changes?** `python -m app.ingest` sees a new
file fingerprint (SHA-256), deletes the document's old chunks and indexes it
again; unchanged documents are skipped.
