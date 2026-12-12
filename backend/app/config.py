"""Central configuration for the whole project.

What: one `Settings` class holds every value that may change between
machines or experiments: model names, devices, URLs, chunking parameters.

Why: the same code must run on the Windows dev machine (GPU) and later on a
Linux server (maybe CPU only), and the experiments change chunk sizes and
retrieval stages. Instead of editing code, we change settings.

How: pydantic-settings reads, in this order of priority:
  1. environment variables prefixed with RAG_ (e.g. RAG_EMBED_DEVICE=cpu)
  2. the .env file at the repository root
  3. the defaults written below
Pydantic also validates types, so a typo like RAG_EMBED_DEVICE=gpu fails
immediately with a clear error instead of crashing later.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> parents[2] is the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]

Device = Literal["cuda", "cpu"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Paths ---
    data_dir: Path = REPO_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        """Downloaded documents, one folder per department (gitignored)."""
        return self.data_dir / "raw"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.yaml"

    @property
    def db_path(self) -> Path:
        """SQLite database: document registry, users and audit log."""
        return self.data_dir / "app.db"

    # Default devices come from the Phase 0 measurements (docs/vram-budget.md):
    # on an 8 GB GPU only "embedder on CPU + reranker on GPU + 4k context" fits
    # without Windows paging GPU memory to RAM. One question embeds in ~0.3 s
    # on the CPU, but the reranker needs the GPU (~50 s for 30 passages on CPU).

    # --- Languages ---
    # Documents detected as another language are skipped by ingestion
    # (app.langdetect knows English and French only).
    supported_languages: list[str] = ["en", "fr"]

    # --- Embedding model (dense + sparse vectors) ---
    # bge-m3 is multilingual: an English question finds French passages and back.
    embed_model: str = "BAAI/bge-m3"
    embed_device: Device = "cpu"
    embed_fp16: bool = True  # half precision halves memory; only used on cuda
    embed_batch_size: int = 16
    embed_max_length: int = 1024  # max tokens per text given to the embedder
    # Ingestion is a separate process that runs while the LLM is unloaded, so
    # it can use the GPU (about 35x faster than the CPU for many chunks).
    ingest_embed_device: Device = "cuda"

    # --- Chunking ---
    chunk_size_tokens: int = 400  # maximum chunk length, in bge-m3 tokens
    chunk_overlap_ratio: float = 0.15  # share of a chunk repeated at the start of the next one
    chunk_add_header: bool = True  # prepend "Title > Section" to the text that is embedded

    # --- Retrieval (question time) ---
    # dense = meaning, sparse = keywords, hybrid = both merged with RRF.
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    retrieval_top_k: int = 30  # candidates kept by the search (each search of hybrid returns this many)
    rrf_k: int = 60  # Reciprocal Rank Fusion constant: score = sum of 1 / (rrf_k + rank)
    context_passages: int = 5  # passages given to the LLM (best after reranking, or after the search)
    public_group: str = "public"  # every user may read the documents of this group

    # --- Reranker (cross-encoder) ---
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_device: Device = "cuda"
    rerank_fp16: bool = True
    # (question, passage) pairs scored at once. 8, not all 30 candidates: a big
    # batch needs more GPU memory after the LLM has filled the card, and Windows
    # then puts it in normal RAM (12.8 s per question instead of 0.4 s; measured,
    # docs/vram-budget.md, lesson 7). It is also faster, and 76 of the 77 test
    # questions keep the same 5 passages as with 32 (same MRR and Recall@5).
    rerank_batch_size: int = 8
    rerank_max_length: int = 1024  # max tokens for one (question, passage) pair

    # URLs use 127.0.0.1, not "localhost": on Windows, "localhost" tries IPv6
    # (::1) first, and Ollama and Qdrant only listen on IPv4, which costs about
    # 2 s per new connection (measured in Phase 1).

    # --- LLM served by Ollama ---
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:8b"
    llm_num_ctx: int = 4096  # context window in tokens; drives the KV cache size in VRAM
    # How long Ollama keeps the model loaded after a request: a duration ("10m")
    # or a number of seconds; -1 = forever (the API server, so no question waits
    # for the model to load), 0 = unload at once.
    llm_keep_alive: str = "10m"
    llm_num_predict: int = 768  # maximum answer length in tokens
    # 0 = always the most likely token. Nearly the same answer every run: the
    # wording still changes sometimes with the questions asked just before.
    llm_temperature: float = 0.0
    llm_timeout_s: float = 300.0  # the first request also loads the model

    # --- Vector database ---
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "kb"  # experiments use other names, e.g. kb_c256

    # --- API server (Phase 3) ---
    # Ports 80, 8000 and 8080 are taken on the dev machine (other Docker stacks).
    api_host: str = "127.0.0.1"  # only this machine can connect
    api_port: int = 8100
    question_max_chars: int = 1000  # longer questions are refused (they would also fill the LLM context)
    page_image_dpi: int = 150  # source page images: an A4 page at 150 dpi is 1240 x 1754 pixels

    # --- Chats and chat memory (Phase 4, app.memory) ---
    # A follow-up question is rewritten into a standalone question from the
    # chat's history (its questions and answers, never the old passages); the
    # answer step itself stays single-turn (5 passages, same prompt).
    # The memory limit is in ESTIMATED tokens: characters / chat_chars_per_token.
    # qwen3 measured (Phase 4): French prose about 4.0 characters per token,
    # English 5.4, table-like text 2.0. 3.0 overestimates prose on purpose.
    # 2,000 estimated tokens = 6,000 characters (about 10 turns); even at 2.0
    # characters per token that is 3,000 real tokens, under the rewrite call's
    # room (num_ctx 4096 - instructions - question - rewrite_num_predict).
    # Lower it in .env to show the lock in a demo: 600 locks the demo chat after
    # 5 questions (with summary_num_predict 200: CLAUDE.md, "Step 7.4").
    chat_memory_tokens: int = 2000
    chat_chars_per_token: float = 3.0
    chat_title_max_chars: int = 60  # a new chat's title: its first question, cut at a word boundary
    chat_rename_max_chars: int = 80  # longest title a user may type
    rewrite_num_predict: int = 128  # maximum length of the rewritten question, in tokens
    # Follow-ups: the search embeds the previous turn's searched question + the
    # rewritten question; the reranker and the answer read the rewritten
    # question alone (rewrite v3, docs/followup-rewrite.md). False: search with
    # the rewritten question alone.
    rewrite_search_with_previous: bool = True
    summary_num_predict: int = 300  # maximum length of the summary of a locked chat, in tokens

    # --- Evaluation (Phase 5) ---
    # The test set's source files and the built test set live in eval/
    # (eval/README.md explains how to write and review questions).
    eval_dir: Path = REPO_ROOT / "eval"
    # app.synth: questions written by the LLM from sampled chunks, for review.
    synth_seed: int = 2026  # same seed = same chunks and languages chosen
    synth_answerable_per_department: int = 9  # questions answered by one passage
    synth_cross_lingual_share: float = 0.33  # share of them asked in the other language
    synth_not_in_corpus_per_department: int = 2  # plausible questions the documents do not answer
    synth_no_access: int = 10  # generated questions asked again by a user without access
    synth_broad_no_access: int = 4  # broad questions about a restricted document, asked without access
    synth_min_chunk_chars: int = 600  # shorter chunks (headings, lists) give poor questions
    # A passage of the other-language document this similar (bge-m3 dense
    # cosine) is proposed as a second source: the ANSSI guide and the
    # procurement regulations exist in English and in French.
    synth_parallel_min_score: float = 0.80
    synth_num_predict: int = 400  # longest LLM reply when writing one question
    # app.evaluate retrieval: the indexes compared, name -> Qdrant collection.
    # Each one is built by app.ingest (commands in docs/evaluation.md); its
    # chunk size and header are read from the ingestion registry.
    eval_indexes: dict[str, str] = {
        "c400": "kb",  # the app's index: 400 tokens, with header
        "c256": "kb_c256",
        "c800": "kb_c800",
        "c400-nohead": "kb_c400_nohead",
    }
    eval_access_top_k: int = 100  # results checked per search by the access test (the app keeps 30)
    # app.evaluate answers: the configurations whose answers are generated,
    # "index:mode" (index from eval_indexes; mode as in app.evaluate MODES).
    eval_answer_configs: list[str] = [
        "c400:hybrid+rerank",  # the app
        "c400:dense+rerank",  # tied with the app on retrieval: do the answers differ?
        "c400:hybrid",  # what the reranker adds to the answers
        "c400:dense",  # baseline
        "c256:hybrid+rerank",
        "c400-nohead:hybrid+rerank",
        "c800:hybrid+rerank",
    ]
    # Context window of an index when it is not llm_num_ctx: 5 passages of 800
    # tokens do not fit in 4096. Such indexes run last, in two steps: search +
    # rerank first, then the reranker leaves the GPU and the LLM answers alone
    # (the LLM at 8k next to the reranker does not fit: docs/vram-budget.md).
    eval_num_ctx: dict[str, int] = {"c800": 8192}
    # Rerank cut-offs simulated by the answers summary (the app has none):
    # "best rerank score < t -> I don't know, without calling the LLM".
    eval_rerank_cutoffs: list[float] = [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    # app.evaluate ragas (step 5.4): RAGAS on the stored answers, judged by the
    # local LLM (llm_model; no external judge). Configs from eval_answer_configs.
    ragas_configs: list[str] = ["c400:hybrid+rerank", "c400:dense", "c800:hybrid+rerank"]
    # One context window for every config, so the judge is the same for all:
    # c800's 5 passages (up to ~4,500 tokens) + the RAGAS instructions need 8k.
    judge_num_ctx: int = 8192
    judge_num_predict: int = 2048  # longest judge reply (faithfulness lists every statement)
    judge_timeout_s: float = 600.0
    # Answer relevancy asks the LLM for questions the answer would fit, this
    # many times. At temperature 0 every try gives the same question: 1.
    ragas_relevancy_questions: int = 1

    @property
    def eval_results_dir(self) -> Path:
        """Per-question results and summaries of app.evaluate (committed)."""
        return self.eval_dir / "results"

    # --- Fine-tuning the dense embedder (Phase 6) ---
    # Split by document: these documents are only used to TEST the fine-tuned
    # model, never to train it. A document and its translation stay on the
    # same side (both World Bank anti-corruption documents are here).
    finetune_test_docs: list[str] = [
        "anssi-ransomware-fr",
        "itcilo-conduct-en",
        "ilo-harassment-policy-en",
        "wb-anticorruption-en",
        "wb-anticorruption-guide-fr",
    ]
    # A training chunk this similar (bge-m3 dense cosine) to any test chunk is
    # left out: the procurement regulations restate the anti-corruption
    # guidelines. 0.75 drops 27 of 668 chunks (0.80 would drop 11).
    finetune_overlap_max: float = 0.75
    finetune_dev_share: float = 0.1  # share of the training chunks kept apart to choose epochs and learning rate
    finetune_seed: int = 2026  # same seed = same dev chunks and same review sample
    # app.pairs: the LLM writes one English and one French question per chunk.
    pairs_min_chunk_chars: int = 300  # shorter chunks and tables of contents give poor questions
    pairs_num_predict: int = 300  # longest LLM reply (two questions in JSON)
    pairs_review_sample: int = 30  # pairs drawn at random for the student to read
    # --filter: per kind (same language, cross-lingual), the pairs under the score of the lowest share of
    # the training pairs (base reranker) are not used (train and dev alike)
    pairs_rerank_drop_share: float = 0.1
    # Training (app.finetune; values chosen in step 6.2, see eval/finetune/training_summary.md)
    finetune_model_dir: Path = REPO_ROOT / "models" / "bge-m3-ft"  # gitignored: weights are never committed
    finetune_device: Device = "cuda"
    finetune_max_length: int = 512  # tokens per text; the longest training passage has 460
    # Measured (eval/finetune/memory_b*.md, 8 GB GPU, longest passages): batch 32 pages to RAM; batch 16 with
    # 18 frozen layers uses 6.86 of 7.93 GiB (whole GPU), with 12 frozen 7.45; batch 8 with 6 frozen 6.92.
    # Rule: keep >= 1 GiB free for the desktop apps (they vary by about 1 GB), batch 16 for the negatives.
    finetune_batch_size: int = 16  # questions per step, each with its passage and one hard negative
    finetune_frozen_layers: int = 18  # lowest layers of 24 kept frozen (+ token embeddings): 76M weights trained
    finetune_gradient_checkpointing: bool = True  # recompute activations in the backward pass: less memory
    finetune_learning_rates: list[float] = [1e-5, 2e-5]  # each tried from the base model, chosen on dev
    finetune_max_epochs: int = 3  # the dev set is scored after each epoch; the best epoch is kept
    finetune_warmup_share: float = 0.1  # of all the steps of one learning rate's run; then constant
    finetune_weight_decay: float = 0.01
    finetune_temperature: float = 0.02  # scores / temperature before the cross-entropy (bge-m3's own value)
    # dense cosine: too close to be a negative (measured: 1,117 pairs of the 545 passages, 93% inside one
    # document, overlapping neighbours and similar paragraphs; 78 other-language versions)
    finetune_near_passage_min: float = 0.80
    finetune_negative_margin: float = 0.95  # a hard negative scores below this share of the answer's score
    # Step 6.3: the app's chunks with fine-tuned dense vectors and base sparse vectors, built by
    # `uv run python -m app.ingest --collection kb_ft --dense-model models/bge-m3-ft`
    finetune_collection: str = "kb_ft"

    @property
    def finetune_dir(self) -> Path:
        """Training pairs and their summary (committed); the model itself goes to models/ (gitignored)."""
        return self.eval_dir / "finetune"

    # --- Authentication (Phase 3) ---
    # The secret signs the login tokens: whoever knows it can forge a token for
    # any user. It lives in .env only, never in the repository, and the API
    # refuses to start without it. SecretStr prints as "**********".
    jwt_secret: SecretStr = SecretStr("")
    jwt_expire_minutes: int = 480  # a login is valid for one working day
    # Password of the demo users created by `python -m app.seed` (.env only).
    seed_password: SecretStr = SecretStr("")


@lru_cache
def get_settings() -> Settings:
    """Return the settings, created once and then reused (cached)."""
    return Settings()
