"""Phase 6, step 2: fine-tune the dense part of bge-m3 on the training pairs.

What: the training pairs of app.pairs (question -> passage of the training
documents) teach the model to put a question's vector next to its passage's
vector, and away from the other passages. Only the dense vector changes
(the [CLS] token of the last layer, normalised: what bge-m3 calls "dense").
The sparse vectors of the app keep coming from the base model (decisions
log: a fine-tuned folder has no sparse head).

Why these choices (Phase 6 plan, approved 2026-12-11):
  - Contrastive loss with in-batch negatives: for each question, its own
    passage must score higher than every other passage of the batch
    (cross-entropy over the scores, divided by a temperature). Plus ONE
    hard negative per question, mined once with the base model: the
    training passage it ranks highest that is not the answer. Two rules
    keep false negatives out: a passage very close to the answer (dense
    cosine >= finetune_near_passage_min) is never a negative, and neither
    is a passage the base model scores above finetune_negative_margin x
    the answer's score (it may answer the question too). Measured on the
    545 passages: 1,117 pairs are that close, 93% of them inside one
    document (overlapping neighbours share sentences, similar paragraphs),
    78 an other-language version. A conservative rule: some of them are
    good negatives. The same rule masks in-batch negatives (a chunk has
    two questions, so its passage can be in the batch twice).
  - Partial fine-tuning: the token embeddings (264M of the 568M weights)
    and the lowest finetune_frozen_layers of the 24 layers stay frozen.
    Fewer weights to update = less GPU memory (gradients + Adam's two
    moments per trained weight) and less forgetting with 800 pairs. How
    many layers: `measure` (GPU memory per setting).
  - bf16 autocast: the matrix products run in bfloat16, the weights and the
    optimizer stay in float32 (an update of 1e-5 would vanish in bf16).
    Gradient checkpointing recomputes each layer's activations during the
    backward pass instead of storing them: slower, much less memory.
  - Learning rate and number of epochs are chosen on the DEV pairs (chunks
    of the training documents that are never trained on), by the MRR of
    the chunk each question was written from (strict: a neighbouring chunk
    holding the same sentence counts as a miss, for both models): each learning
    rate of finetune_learning_rates runs finetune_max_epochs epochs from the
    base model, the dev set is scored after each epoch, the best (learning
    rate, epoch) is saved. The learning rate is constant after a short
    warm-up, so "epoch 2" is exactly two epochs of training. The test
    documents are not used here (step 4, once, at the end).
  - sentence-transformers only loads and saves the model (its folder gets
    the CLS pooling config, so the model loads the same way anywhere); the
    training loop is the plain PyTorch below.

How:
    uv run python -m app.finetune measure                 # GPU memory per number of frozen layers
    uv run python -m app.finetune measure --frozen 12 --no-checkpointing
    uv run python -m app.finetune train                   # dev grid -> models/bge-m3-ft (~10 min)
  `train` needs Qdrant (to check that our encoding equals the vectors of the
  index). It writes eval/finetune/training.jsonl (one line per epoch and
  learning rate, with every step's loss) and training_summary.md.
"""
import argparse
import json
import random
import sys
import time
from datetime import date
from pathlib import Path

import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.evaluate import read_rows
from app.model_files import local_model_path
from app.pairs import ok_pairs
from app.vectorstore import DENSE, all_chunks


# --- Data -------------------------------------------------------------------------------------------

def load_pairs(path: Path) -> tuple[list[dict], list[dict], dict[str, str]]:
    """The usable training and dev pairs, and every passage by chunk id (as the embedder reads it)."""
    rows = read_rows(path)
    if not rows:
        raise SystemExit(f"{path}: no pairs, run `uv run python -m app.pairs` (and --filter) first")
    pairs = {"train": [], "dev": []}
    for row, q in ok_pairs(rows):
        pairs[row["split"]].append({"question": q["question"], "chunk_id": row["chunk_id"],
                                    "cross_lingual": q["cross_lingual"]})
    return pairs["train"], pairs["dev"], {row["chunk_id"]: row["passage"] for row in rows}


def near_passages(vectors: torch.Tensor, ids: list[str], min_cosine: float) -> dict[str, set[str]]:
    """For each chunk id: itself and the chunks whose dense cosine to it is >= min_cosine (normalised
    vectors: the dot product is the cosine). They are never negatives of each other."""
    close = (vectors @ vectors.T) >= min_cosine
    return {ids[i]: {ids[j] for j in torch.nonzero(close[i]).flatten().tolist()} | {ids[i]}
            for i in range(len(ids))}


def mine_hard_negatives(question_vectors: torch.Tensor, passage_vectors: torch.Tensor, passage_ids: list[str],
                        positives: list[str], near: dict[str, set[str]], margin: float) -> list[str | None]:
    """For each question: the passage the base model ranks highest that is not the answer, not nearly the
    same passage, and scores below margin x the answer's score. None if no passage qualifies."""
    scores = question_vectors @ passage_vectors.T
    where = {chunk_id: j for j, chunk_id in enumerate(passage_ids)}
    negatives = []
    for i, positive in enumerate(positives):
        limit = margin * scores[i, where[positive]].item()
        chosen = None
        for j in torch.argsort(scores[i], descending=True).tolist():
            if passage_ids[j] not in near[positive] and scores[i, j].item() < limit:
                chosen = passage_ids[j]
                break
        negatives.append(chosen)
    return negatives


# --- Model ------------------------------------------------------------------------------------------

def load_model(s: Settings):
    """The base bge-m3 as a sentence-transformers model (CLS pooling + normalisation, from its folder)."""
    from sentence_transformers import SentenceTransformer  # imported here: slow, and only needed to train

    model = SentenceTransformer(local_model_path(s.embed_model), device=s.finetune_device)
    if model[1].pooling_mode != "cls":
        raise SystemExit(f"{s.embed_model}: pooling {model[1].pooling_mode!r}, expected 'cls' (bge-m3 dense)")
    return model


def freeze(encoder, frozen_layers: int) -> int:
    """Train only the transformer layers above the lowest `frozen_layers`; the token embeddings and the
    pooler (not used by CLS pooling) stay frozen. Returns the number of trained weights."""
    for weight in encoder.parameters():
        weight.requires_grad = False
    for layer in encoder.encoder.layer[frozen_layers:]:
        for weight in layer.parameters():
            weight.requires_grad = True
    return sum(w.numel() for w in encoder.parameters() if w.requires_grad)


def encode(encoder, tokenizer, texts: list[str], max_length: int, device: str) -> torch.Tensor:
    """Dense vectors as bge-m3 makes them: the last layer's [CLS] token, normalised (with gradients)."""
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        cls = encoder(**tokens).last_hidden_state[:, 0]
    return F.normalize(cls.float(), dim=-1)


@torch.no_grad()
def encode_all(encoder, tokenizer, texts: list[str], s: Settings) -> torch.Tensor:
    """Vectors for many texts, by batches, without gradients and without dropout (on the CPU)."""
    encoder.eval()
    size = s.finetune_batch_size
    return torch.cat([encode(encoder, tokenizer, texts[i:i + size], s.finetune_max_length, s.finetune_device).cpu()
                      for i in range(0, len(texts), size)])


# --- Loss and metrics -------------------------------------------------------------------------------

def not_negatives(question_chunks: list[str], passage_chunks: list[str], near: dict[str, set[str]]) -> torch.Tensor:
    """mask[i, j] is True when passage j must not count as a negative of question i: it is question i's own
    chunk or nearly the same passage. Passage i is question i's answer and stays unmasked."""
    mask = torch.tensor([[p in near[q] for p in passage_chunks] for q in question_chunks])
    mask[range(len(question_chunks)), range(len(question_chunks))] = False
    return mask


def contrastive_loss(questions: torch.Tensor, passages: torch.Tensor, mask: torch.Tensor,
                     temperature: float) -> torch.Tensor:
    """Cross-entropy over each question's scores: passage i (its answer) against every unmasked passage
    of the batch (the other answers and the hard negatives)."""
    scores = (questions @ passages.T) / temperature
    scores = scores.masked_fill(mask.to(scores.device), float("-inf"))
    return F.cross_entropy(scores, torch.arange(len(questions), device=scores.device))


def rank_metrics(question_vectors: torch.Tensor, passage_vectors: torch.Tensor, passage_ids: list[str],
                 pairs: list[dict]) -> dict:
    """MRR, Recall@1/5/10 over all the passages, per question kind too. A question's rank = the position
    of the chunk it was written from."""
    scores = question_vectors @ passage_vectors.T
    ranks = []
    for i, pair in enumerate(pairs):
        order = torch.argsort(scores[i], descending=True).tolist()
        ranks.append(next(r for r, j in enumerate(order, start=1) if passage_ids[j] == pair["chunk_id"]))

    def summary(chosen: list[int]) -> dict:
        n = len(chosen) or 1
        return {"mrr": round(sum(1 / r for r in chosen) / n, 4), "r1": round(sum(r == 1 for r in chosen) / n, 4),
                "r5": round(sum(r <= 5 for r in chosen) / n, 4), "r10": round(sum(r <= 10 for r in chosen) / n, 4),
                "questions": len(chosen)}
    return {"all": summary(ranks),
            "same": summary([r for r, p in zip(ranks, pairs) if not p["cross_lingual"]]),
            "cross": summary([r for r, p in zip(ranks, pairs) if p["cross_lingual"]]),
            "ranks": ranks}


# --- Training ---------------------------------------------------------------------------------------

def make_optimizer(encoder, s: Settings, learning_rate: float, warmup_steps: int):
    """AdamW on the trained weights; the learning rate grows linearly for warmup_steps, then stays.
    fused: one CUDA kernel for the update, without the temporary copies of all the weights that the
    default implementation makes (measured: they decide whether a batch fits in 8 GB)."""
    optimizer = torch.optim.AdamW([w for w in encoder.parameters() if w.requires_grad], lr=learning_rate,
                                  weight_decay=s.finetune_weight_decay, fused=s.finetune_device == "cuda")
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / max(1, warmup_steps)))
    return optimizer, schedule


def train_step(encoder, tokenizer, batch: list[dict], passages: dict[str, str], near: dict[str, set[str]],
               optimizer, schedule, s: Settings) -> float:
    """One update: the batch's questions against their answers and hard negatives."""
    encoder.train()  # dropout on, as in bge-m3's own training
    answers = [pair["chunk_id"] for pair in batch]
    passage_chunks = answers + [pair["negative"] for pair in batch if pair.get("negative")]
    q = encode(encoder, tokenizer, [pair["question"] for pair in batch], s.finetune_max_length, s.finetune_device)
    p = encode(encoder, tokenizer, [passages[c] for c in passage_chunks], s.finetune_max_length, s.finetune_device)
    loss = contrastive_loss(q, p, not_negatives(answers, passage_chunks, near), s.finetune_temperature)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([w for w in encoder.parameters() if w.requires_grad], 1.0)
    optimizer.step()
    schedule.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item()


def batches(pairs: list[dict], size: int, seed: int) -> list[list[dict]]:
    """The pairs shuffled (same seed = same order), cut into batches; the last one may be smaller."""
    order = pairs[:]
    random.Random(seed).shuffle(order)
    return [order[i:i + size] for i in range(0, len(order), size)]


def gpu_memory(device: str) -> dict:
    """Peak memory PyTorch reserved, and what the whole GPU uses now (every process, from the driver), GiB."""
    if device != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "gpu_used_gib": round((total - free) / 2**30, 2), "gpu_total_gib": round(total / 2**30, 2)}


def snapshot(encoder) -> dict[str, torch.Tensor]:
    """A CPU copy of the trained weights (to restore the base model or keep the best epoch)."""
    return {name: w.detach().cpu().clone() for name, w in encoder.named_parameters() if w.requires_grad}


def restore(encoder, weights: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, w in encoder.named_parameters():
            if name in weights:
                w.copy_(weights[name])


def check_against_index(passage_vectors: torch.Tensor, passage_ids: list[str], s: Settings) -> dict:
    """Our encoding of each passage vs the vector stored in Qdrant at ingestion (FlagEmbedding, fp16):
    the same model read the same way must give the same vector (cosine about 1)."""
    stored = {c.payload["chunk_id"]: c.vector[DENSE] for c in
              all_chunks(QdrantClient(url=s.qdrant_url, timeout=30), s.qdrant_collection, dense=True)}
    cosines = (passage_vectors * torch.tensor([stored[c] for c in passage_ids])).sum(dim=1)
    result = {"passages": len(passage_ids), "min": round(cosines.min().item(), 5),
              "mean": round(cosines.mean().item(), 5)}
    if result["min"] < 0.99:
        raise SystemExit(f"our encoding differs from the index (cosine min {result['min']}): pooling or text differ")
    return result


def run_train(s: Settings) -> int:
    start = time.perf_counter()
    torch.manual_seed(s.finetune_seed)
    train, dev, passages = load_pairs(s.finetune_dir / "pairs.jsonl")
    model = load_model(s)
    encoder, tokenizer = model[0].auto_model, model.tokenizer

    # Base model: check the encoding, find nearly identical passages, mine the hard negatives, score dev.
    ids = sorted(passages)
    vectors = encode_all(encoder, tokenizer, [passages[c] for c in ids], s)
    index_check = check_against_index(vectors, ids, s)
    near = near_passages(vectors, ids, s.finetune_near_passage_min)
    train_ids = sorted({pair["chunk_id"] for pair in train})  # negatives come from training chunks only
    train_vectors = vectors[[ids.index(c) for c in train_ids]]
    question_vectors = encode_all(encoder, tokenizer, [pair["question"] for pair in train], s)
    negatives = mine_hard_negatives(question_vectors, train_vectors, train_ids, [p["chunk_id"] for p in train],
                                    near, s.finetune_negative_margin)
    for pair, negative in zip(train, negatives):
        pair["negative"] = negative
    dev_questions = encode_all(encoder, tokenizer, [pair["question"] for pair in dev], s)
    base = rank_metrics(dev_questions, vectors, ids, dev)
    mining = {"near_pairs": sum(len(v) - 1 for v in near.values()) // 2,
              "with_negative": sum(n is not None for n in negatives), "questions": len(train)}
    print(f"index check: cosine min {index_check['min']}, mean {index_check['mean']}; very close passage "
          f"pairs: {mining['near_pairs']}; hard negatives: {mining['with_negative']}/{len(train)}", flush=True)
    print(f"base model, dev: MRR {base['all']['mrr']:.3f}, R@1 {base['all']['r1']:.3f}, R@5 {base['all']['r5']:.3f}")

    trained = freeze(encoder, s.finetune_frozen_layers)
    if s.finetune_gradient_checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_weights = snapshot(encoder)
    steps_per_epoch = len(batches(train, s.finetune_batch_size, 0))
    warmup = round(s.finetune_warmup_share * steps_per_epoch * s.finetune_max_epochs)
    rows = [{"learning_rate": None, "epoch": 0, "dev": base}]
    best = {"mrr": base["all"]["mrr"], "learning_rate": None, "epoch": 0, "weights": None}

    for learning_rate in s.finetune_learning_rates:
        restore(encoder, base_weights)  # every learning rate starts from the base model
        torch.manual_seed(s.finetune_seed)
        optimizer, schedule = make_optimizer(encoder, s, learning_rate, warmup)
        if s.finetune_device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, s.finetune_max_epochs + 1):
            began = time.perf_counter()
            losses = []
            for number, batch in enumerate(batches(train, s.finetune_batch_size, s.finetune_seed + epoch), start=1):
                losses.append(round(train_step(encoder, tokenizer, batch, passages, near, optimizer, schedule, s), 4))
                if number % 5 == 0 or number == steps_per_epoch:
                    print(f"  lr {learning_rate:g} epoch {epoch} step {number}/{steps_per_epoch}: "
                          f"loss {sum(losses[-5:]) / len(losses[-5:]):.4f}", flush=True)
            seconds = time.perf_counter() - began
            result = rank_metrics(encode_all(encoder, tokenizer, [p["question"] for p in dev], s),
                                  encode_all(encoder, tokenizer, [passages[c] for c in ids], s), ids, dev)
            row = {"learning_rate": learning_rate, "epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4),
                   "step_losses": losses, "train_seconds": round(seconds, 1), "dev": result, **gpu_memory(s.finetune_device)}
            rows.append(row)
            print(f"lr {learning_rate:g} epoch {epoch}: train loss {row['train_loss']:.4f}, dev MRR "
                  f"{result['all']['mrr']:.3f} (same {result['same']['mrr']:.3f}, cross {result['cross']['mrr']:.3f}), "
                  f"R@1 {result['all']['r1']:.3f}, {seconds:.0f} s", flush=True)
            if result["all"]["mrr"] > best["mrr"]:  # strictly better: on a tie the earlier setting stays
                best = {"mrr": result["all"]["mrr"], "learning_rate": learning_rate, "epoch": epoch,
                        "weights": snapshot(encoder)}
        del optimizer, schedule
        if s.finetune_device == "cuda":
            torch.cuda.empty_cache()

    s.finetune_dir.mkdir(parents=True, exist_ok=True)
    with open(s.finetune_dir / "training.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    if best["weights"] is None:
        print("no epoch beat the base model on the dev set: nothing saved")
    else:
        restore(encoder, best["weights"])
        if s.finetune_gradient_checkpointing:
            encoder.gradient_checkpointing_disable()
        model.save(str(s.finetune_model_dir))
    minutes = (time.perf_counter() - start) / 60
    summary = training_summary(rows, best, s, trained, index_check, mining, len(train), len(dev), minutes)
    (s.finetune_dir / "training_summary.md").write_text(summary, encoding="utf-8", newline="\n")
    print(f"\nchosen: learning rate {best['learning_rate']}, epoch {best['epoch']} (dev MRR {best['mrr']:.3f}). "
          f"Model: {s.finetune_model_dir if best['weights'] is not None else 'not saved'}. {minutes:.1f} min. "
          f"Written: {s.finetune_dir / 'training.jsonl'}, {s.finetune_dir / 'training_summary.md'}")
    return 0


def training_summary(rows: list[dict], best: dict, s: Settings, trained: int, index_check: dict, mining: dict,
                     n_train: int, n_dev: int, minutes: float) -> str:
    lines = [
        "# Fine-tuning the dense embedder (Phase 6, step 2)", "",
        f"Run by `uv run python -m app.finetune train` on {date.today().isoformat()}: {n_train} training pairs, "
        f"{n_dev} dev pairs (eval/finetune/pairs.jsonl), {minutes:.1f} min.", "",
        "## Settings", "",
        f"- Model {s.embed_model}: token embeddings and the lowest {s.finetune_frozen_layers} of 24 layers frozen, "
        f"{trained / 1e6:.0f}M weights trained; bf16 autocast, gradient checkpointing "
        f"{'on' if s.finetune_gradient_checkpointing else 'off'}.",
        f"- Batch {s.finetune_batch_size} questions, each with its passage and one hard negative; passages up to "
        f"{s.finetune_max_length} tokens; temperature {s.finetune_temperature}; AdamW, weight decay "
        f"{s.finetune_weight_decay}, warm-up {s.finetune_warmup_share:.0%} of the steps then constant.",
        f"- Our encoding of the {index_check['passages']} passages vs their vectors in the index: cosine min "
        f"{index_check['min']}, mean {index_check['mean']}.",
        f"- Very close passages (dense cosine >= {s.finetune_near_passage_min}): {mining['near_pairs']} pairs, "
        f"never negatives of each other. Hard negatives found for {mining['with_negative']} of "
        f"{mining['questions']} questions (margin {s.finetune_negative_margin}).", "",
        "## Dev set after each epoch", "",
        f"Rank of the chunk each dev question was written from, among the {index_check['passages']} passages "
        "of pairs.jsonl (strict: no other chunk counts).", "",
        "| learning rate | epoch | train loss | dev MRR | R@1 | R@5 | R@10 | MRR same language | MRR cross-lingual |"
        " seconds | peak GiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        d = row["dev"]
        chosen = row["learning_rate"] == best["learning_rate"] and row["epoch"] == best["epoch"]
        cells = ["base model" if row["epoch"] == 0 else f"{row['learning_rate']:g}", str(row["epoch"]),
                 f"{row['train_loss']:.4f}" if "train_loss" in row else "-",
                 f"{d['all']['mrr']:.3f}", f"{d['all']['r1']:.3f}", f"{d['all']['r5']:.3f}", f"{d['all']['r10']:.3f}",
                 f"{d['same']['mrr']:.3f}", f"{d['cross']['mrr']:.3f}",
                 str(row.get("train_seconds", "-")), str(row.get("peak_reserved_gib", "-"))]
        lines.append("| " + " | ".join(f"**{c}**" if chosen else c for c in cells) + " |")
    lines += ["", f"Chosen (highest dev MRR; on a tie the earlier setting): learning rate {best['learning_rate']}, "
                  f"epoch {best['epoch']}." + (f" Saved to {s.finetune_model_dir.name}/ (not in git)."
                                               if best["weights"] is not None else " Nothing saved."), "",
              "## Loss per step", ""]
    for row in rows[1:]:
        lines.append(f"- lr {row['learning_rate']:g}, epoch {row['epoch']}: " + ", ".join(
            f"{loss:.3f}" for loss in row["step_losses"]))
    return "\n".join(lines) + "\n"


# --- Memory measurement -----------------------------------------------------------------------------

def run_measure(s: Settings, frozen_list: list[int], batch_size: int, checkpointing: bool, steps: int,
                max_step_seconds: float) -> int:
    """A few real training steps per number of frozen layers, on the LONGEST passages (the worst batch),
    with as many hard negatives as questions. Reports PyTorch's peak and the whole GPU's use. On Windows
    a GPU that is too full pages to RAM instead of failing: a step slower than max_step_seconds stops
    that setting ("paging")."""
    if s.finetune_device != "cuda":
        raise SystemExit("measure needs finetune_device = cuda")
    train, _, passages = load_pairs(s.finetune_dir / "pairs.jsonl")
    model = load_model(s)
    encoder, tokenizer = model[0].auto_model, model.tokenizer
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {total / 2**30:.2f} GiB, used before training by every process: {(total - free) / 2**30:.2f} GiB "
          f"(our model weights included: {sum(w.numel() for w in encoder.parameters()) * 4 / 2**30:.2f} GiB)",
          flush=True)
    longest = sorted(passages, key=lambda c: len(tokenizer(passages[c])["input_ids"]), reverse=True)
    batch = [{"question": pair["question"], "chunk_id": chunk, "negative": negative} for pair, chunk, negative in
             zip(train, longest[:batch_size], longest[batch_size:2 * batch_size])]
    near = {c: {c} for c in passages}
    if checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    results = []
    for frozen in sorted(frozen_list, reverse=True):  # least memory first
        trained = freeze(encoder, frozen)  # the steps change the weights: no matter for memory and time
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        optimizer, schedule = make_optimizer(encoder, s, 1e-5, 1)
        try:
            times = []
            for _ in range(steps):
                began = time.perf_counter()
                train_step(encoder, tokenizer, batch, passages, near, optimizer, schedule, s)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - began)
                if times[-1] > max_step_seconds:
                    break
            result = {"frozen": frozen, "trained_m": round(trained / 1e6), **gpu_memory("cuda"),
                      "seconds_per_step": round(sum(times[1:]) / max(1, len(times) - 1), 2)}
            if times[-1] > max_step_seconds:
                result = {**result, "paging": True, "seconds_per_step": round(times[-1], 1)}
        except torch.OutOfMemoryError:
            result = {"frozen": frozen, "trained_m": round(trained / 1e6), "out_of_memory": True}
        results.append(result)
        print(result, flush=True)
        del optimizer, schedule
        encoder.zero_grad(set_to_none=True)
    lines = [f"# GPU memory of one training step ({date.today().isoformat()})", "",
             f"`uv run python -m app.finetune measure`: batch {batch_size} questions + {2 * batch_size} passages "
             f"(the {2 * batch_size} longest, up to {s.finetune_max_length} tokens), gradient checkpointing "
             f"{'on' if checkpointing else 'off'}, {steps} steps each (time: mean without the first). GPU "
             f"{total / 2**30:.2f} GiB; used by every process after loading the model: {(total - free) / 2**30:.2f} GiB.",
             "", "| frozen layers | trained weights | peak reserved by PyTorch (GiB) | GPU used, all processes (GiB) | "
             "seconds per step |", "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['frozen']} | {r['trained_m']}M | " + (
            "out of memory | - | - |" if r.get("out_of_memory") else
            f"{r['peak_reserved_gib']} | {r['gpu_used_gib']} | {r['seconds_per_step']}"
            + (" (paging: stopped)" if r.get("paging") else "") + " |"))
    name = f"memory_b{batch_size}{'' if checkpointing else '_nockpt'}.md"
    (s.finetune_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Written: {s.finetune_dir / name}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Fine-tune the dense part of bge-m3 (Phase 6, step 2).")
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("measure", help="GPU memory of a training step per number of frozen layers")
    measure.add_argument("--frozen", type=int, nargs="+", default=[18, 12, 6, 0], help="frozen layer counts to try")
    measure.add_argument("--batch-size", type=int, help="questions per step (default: finetune_batch_size)")
    measure.add_argument("--no-checkpointing", action="store_true", help="store activations instead of recomputing")
    measure.add_argument("--steps", type=int, default=4, help="training steps per setting")
    measure.add_argument("--max-step-seconds", type=float, default=30,
                         help="a slower step means the GPU pages to RAM: stop that setting")
    commands.add_parser("train", help="the dev-set grid, then the best model -> finetune_model_dir")
    args = parser.parse_args()
    s = get_settings()
    if args.command == "measure":
        return run_measure(s, args.frozen, args.batch_size or s.finetune_batch_size, not args.no_checkpointing,
                           args.steps, args.max_step_seconds)
    return run_train(s)


if __name__ == "__main__":
    sys.exit(main())
