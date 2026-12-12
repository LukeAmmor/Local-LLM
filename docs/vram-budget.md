# VRAM budget: fitting three models in 8 GB

Measured in Phase 0 with `scripts/measure_vram.py`; raw data in
`eval/results/phase0_vram.json`.

**Setup:** RTX 5060 8 GB (8151 MiB) on Windows 11, Ollama 0.40.16 (CUDA backend),
qwen3:8b (Q4_K_M), bge-m3 and bge-reranker-v2-m3 in fp16.
**Test question:** the reranker scores 30 passages of about 450 tokens; the LLM
reads 5 of them (about 2,400 prompt tokens) and writes 239 tokens.

## What each component takes on the GPU

| Component | Memory | How we know |
|---|---|---|
| qwen3:8b weights | 4,644 MiB (+334 MiB kept in RAM) | Ollama log |
| LLM KV cache, 4k context | 576 MiB (fp16) / 306 MiB (q8_0) | Ollama log; 144 KiB per token in fp16 |
| LLM KV cache, 8k context | 1,152 MiB (fp16) / 612 MiB (q8_0) | Ollama log |
| LLM compute buffer | about 110 MiB | Ollama log |
| bge-m3 embedder | about 1,255 MiB (peak about 1.5 GB while ingesting a batch of 16) | nvidia-smi |
| bge-reranker-v2-m3 | about 1,630 MiB after scoring 30 passages | nvidia-smi |
| CUDA context of our Python process | about 160 MiB | difference between runs |
| Windows + desktop | 510 to 830 MiB with apps closed, 1.0 to 2.0 GB with apps open | nvidia-smi |

Everything on the GPU at 4k context needs about 9.3 GB with apps open, about
8.7 GB with apps closed. The card has 8.0 GB, and in practice about 7.5 GB is
usable before Windows starts paging (see lesson 1).

## Which configurations work

Time per question = embed the question + rerank 30 passages + generate the answer.

| Embedder | Reranker | Context | Apps open | Apps closed | Apps closed + q8_0 KV cache |
|---|---|---|---|---|---|
| GPU | GPU | 8k | paging, 23.0 s | paging, 19.7 s | paging, 22.6 s |
| GPU | GPU | 4k | paging, 20.1 s | OK, 6.2 s | partial paging, 8.6 s |
| CPU | GPU | 8k | paging, 22.8 s | partial paging, 7.3 s | paging, 18.9 s |
| **CPU** | **GPU** | **4k** | **OK, 6.9 s** | **OK, 5.8 s** | **OK, 5.1 s** |
| CPU | CPU | 8k | LLM alone, 60 s (rerank on CPU: 54 s) | 57 s | 55 s |

Speeds of the chosen configuration (CPU / GPU / 4k): generation 59 to 70 tokens/s,
prompt reading 2,500 to 2,950 tokens/s, 500 to 650 MiB of VRAM still free.
When paging, prompt reading drops to about 300 tokens/s (9 times slower) and
generation to about 25 tokens/s.

## Lessons

1. **Windows does not fail when VRAM is over-full: it pages.** The driver moves
   GPU memory to normal RAM. Everything still works, and Ollama still reports
   "100% GPU" and "37/37 layers on GPU", but it is 3 to 9 times slower. The
   only reliable symptom is speed, so the script compares speeds.
2. **Ollama cannot see our models' memory.** At every load the Ollama log says
   "7031 MiB free", even when the reranker already holds about 1.8 GB. So
   Ollama never moves layers to the CPU by itself here: we must budget the
   memory ourselves, through the settings.
3. **The limit is sharp.** Runs that peaked above about 7.6 GB paged, and runs
   that left 500 MiB or more free did not. Everything on the GPU at 4k is right
   at the edge: it passed in one run and partly paged in another.
4. **The reranker needs the GPU:** 0.7 to 1.0 s for 30 passages on the GPU,
   50 to 54 s on the CPU (8-core Ryzen 7 5700X).
5. **The embedder does not need the GPU at question time.** One question takes
   0.25 to 0.35 s on the CPU. Ingestion is different: on the CPU it takes about
   1.8 s per chunk, versus about 0.05 s on the GPU. So ingestion runs on the GPU,
   in its own process, while the LLM is unloaded.
6. **The q8_0 KV cache stores the LLM's attention cache in 8 bits instead of 16.**
   It saves 270 MiB at 4k and 540 MiB at 8k, and generation is about 6% slower
   (66 versus 70 tokens/s). That is not enough to make 8k fit next to the
   reranker: the 4.6 GB of LLM weights dominate.
7. **A model can be slow for some questions only (found on 2026-12-12).** The
   reranker scored its 30 passages in one batch. Sometimes a question took
   12.8 s in the reranker instead of 0.7 s, always the same questions, until
   the API was restarted. See the next section.

## The slow reranker: cause and fix (step 7.4)

**Cause.** At startup the reranker scores one short pair, then the LLM loads
and fills the card. The memory to score 30 long passages is only asked for
later, by the first questions. For some orders of questions PyTorch reserved
one more block (1,874 MiB instead of 1,666). There was no room left, so Windows
placed it in normal RAM, and every later batch that used that block ran over
the PCIe bus. The order "procurement asks, then HR asks the same question", our
access-control demo, triggered it every time.

**How it was found.** Same question, same 12.8 s at every repeat: not random
paging. Windows' counter "GPU Process Memory, Shared Usage" showed 310 MB of
the process in RAM, 78 MB on a healthy start. nvidia-smi showed nothing: it
still reported about 600 MiB free.

**Fix.** Smaller batches (`rerank_batch_size`). Each line is two fresh starts,
18 questions each, in the order that triggers the problem:

| Batch | PyTorch memory reserved | Slow questions (> 3 s) | Median rerank time |
|---|---|---|---|
| 32 (before) | 1,874 MiB | 8 of 36 | 0.65 s |
| 16 | 1,464 MiB | 0 of 36 | 0.47 s |
| **8 (now)** | **1,310 MiB** | **0 of 36** | **0.38 s** |
| 4 | 1,182 MiB | 0 of 36 | 0.35 s |

Smaller batches are also faster: passages are sorted by length, so a small
batch has less padding, and FlagEmbedding runs its first batch twice (once to
test that it fits).

**Same ranking?** On the 77 test questions, batch 8 against batch 32: MRR 0.932
and Recall@5 1.000 for both, the answer at the same rank for 53 of 53 questions,
the same 5 passages for 76 of 77 (on hw-08 the 5th and 6th passages, 0.5897 and
0.5895, swap). The results of docs/evaluation.md were measured with batch 32.

**Room left**, `measure_vram.py`, desktop apps mostly closed, no recorder:

| | GPU in use | Free | Prompt reading |
|---|---|---|---|
| Batch of 30 (as in Phase 0) | 7,536 MiB | 615 MiB | 3,049 tokens/s |
| Batch 8 | 7,048 MiB | 1,103 MiB | 3,039 tokens/s |

The first line started with 166 MiB more in use by the desktop, so about
320 MiB of the difference comes from the batch size.

With another program holding and using 300 MiB (a stand-in for a screen
recorder), the slowest answer step stayed at 2.6 s with batch 8 and rose to
3.6 s with batch 16: the reason for choosing 8.

## With the screen recorder running

The demo video is recorded with the NVIDIA App (NVENC, the GPU's own video
encoder; 1080p, 30 FPS, Instant Replay off). Measured on 2026-12-12 while it
recorded, with the app's configuration (embedder CPU, reranker GPU batch 8,
context 4096):

| | Desktop before our models | Peak | Free | Prompt reading | Writing | Rerank 30 | Whole question |
|---|---|---|---|---|---|---|---|
| No recording | 436 MiB | 7,048 MiB | 1,103 MiB | 3,039 tokens/s | 68.2 tokens/s | 0.44 s | 4.44 s |
| **NVIDIA App recording** | **1,090 MiB** | **7,593 MiB** | **558 MiB** | **3,013 tokens/s** | **67.0 tokens/s** | **0.44 s** | **4.49 s** |

Recording costs about 1% in speed and nothing is paged. The desktop used
654 MiB more in that run (the recorder and any other open window together: the
script reads the whole GPU). 558 MiB stay free, close to the limit of
lesson 3, so no other GPU program should be opened while filming. In
`eval/results/phase0_vram.json` the two runs have the labels
`demo-no-recording` and `obs-recording`.

## Chosen configuration

| Where | Embedder | Reranker | LLM |
|---|---|---|---|
| Questions (backend) | CPU | GPU, fp16, batch 8 | qwen3:8b on GPU, context 4096 |
| Ingestion (CLI) | GPU, fp16 | not used | unloaded |

- Ollama settings: `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`.
  This leaves 270 MiB of extra room for the screen recorder during the demo.
- A 4k context is enough for the default: about 250 tokens of instructions,
  5 passages of about 450 tokens, the question, and an answer of up to about
  700 tokens, about 3.3k tokens in total.
- Experiments that need a longer context (800-token chunks) will run retrieval
  and generation as separate steps, so that the LLM has the GPU to itself. The
  LLM alone at 8k leaves 1.5 GB free.
