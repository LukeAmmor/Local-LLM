# GPU memory of one training step (2026-12-12)

`uv run python -m app.finetune measure`: batch 16 questions + 32 passages (the 32 longest, up to 512 tokens), gradient checkpointing on, 3 steps each (time: mean without the first). GPU 7.93 GiB; used by every process after loading the model: 3.20 GiB.

| frozen layers | trained weights | peak reserved by PyTorch (GiB) | GPU used, all processes (GiB) | seconds per step |
|---|---|---|---|---|
| 18 | 76M | 5.42 | 6.86 | 1.53 |
| 12 | 151M | 6.13 | 7.45 | 1.6 |
| 6 | 227M | 6.82 | 7.93 | 1.72 |
