# GPU memory of one training step (2026-12-12)

`uv run python -m app.finetune measure`: batch 8 questions + 16 passages (the 16 longest, up to 512 tokens), gradient checkpointing on, 3 steps each (time: mean without the first). GPU 7.93 GiB; used by every process after loading the model: 3.20 GiB.

| frozen layers | trained weights | peak reserved by PyTorch (GiB) | GPU used, all processes (GiB) | seconds per step |
|---|---|---|---|---|
| 18 | 76M | 4.16 | 5.27 | 0.81 |
| 12 | 151M | 4.83 | 5.94 | 0.86 |
| 6 | 227M | 5.55 | 6.92 | 0.93 |
| 0 | 302M | 6.22 | 7.47 | 0.96 |
