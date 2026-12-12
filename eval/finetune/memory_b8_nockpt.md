# GPU memory of one training step (2026-12-12)

`uv run python -m app.finetune measure`: batch 8 questions + 16 passages (the 16 longest, up to 512 tokens), gradient checkpointing off, 3 steps each (time: mean without the first). GPU 7.93 GiB; used by every process after loading the model: 3.20 GiB.

| frozen layers | trained weights | peak reserved by PyTorch (GiB) | GPU used, all processes (GiB) | seconds per step |
|---|---|---|---|---|
| 12 | 151M | 7.96 | 7.93 | 6.73 |
