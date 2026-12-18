# Training

Trains Multi-Task DiT and SmolVLA policies on datasets exported by [`adapter`](../src/adapter/). Trained models run with [`inference`](../src/inference/).

## Recipes (`training/run.py`)

```bash
# Offline training (from scratch, or fine-tune with --set init_from=... --set extra.dataset=...)
training/run.py start training/offline.yaml RUN --set dataset=OWNER/NAME --set revision=COMMIT
training/run.py start training/offline.yaml RUN --smoke
training/run.py finish RUN

# Live continual-correction training
scripts/live_train
```

| File | Contents |
|---|---|
| `offline.yaml` | offline training defaults (from scratch or fine-tuning) |
| `live.yaml` | live continual-correction training defaults |
| `live/DESIGN.md` | modular live-training architecture plan |
| `server.yaml` (gitignored, template `../server.example.yaml`) | machine/GPU training paths |
| `history/RUN/meta.json` | immutable run record per training run |
