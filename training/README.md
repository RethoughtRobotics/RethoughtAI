# Training

Trains Multi-Task DiT and SmolVLA policies on datasets exported by [`adapter`](../src/adapter/). Trained models run with [`inference`](../src/inference/).

## Recipes (`training/run.py`)

```bash
training/run.py start training/base.yaml RUN [--set train.vision_encoder=dinov3 ...]   # from scratch
training/run.py start training/update.yaml RUN [--set extra.weight=4 ...]              # from a model, plus extra data
training/run.py start ... --smoke      # 20 steps on server.yaml's smoke block; nothing pushed, no record
training/run.py finish RUN             # copy the finished record into git
```

| File | Contents |
|---|---|
| `base.yaml`, `update.yaml`, `round.yaml`, `fast.yaml` | recipe defaults |
| `live/defaults.yaml`, `live/DESIGN.md` | live continual-correction training defaults and design plan |
| `server.yaml` (gitignored, template `../server.example.yaml`) | `training` block: where runs go |
| `history/RUN/meta.json` | run record: resolved recipe, `train.py` command, code and dataset versions, final loss, models |
