"""Blend a base checkpoint and its fine-tune in weight space (WiSE-FT, Wortsman et al., CVPR 2022).

    python interpolate.py BASE TUNED ALPHA OUT [--hub_repo_id R]

OUT gets (1 - ALPHA) * BASE + ALPHA * TUNED for every floating-point tensor of model.safetensors, and TUNED's
other files (config, normalization stats, state dims). ALPHA 0 is the base, 1 the fine-tune. Both must share
the normalization stats, as an --init_from warm start does, or the blend would mix two input scalings.
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

WEIGHTS = 'model.safetensors'


def blend(base: dict, tuned: dict, alpha: float) -> dict:
    """(1 - alpha) * base + alpha * tuned for float tensors; other tensors (counters, indices) from tuned."""
    if base.keys() != tuned.keys():
        raise ValueError(f'different tensors: {sorted(base.keys() ^ tuned.keys())[:5]}')
    out = {}
    for k, t in tuned.items():
        if base[k].shape != t.shape:
            raise ValueError(f'{k}: shape {tuple(base[k].shape)} vs {tuple(t.shape)}')
        if t.is_floating_point():
            out[k] = ((1 - alpha) * base[k].float() + alpha * t.float()).to(t.dtype)
        else:
            out[k] = t.clone()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('base', type=Path)
    p.add_argument('tuned', type=Path)
    p.add_argument('alpha', type=float)
    p.add_argument('out', type=Path)
    p.add_argument('--hub_repo_id', default=None, help='Push OUT to this public model repo')
    args = p.parse_args()
    stats = [json.loads((d / 'normalization_stats.json').read_text()) for d in (args.base, args.tuned)]
    if stats[0] != stats[1]:
        raise SystemExit('base and fine-tune have different normalization stats')
    args.out.mkdir(parents=True, exist_ok=False)
    for f in args.tuned.iterdir():
        if f.is_file() and f.name != WEIGHTS:
            shutil.copy2(f, args.out / f.name)
    save_file(blend(load_file(args.base / WEIGHTS), load_file(args.tuned / WEIGHTS), args.alpha), args.out / WEIGHTS)
    print(f'alpha {args.alpha}: {args.out}')
    if args.hub_repo_id:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.hub_repo_id, repo_type='model', private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.out), repo_id=args.hub_repo_id, commit_message=f'WiSE-FT blend, alpha {args.alpha}'
        )
        print('pushed', args.hub_repo_id)


if __name__ == '__main__':
    main()
