"""Score how much each update risks the base's old skills, from weights alone (no rollouts).

    python fisher_score.py FISHER BASE_DIR UPDATE_DIR [UPDATE_DIR ...]

FISHER is train.py --fisher_out at the base on the base's own data; each *_DIR holds a model.safetensors.
Per update, with delta = theta_update - theta_base:

    penalty   sum(F * delta^2) / 2: the quadratic estimate of the rise in the old data's loss (EWC,
              Kirkpatrick et al. 2017). Larger: the update moved weights the old skills depend on.
    distance  |delta|: how far the update moved at all.
    overlap   sum(F * delta^2) / (mean(F) * |delta|^2): the penalty per unit of movement, 1 for an update that
              ignores the Fisher, above 1 when it moves mostly along sensitive directions.

Also per top-level module (vision encoder, transformer, ...), since the vision encoder trains at 0.1x.
"""

import sys
from collections import defaultdict

from safetensors.torch import load_file


def module(name: str) -> str:
    parts = name.split('.')
    return '.'.join(parts[:2]) if parts[0] in ('model', 'policy') else parts[0]


def main() -> None:
    fisher = load_file(sys.argv[1])
    base = load_file(f'{sys.argv[2]}/model.safetensors')
    names = [n for n in fisher if n in base]
    missing = len(fisher) - len(names)
    mean_f = sum(fisher[n].sum().item() for n in names) / sum(fisher[n].numel() for n in names)
    print(
        f'{len(names)} parameter tensors scored{f" ({missing} not in the model file)" if missing else ""}; '
        f'mean Fisher {mean_f:.3e}'
    )
    print(f'{"update":60s} {"penalty":>10s} {"distance":>9s} {"overlap":>8s}')
    for d in sys.argv[3:]:
        new = load_file(f'{d}/model.safetensors')
        pen, dist2, per = 0.0, 0.0, defaultdict(float)
        for n in names:
            delta = new[n].float() - base[n].float()
            p = (fisher[n] * delta**2).sum().item()
            pen += p
            dist2 += (delta**2).sum().item()
            per[module(n)] += p
        overlap = pen / (mean_f * dist2) if dist2 else float('nan')
        print(f'{d.rstrip("/").split("/")[-1][-60:]:60s} {pen / 2:10.3e} {dist2**0.5:9.3f} {overlap:8.2f}')
        for m, p in sorted(per.items(), key=lambda kv: -kv[1])[:4]:
            print(f'    {m:56s} {p / pen if pen else 0:6.1%} of the penalty')


if __name__ == '__main__':
    main()
