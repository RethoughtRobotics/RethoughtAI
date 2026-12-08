#!/usr/bin/env python3
"""Start a training run from a recipe (base.yaml, update.yaml) on the server, and keep its record.

    training/run.py start RECIPE RUN [--set key=value ...] [--time HH:MM:SS] [--smoke | --lab] [--gpu N]
    training/run.py finish RUN          copy the finished run's record from the server and commit it

`start` deploys the recipe's rethought_lerobot commit to the server, writes the job there and starts it with
the server's submit command, then commits training/history/RUN/meta.json: the resolved recipe, the exact
train.py command, the code and data versions, the server and its job id. The job adds the result (end time,
exit code, final loss, Hub repos) to its copy of meta.json and uploads that next to every model it pushes, so
a model on the Hub carries its own record. `finish` brings that completed record back into git.

The server is the `training` block of server.yaml (template server.example.yaml); `smoke` in it overrides
where --smoke runs (20 steps, nothing pushed, no record). meta.json names no path, only the server's label.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / 'training' / 'history'
LEROBOT = Path(
    os.environ.get('RETHOUGHT_LEROBOT', ROOT.parent / 'rethought_lerobot')
)  # the fork checkout beside this one
TASK = 'tasks/cup_to_container'


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def server(smoke: bool) -> dict:
    """The `training` block of server.yaml, with its `smoke` overrides for a smoke run."""
    settings = yaml.safe_load((ROOT / 'server.yaml').read_text())
    training = dict(settings['training'])
    training.setdefault('host', settings['host'])
    overrides = training.pop('smoke', None) or {}
    return {**training, **overrides} if smoke else training


def ssh(host: str, command: str, stdin: bytes | None = None) -> str:
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host, command],
        input=stdin,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        sys.exit(f'{host}: {command[:80]}... failed:\n{result.stderr.decode()}')
    return result.stdout.decode().strip()


def apply_set(recipe: dict, assignment: str) -> None:
    """--set a.b=value: value parsed as YAML, dotted keys reach into dicts."""
    key, _, value = assignment.partition('=')
    *parents, leaf = key.split('.')
    node = recipe
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(value)


def flags(train: dict) -> list[str]:
    """train.py flags from the recipe's `train` block (true: bare flag; list: values; false/null: left out)."""
    out = []
    for key, value in train.items():
        if value is None or value is False or value == []:
            continue
        out.append(f'--{key}')
        if value is not True:
            out.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    return out


def job_script(recipe: dict, run: str, root: str, code: str, setup: list[str], smoke: bool) -> tuple[str, str]:
    """The job's bash script, and its train.py command as recorded (paths as $DATA, $LOCAL and $RUN_DIR).

    Datasets are downloaded once into the shared $DATA, then copied to $LOCAL on the node's own disk for the
    run: training reads every video frame many times, and reading them from a cluster's shared filesystem
    left the GPU idle (0.08 steps/s, about 1 TB read for a 1 GB dataset).
    """
    data = f'$DATA/{recipe["dataset"].split("/")[-1]}@{recipe["revision"]}'
    local = [data]
    command = [
        'python',
        'train.py',
        '--dataset_repo_id',
        recipe['dataset'],
        '--dataset_dir',
        data.replace('$DATA', '$LOCAL'),
        '--video_backend',
        'torchcodec',
        '--output_dir',
        '$RUN_DIR/output',
        '--wandb_name',
        run,
        '--ckpt_repo_id',
        f'{recipe["hub_owner"]}/{run}_ckpt',
    ]
    fetch = [(recipe['dataset'], 'dataset', recipe['revision'], data)]
    if 'init_from' in recipe:
        model = f'$DATA/{recipe["init_from"].split("/")[-1]}@{recipe["init_revision"]}'
        fetch.append((recipe['init_from'], 'model', recipe['init_revision'], model))
        command += ['--init_from', model]
    if recipe.get('extra'):
        extra = recipe['extra']
        extra_dir = f'$DATA/{extra["dataset"].split("/")[-1]}@{extra["revision"]}'
        fetch.append((extra['dataset'], 'dataset', extra['revision'], extra_dir))
        local.append(extra_dir)
        command += [
            '--corrections_repo_id',
            extra['dataset'],
            '--corrections_dir',
            extra_dir.replace('$DATA', '$LOCAL'),
            '--corrections_weight',
            str(extra['weight']),
        ]
    train = dict(recipe['train'])
    if smoke:
        train.update(
            steps=20,
            batch_size=8,
            num_workers=4,
            save_freq=20,
            val_freq=20,
            log_freq=5,
            decay_at=[],
            wandb_project=None,
            no_ckpt_push=True,
        )
    command += flags(train)
    owner = recipe['hub_owner']
    downloads = '\n'.join(
        f'python -c "from huggingface_hub import snapshot_download as s; '
        f"s('{repo}', repo_type='{kind}', revision='{rev}', local_dir='{path}')\""
        for repo, kind, rev, path in fetch
    )
    script = f"""#!/bin/bash
# Training job {run}: written by rethought_ai training/run.py; meta.json beside it is its record.
set -uo pipefail
{chr(10).join(setup)}
export RUN_DIR={root}/runs/{run} DATA={root}/data LOCAL="${{TMPDIR:-/tmp}}/rai_train_{run}"
export PYTHONPATH={code}/src PYTHONUNBUFFERED=1
mkdir -p "$DATA"
cd "$RUN_DIR"
set -e
{downloads}
mkdir -p "$LOCAL"
trap 'rm -r -- "$LOCAL"' EXIT  # this run's own copy; the download in $DATA stays
cp -r {' '.join(f'"{d}"' for d in local)} "$LOCAL"/
echo "Datasets copied to the node's disk: $LOCAL ($(du -sh "$LOCAL" | cut -f1), $(df --output=source "$LOCAL" | tail -1))"
set +e
cd {code}/{TASK}
{' '.join(command)} 2>&1 | tee "$RUN_DIR/train.log"
code=${{PIPESTATUS[0]}}
cd "$RUN_DIR"
python - "$code" {owner} {run} {int(smoke)} <<'PY'
{FINISH}
PY
"""
    return script, ' '.join(command)


# Runs at the end of every job: completes meta.json and uploads each final model with it, after a leak check.
FINISH = r"""
import json, os, re, sys
from datetime import datetime, timezone
from pathlib import Path
code, owner, run, smoke = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
meta = json.loads(Path("meta.json").read_text())
log = Path("train.log").read_text(errors="ignore")
losses = re.findall(r"step +\d+/\d+  loss=([0-9.]+)", log)
episodes = re.findall(r"\((\d+) training episodes", log)
if Path("job").exists():  # written by the launcher once the job was submitted
    meta["job"] = Path("job").read_text().strip()
meta.update(finished=datetime.now(timezone.utc).isoformat(timespec="seconds"), exit_code=code,
            final_loss=float(losses[-1]) if losses else None,
            training_episodes=int(episodes[-1]) if episodes else None, models=[])
models = []
if code == 0 and not smoke:
    out = Path("output")
    steps = max(int(p.name) for p in (out / "checkpoints").iterdir() if p.name.isdigit())
    models.append((out / "checkpoints" / f"{steps:06d}" / "pretrained_model", f"{owner}/{run}"))
    for d in sorted((out / "decayed" / "checkpoints").glob("*/pretrained_model")):
        models.append((d, f"{owner}/{run}_d{int(d.parent.name)}"))
    meta["models"] = [repo for _, repo in models]
    meta["checkpoints"] = f"{owner}/{run}_ckpt"
Path("meta.json").write_text(json.dumps(meta, indent=2) + "\n")
# Private: the server's home and training root (literal paths), and server.yaml's PRIVATE_PATTERN (a regex).
paths = [re.escape(p) for p in (os.environ.get("HOME"), os.environ["RUN_DIR"].rsplit("/runs/", 1)[0]) if p]
leak = re.compile("|".join(paths + [p for p in [os.environ.get("PRIVATE_PATTERN")] if p]))
from huggingface_hub import HfApi
api = HfApi()
for folder, repo in models:
    for name, keys in (("train_config.json", ("output_dir", "checkpoint_path")), ("config.json", ("pretrained_path",))):
        if (folder / name).exists():  # where it ran, which the record names instead
            cfg = json.loads((folder / name).read_text())
            cfg.update({k: None for k in keys if k in cfg})
            (folder / name).write_text(json.dumps(cfg, indent=2))
    (folder / "meta.json").write_text(Path("meta.json").read_text())
    leaks = [f.name for f in folder.iterdir() if f.is_file() and f.stat().st_size < 8_000_000
             and leak.search(f.read_bytes().decode("utf-8", "ignore"))]
    if leaks:
        print(f"NOT PUSHED {repo}: private paths in {leaks}")
        continue
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo, commit_message=f"{run}: model and meta.json")
    print("pushed", repo)
print("DONE", run, "exit", code)
sys.exit(code)
"""


def start(args) -> None:
    recipe_path = Path(args.recipe).resolve()
    recipe = yaml.safe_load(recipe_path.read_text())
    for assignment in args.set:
        apply_set(recipe, assignment)
    run = f'smoke_{args.run}' if args.smoke else args.run
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run):
        sys.exit(f'unsafe run name {run!r}')
    if not args.smoke and (HISTORY / run).exists():
        sys.exit(f'{HISTORY / run} exists: a run name is used once')
    lerobot = git(LEROBOT, 'rev-parse', '--verify', f'{recipe["lerobot_commit"]}^{{commit}}')
    if not git(LEROBOT, 'branch', '-r', '--contains', lerobot):
        sys.exit(f'rethought_lerobot {lerobot[:12]} is not pushed: a run must be reproducible from public code')
    srv = server(args.smoke or args.lab)  # --lab: a full run where smoke runs go (the lab machine), recorded as usual
    if args.gpu is not None:
        srv = {**srv, 'setup': [*srv.get('setup', []), f'export CUDA_VISIBLE_DEVICES={int(args.gpu)}']}
    host, root = srv['host'], srv['root']
    code = f'{root}/code/{lerobot[:12]}'
    if ssh(host, f'test -d {code} && echo yes || echo no') == 'no':
        archive = subprocess.run(
            ['git', '-C', str(LEROBOT), 'archive', lerobot, 'src', TASK], check=True, capture_output=True
        ).stdout
        ssh(host, f'mkdir -p {code}.tmp && tar -x -C {code}.tmp && mv {code}.tmp {code}', archive)
    if ssh(host, f'test -e {root}/runs/{run} && echo yes || echo no') == 'yes':
        sys.exit(f'{run} already exists on {host}')
    script, command = job_script(recipe, run, root, code, srv.get('setup', []), args.smoke)
    ai_dirty = bool(git(ROOT, 'status', '--porcelain', '--', str(recipe_path)))
    meta = {
        'run': run,
        'recipe': recipe_path.name,
        'config': recipe,
        'command': command,
        'code': {
            'rethought_lerobot': lerobot,
            'rethought_ai': git(ROOT, 'rev-parse', 'HEAD'),
            'recipe_committed': not ai_dirty,
        },
        'server': srv.get('name', 'server'),
        'submitted': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'wandb': None if args.smoke else {'project': recipe['train'].get('wandb_project'), 'name': run},
    }
    run_dir = f'{root}/runs/{run}'
    ssh(host, f'mkdir -p {run_dir} && cat > {run_dir}/job.sh', script.encode())
    ssh(host, f'cat > {run_dir}/meta.json', json.dumps(meta, indent=2).encode())
    submit = srv.get('submit', 'setsid nohup bash {job} > {log} 2>&1 < /dev/null & echo $!')
    if args.time:
        if '--time=' not in submit:
            sys.exit("--time: the server's submit command has no --time= to replace")
        submit = re.sub(r'--time=\S+', f'--time={args.time}', submit)
    job = ssh(host, f'cd {run_dir} && ' + submit.format(job=f'{run_dir}/job.sh', log=f'{run_dir}/job.log'))
    meta['job'] = job.split()[-1] if job else None
    ssh(host, f'cat > {run_dir}/job', f'{meta["job"]}\n'.encode())  # not meta.json: the job may be writing it
    print(f'started {run} on {meta["server"]}: job {meta["job"]}')
    if args.smoke:
        return
    (HISTORY / run).mkdir(parents=True)
    (HISTORY / run / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    git(ROOT, 'add', str(HISTORY / run / 'meta.json'))
    git(ROOT, 'commit', '-q', '-m', f'training history: start {run}', '--', str(HISTORY / run / 'meta.json'))
    print(f'recorded training/history/{run}/meta.json')


def finish(args) -> None:
    path = HISTORY / args.run / 'meta.json'
    if not path.exists():
        sys.exit(f'no record {path}')
    lab = server(True)
    srv = (
        lab
        if json.loads(path.read_text()).get('server') == lab.get('name') != server(False).get('name')
        else server(False)
    )
    meta = json.loads(ssh(srv['host'], f'cat {srv["root"]}/runs/{args.run}/meta.json'))
    if 'finished' not in meta:
        sys.exit(f'{args.run} has not finished')
    meta.setdefault('job', json.loads(path.read_text()).get('job'))
    path.write_text(json.dumps(meta, indent=2) + '\n')
    git(ROOT, 'commit', '-q', '-m', f'training history: finish {args.run} (exit {meta["exit_code"]})', '--', str(path))
    print(json.dumps({k: meta[k] for k in ('exit_code', 'final_loss', 'training_episodes', 'models')}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('start')
    p.add_argument('recipe')
    p.add_argument('run')
    p.add_argument('--set', action='append', default=[], help='key=value, dotted keys, value as YAML')
    p.add_argument('--smoke', action='store_true', help="20 steps where server.yaml's smoke block says")
    p.add_argument('--lab', action='store_true', help='the whole run where smoke runs go (the lab machine), recorded')
    p.add_argument('--gpu', type=int, help='the GPU index to use there (CUDA_VISIBLE_DEVICES)')
    p.add_argument('--time', help="the job's time limit (HH:MM:SS) in place of the submit command's, for long runs")
    f = sub.add_parser('finish')
    f.add_argument('run')
    args = parser.parse_args()
    start(args) if args.action == 'start' else finish(args)


if __name__ == '__main__':
    main()
