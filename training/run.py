#!/usr/bin/env python3
"""Start a training run from a recipe (base.yaml, update.yaml) on the server, and keep its record.

    training/run.py start RECIPE RUN [--set key=value ...] [--time HH:MM:SS] [--smoke] [--on NAME] [--gpu N]
    training/run.py finish RUN          copy the finished run's record from the server and commit it

One setup everywhere. The code is this repo's pushed commit (src/training, the trainer) with the
rethought_lerobot commit its pyproject.toml pins (the policies the server loads), and the environment is this
repo's uv.lock with its `train` group: `start` builds it
once per lock on each server (envs/<lock hash>), and every job checks it is unchanged before training. So a
model trains and serves on the same code and the same libraries, on Quest, the lab machine or a pod.

`start` writes the job on the server and starts it with the server's submit command, then commits
training/history/RUN/meta.json: the resolved recipe, the exact train.py command, the code, environment and
data versions, the server and its job id. The job adds the result (end time, exit code, final loss, Hub repos)
to its copy of meta.json and uploads that next to every model it pushes, so a model on the Hub carries its own
record. `finish` brings that completed record back into git.

The server is the `training` block of server.yaml (template server.example.yaml); a named block inside it
overrides it for --on NAME (e.g. lab), and `smoke` for --smoke (20 steps, nothing pushed, no record).
meta.json names no path, only the server's label.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / 'training' / 'history'
LEROBOT = Path(
    os.environ.get('RETHOUGHT_LEROBOT', ROOT.parent / 'rethought_lerobot')
)  # the fork checkout beside this one
TRAINER = 'src/training'  # this repo's trainer, run as python -m training.train
SHARED = 'src/adapter'  # the pose representation (adapter.pose6d) the trainer and every export share, on PYTHONPATH


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def server(on: str | None = None) -> dict:
    """The `training` block of server.yaml, with the overrides of its block named `on` (e.g. smoke, lab)."""
    settings = yaml.safe_load((ROOT / 'server.yaml').read_text())
    training = dict(settings['training'])
    training.setdefault('host', settings['host'])
    blocks = {k: training.pop(k) for k in [k for k, v in training.items() if isinstance(v, dict)]}
    if on is None:
        return training
    if on not in blocks:
        sys.exit(f"server.yaml's training block has no {on!r} block (it has {sorted(blocks)})")
    return {**training, **blocks[on]}


def lerobot_commit() -> str:
    """The rethought_lerobot commit this repo's pyproject.toml pins: the one code version, served and trained."""
    return tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['uv']['sources']['lerobot']['rev']


def environment(srv: dict) -> str:
    """This repo's committed uv.lock (`train` group) as a virtualenv on the server, built once per lock."""
    files = ['pyproject.toml', 'uv.lock', 'README.md']
    if git(ROOT, 'status', '--porcelain', '--', *files):
        sys.exit('commit pyproject.toml and uv.lock first: a run trains in the committed environment')
    key = hashlib.sha256(b''.join((ROOT / f).read_bytes() for f in files[:2])).hexdigest()[:12]
    env, uv = f'{srv.get("envs", srv["root"] + "/envs")}/{key}', srv.get('uv', 'uv')  # envs: where they persist
    if ssh(srv['host'], f'test -e {env}/.ready && echo yes || echo no') == 'no':
        print(f'building the environment {key} on {srv["host"]} (minutes, once per lock)')
        archive = subprocess.run(['git', '-C', str(ROOT), 'archive', 'HEAD', *files], check=True, capture_output=True)
        ssh(srv['host'], f'rm -rf {env} && mkdir -p {env} && tar -x -C {env}', archive.stdout)
        # The fork's few git-lfs files are not part of the package (the policy server's image installs it without
        # git-lfs): pass them through, so a server whose git config requires git-lfs it lacks can still build.
        no_lfs = ' '.join(
            f'GIT_CONFIG_KEY_{i}=filter.lfs.{k} GIT_CONFIG_VALUE_{i}={v}'
            for i, (k, v) in enumerate([('process', "''"), ('smudge', 'cat'), ('clean', 'cat'), ('required', 'false')])
        )
        build = f'{uv} sync --frozen --no-install-project --no-dev --group train'
        ssh(srv['host'], f'cd {env} && GIT_CONFIG_COUNT=4 {no_lfs} {build} && touch .ready')
    return env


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


def job_script(
    recipe: dict, run: str, root: str, code: str, env: str, uv: str, setup: list[str], smoke: bool
) -> tuple[str, str]:
    """The job's bash script, and its train.py command as recorded (paths as $DATA, $LOCAL and $RUN_DIR).

    Datasets are downloaded once into the shared $DATA, then copied to $LOCAL on the node's own disk for the
    run: training reads every video frame many times, and reading them from a cluster's shared filesystem
    left the GPU idle (0.08 steps/s, about 1 TB read for a 1 GB dataset).
    """
    data = f'$DATA/{recipe["dataset"].split("/")[-1]}@{recipe["revision"]}'
    local = [data]
    command = [
        'python',
        '-m',
        'training.train',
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
        ]
        if 'weight' in extra:  # a fixed sampling weight; a round recipe sets its mix by replay and passes instead
            command += ['--corrections_weight', str(extra['weight'])]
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
# The one environment (rethought_ai uv.lock, train group), built by `start` on the login side and marked .ready.
# The job only uses it: on a cluster, compute nodes can see a different system Python than the login node, and a
# `uv sync` there recreates the shared venv (it needs git for the fork, which compute nodes may lack, and parallel
# jobs then tear it down under each other).
[ -e {env}/.ready ] || {{ echo "environment {env} is not built: run training/run.py start again"; exit 3; }}
export PATH={env}/.venv/bin:$PATH PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH={env}/.venv/lib/python3.12/site-packages/nvidia/npp/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}
python -c "import torch, transformers, lerobot; print('environment:', 'torch', torch.__version__, 'transformers', transformers.__version__)"
export RUN_DIR={root}/runs/{run} DATA={root}/data LOCAL="${{TMPDIR:-/tmp}}/rai_train_{run}"
mkdir -p "$DATA"
cd "$RUN_DIR"
set -e
{downloads}
mkdir -p "$LOCAL"
trap 'rm -r -- "$LOCAL"' EXIT  # this run's own copy; the download in $DATA stays
cp -r {' '.join(f'"{d}"' for d in local)} "$LOCAL"/
echo "Datasets copied to the node's disk: $LOCAL ($(du -sh "$LOCAL" | cut -f1), $(df --output=source "$LOCAL" | tail -1))"
set +e
cd {code}/{TRAINER}
export PYTHONPATH={code}/{SHARED}${{PYTHONPATH:+:$PYTHONPATH}}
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
    if not recipe.get('dataset') or not recipe.get('revision'):
        sys.exit(f'{args.recipe} names no dataset: --set dataset=OWNER/NAME --set revision=COMMIT')
    run = f'smoke_{args.run}' if args.smoke else args.run
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run):
        sys.exit(f'unsafe run name {run!r}')
    if not args.smoke and (HISTORY / run).exists():
        sys.exit(f'{HISTORY / run} exists: a run name is used once')
    if 'lerobot_commit' in recipe:
        sys.exit('remove lerobot_commit from the recipe: pyproject.toml pins the one rethought_lerobot commit')
    lerobot = git(LEROBOT, 'rev-parse', '--verify', f'{lerobot_commit()}^{{commit}}')
    if not git(LEROBOT, 'branch', '-r', '--contains', lerobot):
        sys.exit(f'rethought_lerobot {lerobot[:12]} is not pushed: a run must be reproducible from public code')
    trainer = git(ROOT, 'rev-parse', 'HEAD')
    if not git(ROOT, 'branch', '-r', '--contains', trainer):
        sys.exit(f'rethought_ai {trainer[:12]} is not pushed: a run must be reproducible from public code')
    srv = server('smoke' if args.smoke else args.on)
    if args.gpu is not None:
        srv = {**srv, 'setup': [*srv.get('setup', []), f'export CUDA_VISIBLE_DEVICES={int(args.gpu)}']}
    host, root = srv['host'], srv['root']
    code = f'{root}/code/rai-{trainer[:12]}'
    if ssh(host, f'test -d {code} && echo yes || echo no') == 'no':
        archive = subprocess.run(
            ['git', '-C', str(ROOT), 'archive', trainer, TRAINER, SHARED], check=True, capture_output=True
        )
        ssh(host, f'mkdir -p {code}.tmp && tar -x -C {code}.tmp && mv {code}.tmp {code}', archive.stdout)
    env = environment(srv)
    if ssh(host, f'test -e {root}/runs/{run} && echo yes || echo no') == 'yes':
        sys.exit(f'{run} already exists on {host}')
    script, command = job_script(recipe, run, root, code, env, srv.get('uv', 'uv'), srv.get('setup', []), args.smoke)
    ai_dirty = bool(git(ROOT, 'status', '--porcelain', '--', str(recipe_path)))
    meta = {
        'run': run,
        'recipe': recipe_path.name,
        'config': recipe,
        'command': command,
        'code': {
            'rethought_lerobot': lerobot,
            'rethought_ai': trainer,
            'environment': env.rsplit('/', 1)[-1],  # the uv.lock it trained in (envs/<lock hash>)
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
    # Braced: `cd D && cmd &` backgrounds the whole list in a subshell that keeps ssh's output open, so ssh would
    # wait for the job to end; only the submit command itself may go to the background.
    job = ssh(host, f'cd {run_dir} && {{ ' + submit.format(job=f'{run_dir}/job.sh', log=f'{run_dir}/job.log') + '; }')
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
    named = json.loads(path.read_text()).get('server')
    settings = yaml.safe_load((ROOT / 'server.yaml').read_text())['training']
    on = next((k for k, v in settings.items() if isinstance(v, dict) and v.get('name') == named), None)
    srv = server(on)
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
    p.add_argument('--smoke', action='store_true', help="20 steps where server.yaml's smoke block says, no record")
    p.add_argument('--on', help="a named block of server.yaml's training block (e.g. lab): the whole run there")
    p.add_argument('--gpu', type=int, help='the GPU index to use there (CUDA_VISIBLE_DEVICES)')
    p.add_argument('--time', help="the job's time limit (HH:MM:SS) in place of the submit command's, for long runs")
    f = sub.add_parser('finish')
    f.add_argument('run')
    args = parser.parse_args()
    start(args) if args.action == 'start' else finish(args)


if __name__ == '__main__':
    main()
