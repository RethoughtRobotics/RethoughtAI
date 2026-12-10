"""Backfill training.json on Hub models trained before the trainer wrote it, from their training logs.

Run on the pod, where the logs are (/workspace/train_*.log): without --upload it lists what it would write. A model's
time runs from its log's `Schedule:` line (training starts) to the save of that checkpoint; logs of stopped or
resumed runs are left out, since they hold only part of the time.
"""

import glob
import json
import re
import sys
from datetime import datetime

from huggingface_hub import HfApi

SKIP = re.compile(r'stopped|died|notoken|nowarmup|restart|r3decay|from5k')  # partial or resumed runs: no whole time
SAVE = re.compile(
    r'^(\S+ \S+?),\d+ .*?(?:successfully saved to|Checkpoint saved \S+) '
    r'/\S+?/outputs/([^/\s]+)/(decayed/)?checkpoints/(\d+)',
    re.M,
)
START = re.compile(r'^(\S+ \S+?),\d+ INFO Schedule:', re.M)


def when(stamp):
    return datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S')


def main():
    api, upload = HfApi(), sys.argv[1:] == ['--upload']
    last = {}  # repo: (log, schedule start, save time, step), the last save of each: the one pushed
    for path in sorted(glob.glob('/workspace/train_*.log')):
        name = path.split('/')[-1]
        if SKIP.search(name):
            continue
        text = open(path, errors='ignore').read()
        start = START.findall(text)
        if not start:
            continue
        for saved, run, decayed, step in SAVE.findall(text):
            last['andnetdeboer/' + run + (f'_d{int(step)}' if decayed else '')] = (name, start[0], saved, int(step))
    for repo, (name, begun, saved, step) in sorted(last.items()):
        if len(repo.split('/')[1]) > 96 or not api.repo_exists(repo):
            print('skip, not on the Hub under this name:', repo[:100])
            continue
        if api.file_exists(repo, 'training.json'):
            print('has', repo)
            continue
        seconds = (when(saved) - when(begun)).total_seconds()
        record = {
            'steps': step,
            'train_seconds': round(seconds, 1),
            'train_minutes': round(seconds / 60, 1),
            'steps_per_second': round(step / seconds, 2),
            'gpu': None,
            'saved': when(saved).isoformat() + '+00:00',
            'source': f'reconstructed from its training log ({name}): schedule start to checkpoint save; GPU not logged',
        }
        print(f'{record["train_minutes"]:6.1f} min {step:6d} steps  {repo}')
        if upload:
            api.upload_file(
                path_or_fileobj=json.dumps(record, indent=2).encode(),
                path_in_repo='training.json',
                repo_id=repo,
                commit_message='training.json: training time, reconstructed from the training log',
            )


if __name__ == '__main__':
    main()
