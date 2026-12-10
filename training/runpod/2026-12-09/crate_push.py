"""Push each crate run's decayed model and trunk to the Hub as they are saved; checks size against the local file."""

import os
import time
from pathlib import Path

from huggingface_hub import HfApi

api, W, O = HfApi(), Path('/workspace'), Path('/root/outputs')  # noqa: E741  (as run on the pod)
runs = {
    'B': ('multitaskdit_MoveCrate_r1corr19_replay75_5500_s0', 5500),
    'A': ('multitaskdit_MoveCrate_r1corr19_replay90_13900_s0', 13900),
}
todo = [
    (f'train_crate_{k}.log', R, sub, repo)
    for k, (R, s) in runs.items()
    for sub, repo in (
        (f'decayed/checkpoints/{int(s * 1.1):06d}/pretrained_model', f'{R}_d{int(s * 1.1)}'),
        (f'checkpoints/{s:06d}/pretrained_model', R),
    )
]
while todo:
    status = (W / 'crate.log').read_text() if (W / 'crate.log').exists() else ''
    for log, R, sub, repo in list(todo):
        text = (W / log).read_text(errors='ignore') if (W / log).exists() else ''
        if f'successfully saved to {O}/{R}/{sub}' in text:
            p = O / R / sub
            api.create_repo('andnetdeboer/' + repo, private=False, exist_ok=True)
            api.upload_folder(folder_path=str(p), repo_id='andnetdeboer/' + repo)
            size = [
                s.size
                for s in api.model_info('andnetdeboer/' + repo, files_metadata=True).siblings
                if s.rfilename == 'model.safetensors'
            ][0]
            print(time.strftime('%H:%M'), 'PUSHED', repo, size, os.path.getsize(p / 'model.safetensors'), flush=True)
            todo.remove((log, R, sub, repo))
    if 'exit 1' in status or 'exit 2' in status:
        print('RUN FAILED', status, flush=True)
        break
    time.sleep(30)
print('PUSH_DONE', flush=True)
