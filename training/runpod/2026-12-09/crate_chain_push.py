"""Push the rule chain's stable and decayed models (3 rounds) as each is saved; checks size against the local file."""

import os
import re
import time
from pathlib import Path

from huggingface_hub import HfApi

api, log, status = HfApi(), Path('/workspace/train_crate_chain.log'), Path('/workspace/crate_chain.log')
saved = re.compile(r'successfully saved to (/root/outputs/(\S+?)/(decayed/)?checkpoints/(\d+)/pretrained_model)')
done = set()
while len(done) < 6:
    for path, run, decayed, step in saved.findall(log.read_text(errors='ignore') if log.exists() else ''):
        repo = 'andnetdeboer/' + run + (f'_d{int(step)}' if decayed else '')
        if repo in done:
            continue
        api.create_repo(repo, private=False, exist_ok=True)
        api.upload_folder(folder_path=path, repo_id=repo)
        size = [
            s.size for s in api.model_info(repo, files_metadata=True).siblings if s.rfilename == 'model.safetensors'
        ][0]
        print(
            time.strftime('%H:%M'), 'PUSHED', repo, size, os.path.getsize(Path(path) / 'model.safetensors'), flush=True
        )
        done.add(repo)
    if 'exit' in (status.read_text() if status.exists() else '') and 'exit 0' not in status.read_text():
        print('RUN FAILED', flush=True)
        break
    time.sleep(30)
print('PUSH_DONE', flush=True)
