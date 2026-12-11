"""Push each stable and decayed model as the training log reports it saved; checks size against the local file.

python push_models.py TRAIN_LOG STATUS_FILE COUNT
"""

import os
import re
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

log, status, count = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
api = HfApi()
saved = re.compile(r'successfully saved to (/root/outputs/(\S+?)/(decayed/)?checkpoints/(\d+)/pretrained_model)')
done = set()
while len(done) < count:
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
