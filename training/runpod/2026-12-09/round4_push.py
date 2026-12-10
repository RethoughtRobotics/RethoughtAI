import os
import time
from pathlib import Path

from huggingface_hub import HfApi

api, W = HfApi(), Path('/workspace')
R = 'multitaskdit_SweepCubesKin151_wristaug_r4corr16_replay90_6000_s0'
todo = [('decayed/checkpoints/006600/pretrained_model', R + '_d6600'), ('checkpoints/006000/pretrained_model', R)]
while todo:
    log = (W / 'train_round4.log').read_text(errors='ignore') if (W / 'train_round4.log').exists() else ''
    status = (W / 'round4.log').read_text() if (W / 'round4.log').exists() else ''
    for sub, repo in list(todo):
        if f'successfully saved to {W}/outputs/{R}/{sub}' in log:
            p = W / 'outputs' / R / sub
            api.create_repo('andnetdeboer/' + repo, private=False, exist_ok=True)
            api.upload_folder(folder_path=str(p), repo_id='andnetdeboer/' + repo)
            size = [
                s.size
                for s in api.model_info('andnetdeboer/' + repo, files_metadata=True).siblings
                if s.rfilename == 'model.safetensors'
            ][0]
            print(time.strftime('%H:%M'), 'PUSHED', repo, size, os.path.getsize(p / 'model.safetensors'), flush=True)
            todo.remove((sub, repo))
    if 'ROUND4 exit' in status and 'ROUND4 exit 0' not in status:
        print('RUN FAILED', flush=True)
        break
    if 'ROUND4 exit 0' in status and todo:
        time.sleep(60)
        continue
    time.sleep(30)
print('PUSH_DONE', flush=True)
