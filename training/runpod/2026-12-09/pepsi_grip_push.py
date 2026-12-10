import os
import time
from pathlib import Path

from huggingface_hub import HfApi

api, W = HfApi(), Path('/workspace')
R = 'multitaskdit_Move_The_Pepsi_Box_gripper_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0'
todo = [
    ('decayed/checkpoints/011000/pretrained_model', R + '_d11000'),
    ('decayed/checkpoints/033000/pretrained_model', R + '_d33000'),
    ('checkpoints/030000/pretrained_model', R),
]
while todo:
    log = (W / 'train_pepsi.log').read_text(errors='ignore') if (W / 'train_pepsi.log').exists() else ''
    status = (W / 'pepsi.log').read_text() if (W / 'pepsi.log').exists() else ''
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
    if 'PEPSI exit' in status and 'PEPSI exit 0' not in status:
        print('RUN FAILED', flush=True)
        break
    if 'PEPSI exit 0' in status and todo:
        time.sleep(60)
        continue
    time.sleep(30)
print('PUSH_DONE', flush=True)
