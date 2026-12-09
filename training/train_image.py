"""The training image's pretrained weights (Dockerfile.train): `fetch` downloads them at build time, `verify` loads each
one with no network and fails the build if any is missing.

Weights: the fork's VISION_RECIPES encoders (DINOv3, CLIP), CLIP again as every Multi-Task DiT's text encoder and
tokenizer, ResNet18 for Diffusion Policy, SmolVLM2 for SmolVLA.
"""

import os
import sys

DINOV3 = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
CLIP = 'openai/clip-vit-base-patch16'
SMOLVLM = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'


def fetch():
    import torchvision
    from huggingface_hub import snapshot_download

    patterns = ['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja']
    for repo in (DINOV3, SMOLVLM):
        snapshot_download(repo, allow_patterns=patterns)
    snapshot_download(CLIP, allow_patterns=[*patterns, 'pytorch_model.bin'])  # CLIP's weights are only a .bin
    torchvision.models.resnet18(weights='IMAGENET1K_V1')


def verify():
    os.environ['HF_HUB_OFFLINE'] = '1'
    import lerobot
    import torch
    import torchvision
    import transformers
    from transformers import AutoModel, AutoTokenizer, CLIPTextModel, CLIPVisionModel

    AutoModel.from_pretrained(DINOV3)
    CLIPVisionModel.from_pretrained(CLIP)
    CLIPTextModel.from_pretrained(CLIP)
    AutoTokenizer.from_pretrained(CLIP)
    AutoModel.from_pretrained(SMOLVLM)
    torchvision.models.resnet18(weights='IMAGENET1K_V1')
    # train.py loads a checkpoint's config through draccus' argparse, which fails on some Python versions
    import draccus
    from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig

    draccus.parse(MultiTaskDiTConfig, args=[])
    print('python', sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)
    print('lerobot', lerobot.__file__)


if __name__ == '__main__':
    {'fetch': fetch, 'verify': verify}[sys.argv[1]]()
