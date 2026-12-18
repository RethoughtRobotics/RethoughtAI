"""Command-line argument parser for policy training."""

import argparse

from lerobot.policies.multi_task_dit.vision_encoders import VISION_RECIPES

from adapter.pose6d import RELATIVE

from .train_helpers import image_shape
from .wrapped_dataset import ACTIONS


def parse_args():
    p = argparse.ArgumentParser(description='Train ACT or SmolVLA on CupToContainer')
    p.add_argument('--policy_type', choices=['smolvla', 'multi_task_dit'], required=True)
    p.add_argument('--dataset_repo_id', default=None, help='e.g. <user>/<dataset> (optional with --live_dir)')
    p.add_argument(
        '--dataset_dir', default=None, help='Local dataset root; defaults to the HF cache (downloads if missing)'
    )
    p.add_argument('--video_backend', choices=['torchcodec', 'pyav'], default='torchcodec')
    p.add_argument(
        '--compile',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='torch.compile the policy (default; --no-compile to turn off): 1.65x the steps/s of a DINOv3 '
        'DiT on an H200 (4.3 against 2.6), the first steps slower while it compiles',
    )
    p.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--grad_clip', type=float, default=10.0, help='Max gradient norm')
    p.add_argument(
        '--cameras',
        nargs='+',
        default=None,
        help='Camera keys to train on (default: all), e.g. observation.images.left',
    )
    p.add_argument(
        '--chunk_size',
        type=int,
        default=None,
        help='Action chunk length in steps at 25 fps (default: act 100, smolvla 50)',
    )
    p.add_argument('--output_dir', required=True)
    p.add_argument('--steps', type=int, default=100_000)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--save_freq', type=int, default=10_000)
    p.add_argument('--log_freq', type=int, default=200)
    p.add_argument(
        '--val_freq', type=int, default=2000, help='Log loss on the held-out episodes every N steps (0 disables)'
    )
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--hub_repo_id', type=str, default=None)
    p.add_argument(
        '--ckpt_repo_id',
        default=None,
        help='Hub model repo every checkpoint (and decay branch) is pushed to, whole, as it is saved '
        '(default: ACCOUNT/<output dir name>_ckpt)',
    )
    p.add_argument(
        '--no_ckpt_push', action='store_true', help='Keep checkpoints only in --output_dir: smoke runs, never real ones'
    )
    p.add_argument('--wandb_project', type=str, default=None)
    p.add_argument('--wandb_entity', type=str, default=None)
    p.add_argument('--wandb_name', type=str, default=None, help='W&B run name (default: the output directory)')
    p.add_argument(
        '--warmup_steps',
        type=int,
        default=None,
        help="Learning-rate warmup steps (default: the policy config's, the checkpoint's with --init_from; "
        'none when --init_from is a training checkpoint, whose run continues)',
    )
    p.add_argument('--wandb_group', type=str, default=None, help='W&B group, to show related runs together')
    p.add_argument('--wandb_tags', type=str, nargs='*', default=None, help='W&B tags')
    p.add_argument(
        '--probe_frames',
        type=int,
        default=0,
        help='Training frames per data source scored every --val_freq steps (0: off)',
    )
    p.add_argument(
        '--val_episodes',
        type=int,
        nargs='*',
        default=[],
        help='Episodes held out for validation loss (default: none, every episode trains)',
    )
    p.add_argument(
        '--seed',
        type=int,
        default=42,
        help="Seed of the weights' init, the sampling order and the noise; a run's replicates differ only here",
    )
    p.add_argument(
        '--train_episodes',
        type=int,
        default=None,
        help='Train on only the first N non-validation episodes (default: all of them)',
    )
    p.add_argument(
        '--vision_encoder',
        choices=sorted(VISION_RECIPES),
        default=None,
        help="Multi-Task DiT vision recipe from vision_encoders.VISION_RECIPES (default: the config's, clip)",
    )
    p.add_argument(
        '--live_stats',
        default=None,
        help="--live_dir, fresh: normalize by this stats.json (an earlier session's LIVE/stats.json), not the first episode",
    )
    p.add_argument(
        '--profile_dir',
        default=None,
        help='--live_dir: write a torch.profiler trace (Perfetto) of --profile_steps steps, 200 steps in, to this folder',
    )
    p.add_argument('--profile_steps', type=int, default=100, help='--profile_dir: training steps traced')
    p.add_argument(
        '--live_load',
        default=None,
        help="--live_dir, fresh: continue a model the window switch saved (an earlier run's LIVE/saved/NAME), with "
        'its normalization given by --live_stats; the folder is copied, not moved',
    )
    p.add_argument(
        '--live_min_episodes',
        type=int,
        default=1,
        help='--live_dir: wait until at least this many episodes have arrived before training starts',
    )
    p.add_argument(
        '--live_nonstop',
        action='store_true',
        help='--live_dir: never wait; when caught up, another pass over every frame, a model every --save_freq steps',
    )
    p.add_argument(
        '--live_dir',
        default=None,
        help='Train while episodes arrive in LIVE_DIR/episodes, saving models to LIVE_DIR/models (live_rounds)',
    )
    p.add_argument(
        '--vision_model',
        default=None,
        help='Hugging Face backbone within the recipe, e.g. facebook/dinov3-vits16plus-pretrain-lvd1689m',
    )
    p.add_argument(
        '--image_size',
        type=image_shape,
        default=None,
        help='Shape cameras are fitted and padded to: SIDE for a square, or HxW, e.g. 144x224 for 16:10 and 16:9 '
        "cameras at 224 wide, each a multiple of the 16 px patch (recipe's: 224)",
    )
    p.add_argument('--n_obs_steps', type=int, default=None, help='Multi-Task DiT observation steps (default 2)')
    p.add_argument('--n_action_steps', type=int, default=None, help='Steps of each plan executed (DiT default 24)')
    p.add_argument(
        '--vision_lr_multiplier',
        type=float,
        default=None,
        help="Override the recipe's vision encoder lr, as a fraction of --lr (clip 0.1, dinov3 1.0)",
    )
    p.add_argument(
        '--augment',
        choices=['none', 'abc'],
        default='none',
        help="abc: ABC-DiT's colour jitter on every camera during training",
    )
    p.add_argument(
        '--augment_geometric',
        nargs='*',
        default=[],
        help='With --augment abc: cameras also rotated +-5 degrees and cropped to 95%% (ABC: the scene camera); all: every',
    )
    p.add_argument('--weight_decay', type=float, default=None, help='AdamW weight decay (ABC-DiT: 0.01)')
    p.add_argument('--adam_betas', type=float, nargs=2, default=None, help='AdamW betas (ABC-DiT: 0.9 0.95)')
    p.add_argument(
        '--vision_cross_attention',
        action='store_true',
        help='Multi-Task DiT: cross-attend from the actions to every vision encoder token',
    )
    p.add_argument(
        '--vision_token_layer',
        type=int,
        default=-1,
        help='Vision encoder hidden layer of those tokens: -1 last, -2 penultimate',
    )
    p.add_argument(
        '--vision_query_tokens',
        type=int,
        default=0,
        help='With --vision_cross_attention: N learned query tokens summarize each camera (ABC-DiT: 12); 0 passes '
        'every token',
    )
    p.add_argument(
        '--init_from',
        default=None,
        help='The model to update: its config and stats are kept. A training checkpoint '
        '(OUTPUT/checkpoints/NNNNNN) continues that run (optimizer state, no warmup, --lr); a '
        'pretrained_model folder or Hub model starts a fresh optimizer with a warmup',
    )
    p.add_argument(
        '--lr',
        type=float,
        default=None,
        help="Peak learning rate (default: the policy preset's)",
    )
    p.add_argument(
        '--schedule',
        choices=['preset', 'wsd'],
        default='preset',
        help="preset: the policy's own (DiT: cosine over --steps); wsd: warmup then constant, with --decay_at branches",
    )
    p.add_argument(
        '--decay_at',
        type=int,
        nargs='*',
        default=[],
        help='With --schedule wsd: steps from which a --decay_steps linear decay to zero is branched off '
        'and saved under OUTPUT/decayed/checkpoints/STEP+DECAY_STEPS; the stable run goes on',
    )
    p.add_argument('--decay_steps', type=int, default=500, help='Length of each --decay_at branch')
    p.add_argument(
        '--decay_from',
        nargs='*',
        default=[],
        help='Instead of training: from each of these saved checkpoints (OUTPUT/checkpoints/NNNNNN, '
        'with optimizer.pt), run only its decay branch (--decay_frac or --decay_steps, '
        '--decay_shape), saved under --output_dir/decayed. The data and policy flags must match '
        'the run that saved them.',
    )
    p.add_argument(
        '--decay_shape',
        choices=['linear', '1-sqrt'],
        default='linear',
        help='Shape of each --decay_at branch: 1-sqrt beats linear (Hagele et al. 2024)',
    )
    p.add_argument(
        '--decay_frac',
        type=float,
        default=None,
        help='Instead of --decay_steps: each branch this fraction of its start step long',
    )
    p.add_argument(
        '--corrections_repo_id',
        default=None,
        help='Correction episodes recorded on the robot, trained beside the dataset',
    )
    p.add_argument('--corrections_dir', default=None, help='Local root of the corrections dataset')
    p.add_argument(
        '--corrections_skip_before',
        type=float,
        default=0.0,
        help="Seconds of the policy's own frames before each intervention left out of training (needs an "
        "'intervention' column; 0: off)",
    )
    p.add_argument(
        '--corrections_interventions_only',
        action='store_true',
        help='HG-DAgger: sample the correction episodes at the frames a person drove, and count the loss '
        "only on the chunk steps a person drove (needs an 'intervention' column)",
    )
    p.add_argument(
        '--corrections_share',
        type=float,
        default=None,
        help="The correction frames' share of each pass, in (0, 1); sets their weight (Sirius: 0.5 best)",
    )
    p.add_argument(
        '--replay',
        type=float,
        default=None,
        help='Update rounds: the share of each batch replaying the training set and the earlier correction '
        'episodes; the rest is the new corrections (with --passes)',
    )
    p.add_argument(
        '--passes',
        type=float,
        default=None,
        help='With --replay: passes over the new corrections; sets --steps (and --decay_at, if not given)',
    )
    p.add_argument(
        '--corrections_share_episodes',
        type=int,
        nargs='*',
        default=[],
        help="Correction episodes the share (or weight) applies to, the round's new ones; the others are "
        'replayed once per pass beside the dataset (default: all get it)',
    )
    p.add_argument(
        '--corrections_weight',
        type=float,
        default=1,
        help='How many times each correction frame is sampled per pass over the demonstrations',
    )
    p.add_argument(
        '--actions',
        choices=ACTIONS,
        default=RELATIVE,
        help=f'{RELATIVE}: adapter.pose6d, 6-D rotations and chunks relative to the current pose (every dataset from '
        "now on, any arms); tcp_relative: one arm's 15-D state and 8-D absolute TCP goals, as a 17-D state and 7-D "
        'TCP-relative actions (CupToContainer); raw: state and actions as the dataset stores them',
    )
    p.add_argument(
        '--corrections_val_episodes',
        type=int,
        nargs='*',
        default=[],
        help='Correction episodes held out for validation (default: none, every one trains)',
    )
    args = p.parse_args()
    if not args.dataset_repo_id and not args.live_dir:
        p.error('--dataset_repo_id is required unless --live_dir is set')
    if args.decay_frac is not None and not 0 < args.decay_frac < 1:
        p.error('--decay_frac must be in (0, 1)')
    if args.decay_at and args.schedule != 'wsd':
        p.error('--decay_at needs --schedule wsd')
    if args.corrections_share is not None and not 0 < args.corrections_share < 1:
        p.error('--corrections_share must be in (0, 1)')
    if (args.replay is None) != (args.passes is None):
        p.error('--replay and --passes go together')
    if args.passes is not None and (
        args.corrections_share is not None or not (args.corrections_repo_id or args.live_dir)
    ):
        p.error(
            '--replay/--passes: the new data is --corrections_repo_id or --live_dir; they replace --corrections_share'
        )
    if args.corrections_share_episodes and not args.corrections_repo_id:
        p.error('--corrections_share_episodes needs an extra dataset (--corrections_repo_id)')
    if args.corrections_share is not None and not args.corrections_repo_id:
        p.error('--corrections_share needs an extra dataset (--corrections_repo_id)')
    if args.corrections_interventions_only and not args.corrections_repo_id:
        p.error('--corrections_interventions_only needs an extra dataset (--corrections_repo_id)')
    if args.corrections_interventions_only and args.corrections_skip_before > 0:
        p.error(
            '--corrections_interventions_only already leaves out every policy frame; drop --corrections_skip_before'
        )
    return args
