"""Train a Multi-Task DiT or SmolVLA policy on a LeRobot dataset (single-arm or bimanual).

Supports training from scratch, WSD decay branches, continual-correction update rounds
(`--init_from` + `--corrections_repo_id` with `--replay` / `--passes`), and live training.
"""

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.multi_task_dit.vision_encoders import VISION_RECIPES, pixel_stats
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.random_utils import set_seed

from .augment import ABCAugment
from .ckpt_sync import CheckpointSync
from .compute_stats import compute_stats
from .live_rounds import _reset_video_decoder_cache, live_rounds
from .replay_sampler import ReplaySampler
from .train_cli import parse_args
from .train_helpers import (
    DEFAULT_CHUNK_SIZE,
    FPS,
    STATS_CACHE,
    CorrectionFrames,
    FitFrames,
    FullChunks,
    MixedSampler,
    _json_stats_to_tensors,
    build_optimizer,
    build_policy_config,
    evaluate,
    frames_before_interventions,
    image_shape,
    intervention_mask,
    load_optimizer_state,
    load_or_compute_stats,
    resize_frames,
    save_ckpt,
    share_weight,
    split_by_episode,
    training_record,
)
from .warmstart import (
    DecayBranch,
    continue_optimizer,
    is_training_checkpoint,
    load_stable_checkpoint,
    wsd_lambda,
)
from .wrapped_dataset import ACTIONS, CupToContainerDataset, split_episodes

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
logger = logging.getLogger(__name__)

__all__ = [
    'ACTIONS',
    'CorrectionFrames',
    'FitFrames',
    'FullChunks',
    'MixedSampler',
    'STATS_CACHE',
    '_json_stats_to_tensors',
    '_reset_video_decoder_cache',
    'build_optimizer',
    'build_policy_config',
    'evaluate',
    'frames_before_interventions',
    'image_shape',
    'intervention_mask',
    'live_rounds',
    'load_optimizer_state',
    'load_or_compute_stats',
    'main',
    'parse_args',
    'resize_frames',
    'save_ckpt',
    'share_weight',
    'split_by_episode',
    'train',
    'training_record',
]


def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── episode split ─────────────────────────────────────────────────────────
    if args.live_dir and not args.dataset_repo_id:
        live = Path(args.live_dir)
        live_eps = live / 'episodes'
        live_eps.mkdir(parents=True, exist_ok=True)
        logger.info(f'live: waiting for first episode in {live_eps} to infer dataset shapes')
        first = None
        while first is None:
            tmp = live / 'status.json.tmp'
            tmp.write_text(
                json.dumps(
                    dict(
                        phase='waiting',
                        step=0,
                        models=0,
                        owed=0,
                        episodes=[],
                        min_episodes=max(1, args.live_min_episodes),
                        loss=None,
                        updated=time.time(),
                        lr=args.lr or 0.0,
                    )
                )
            )
            tmp.replace(live / 'status.json')
            ready = [d for d in sorted(live_eps.iterdir()) if (d / 'done.json').exists()]
            if ready:
                first = ready[0]
            else:
                time.sleep(2)
        args.dataset_repo_id = f'live/{first.name}'
        args.dataset_dir = str(first)
        logger.info(f'live: using {first.name} as template dataset')

    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else None
    total_episodes = LeRobotDatasetMetadata(args.dataset_repo_id, root=dataset_dir).total_episodes
    try:
        train_episodes, val_episodes = split_episodes(total_episodes, args.val_episodes, args.train_episodes)
    except ValueError as e:
        raise SystemExit(f'{args.dataset_repo_id}: {e}') from None
    logger.info(
        f'{args.dataset_repo_id}: {total_episodes} episodes, {len(train_episodes)} train, '
        f'validation {val_episodes or "none"}'
    )

    # ── stats ─────────────────────────────────────────────────────────────────
    if args.init_from and (
        args.vision_encoder or args.vision_model or args.image_size or args.n_obs_steps or args.n_action_steps
    ):
        raise SystemExit("--init_from keeps the checkpoint's encoder, image size, observation and action steps")
    # An update from a training checkpoint (checkpoints/NNNNNN, with its optimizer) continues that run: its weights and
    # Adam state, no warmup by default, at --lr (a step up from the base's rate, say). A bare model folder or Hub model
    # has no optimizer state, so the update starts a fresh optimizer with a warmup instead.
    continue_from = Path(args.init_from) if args.init_from and is_training_checkpoint(args.init_from) else None
    if continue_from is not None:
        if args.schedule != 'wsd':
            raise SystemExit(f'--init_from {continue_from} continues a run: it needs --schedule wsd')
        args.init_from = str(continue_from / 'pretrained_model')
        logger.info(f'Continuing the run of {continue_from}: its weights and optimizer state')
    if args.init_from:
        # The checkpoint's own config and stats: new stats would shift what its inputs mean.
        from lerobot.configs.policies import PreTrainedConfig

        policy_cfg = PreTrainedConfig.from_pretrained(args.init_from)
        if policy_cfg.type != args.policy_type:
            raise SystemExit(f'--init_from is a {policy_cfg.type} checkpoint, not {args.policy_type}')
        policy_cfg.pretrained_path = Path(args.init_from)
        with open(Path(args.init_from) / 'normalization_stats.json') as f:
            stats_json = json.load(f)
        action_offsets = list(policy_cfg.action_delta_indices)
    else:
        chunk_size = args.chunk_size or DEFAULT_CHUNK_SIZE[args.policy_type]
        policy_cfg = build_policy_config(args.policy_type, chunk_size)
        if args.vision_query_tokens and not args.vision_cross_attention:
            raise SystemExit('--vision_query_tokens summarizes the tokens of --vision_cross_attention: add it')
        if args.vision_cross_attention:
            if args.policy_type != 'multi_task_dit':
                raise SystemExit('--vision_cross_attention: Multi-Task DiT only')
            policy_cfg.vision_cross_attention = True
            policy_cfg.vision_token_layer = args.vision_token_layer
            policy_cfg.vision_query_tokens = args.vision_query_tokens
        if args.vision_encoder:
            if args.policy_type != 'multi_task_dit':
                raise SystemExit('--vision_encoder: Multi-Task DiT only')
            VISION_RECIPES[args.vision_encoder].apply(policy_cfg)
            logger.info(f'Vision encoder: {args.vision_encoder} {VISION_RECIPES[args.vision_encoder]}')
        if args.vision_model or args.image_size:
            if not getattr(policy_cfg, 'image_resize_pad', False):
                raise SystemExit('--vision_model, --image_size: a padded recipe (--vision_encoder dinov3)')
            if args.vision_model:  # another size of the recipe's backbone family, e.g. DINOv3 ViT-S+/16
                policy_cfg.vision_encoder_name = args.vision_model
            if args.image_size:
                policy_cfg.image_resize_shape = args.image_size
            logger.info(f'Vision: {policy_cfg.vision_encoder_name} at {policy_cfg.image_resize_shape}')
        if args.n_obs_steps:
            if args.policy_type != 'multi_task_dit':
                raise SystemExit('--n_obs_steps: Multi-Task DiT only')
            policy_cfg.n_obs_steps = args.n_obs_steps
        if args.n_action_steps:  # the steps of each plan the robot executes before the next (the config's default)
            policy_cfg.n_action_steps = args.n_action_steps
        action_offsets = list(policy_cfg.action_delta_indices)
        # TCP-relative action stats depend on the horizon (later steps drift further from the
        # current pose) and on where the window starts, so the cache is keyed by both.
        start_tag = f'_start{action_offsets[0]}' if action_offsets[0] != 0 else ''
        # The cache is keyed by the training episodes too: stats from another split must not be reused.
        split_tag = hashlib.sha1(','.join(map(str, train_episodes)).encode()).hexdigest()[:8]
        actions_tag = '' if args.actions == 'tcp_relative' else f'_{args.actions}'
        stats_path = (
            STATS_CACHE / f'stats_{args.dataset_repo_id.split("/")[-1]}_chunk{chunk_size}{start_tag}'
            f'_ep{len(train_episodes)}-{split_tag}{actions_tag}.json'
        )
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_json = load_or_compute_stats(
            stats_path,
            args.dataset_repo_id,
            dataset_dir,
            args.video_backend,
            chunk_size,
            action_offsets[0],
            train_episodes,
            args.actions,
        )
    if args.init_from:
        actions_file = Path(args.init_from) / 'actions.json'
        trained = json.loads(actions_file.read_text())['actions'] if actions_file.exists() else 'tcp_relative'
        if trained != args.actions:
            raise SystemExit(f'--actions {args.actions}: {args.init_from} was trained on {trained} actions')
    if args.vision_encoder and VISION_RECIPES[args.vision_encoder].pretraining_stats:
        # Normalize images as the encoder was pretrained (ABC-DiT), not by this dataset's colours. The stats
        # are saved with every checkpoint, so inference normalizes the same way.
        mean, std = pixel_stats(policy_cfg.vision_encoder_type)
        stats_json = dict(stats_json)
        for key in [k for k in stats_json if k.startswith('observation.images.')]:
            stats_json[key] = {**stats_json[key], 'mean': [[[m]] for m in mean], 'std': [[[s]] for s in std]}
        logger.info(f'Image normalization: {policy_cfg.vision_encoder_type} pretraining stats {mean} {std}')
    tensor_stats = _json_stats_to_tensors(stats_json, device)

    # ── dataset ───────────────────────────────────────────────────────────────
    logger.info(
        f'Loading {args.dataset_repo_id} (root={dataset_dir}) '
        f'({len(train_episodes)} training episodes: {train_episodes[:5]}...)'
    )
    delta_timestamps = {'action': [k / FPS for k in action_offsets]}
    if policy_cfg.n_obs_steps > 1 or policy_cfg.type == 'multi_task_dit':
        # Observation history (e.g. DiT: frames t-1 and t) for the state and every kept camera. The DiT expects
        # the time axis even at one step, so it always gets the window.
        ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=dataset_dir)
        obs_keys = ['observation.state'] + (args.cameras or list(ds_meta.camera_keys))
        for key in obs_keys:
            delta_timestamps[key] = [k / FPS for k in policy_cfg.observation_delta_indices]
    base_train = LeRobotDataset(
        repo_id=args.dataset_repo_id,
        root=dataset_dir,
        delta_timestamps=delta_timestamps,
        episodes=train_episodes,
        video_backend=args.video_backend,
        # Ship uint8 frames from DataLoader workers (4x less IPC than float32); converted on GPU below.
        return_uint8=True,
    )
    train_dataset = CupToContainerDataset(base_train, stats_json, cameras=args.cameras, actions=args.actions)
    logger.info(f'Cameras: {train_dataset.meta.camera_keys}')
    logger.info(f'Training frames: {len(train_dataset)}')

    corrections = None
    if args.corrections_repo_id:
        corr_meta = LeRobotDatasetMetadata(args.corrections_repo_id, root=args.corrections_dir)
        try:
            corr_train_episodes, corr_val_episodes = split_episodes(
                corr_meta.total_episodes, args.corrections_val_episodes
            )
        except ValueError as e:
            raise SystemExit(f'{args.corrections_repo_id}: {e}') from None
        image_shapes = {k: tuple(train_dataset.meta.features[k]['shape'][:2]) for k in train_dataset.meta.camera_keys}
        # From the metadata: decoding a frame here would leave video decoders in this process that the
        # forked DataLoader workers inherit and corrupt each other through.
        extra = set(corr_meta.features) - set(base_train.meta.features)

        corr_timestamps = delta_timestamps
        if args.corrections_interventions_only:  # who drove each chunk step, for the loss mask
            corr_timestamps = {**delta_timestamps, 'intervention': delta_timestamps['action']}

        def correction_set(episodes, repo_id=args.corrections_repo_id, root=args.corrections_dir):
            base = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                delta_timestamps=corr_timestamps,
                episodes=episodes,
                video_backend=args.video_backend,
                return_uint8=True,
            )
            frames = CorrectionFrames(
                CupToContainerDataset(base, stats_json, cameras=args.cameras, actions=args.actions),
                image_shapes,
                extra,
                human_steps=args.corrections_interventions_only,
            )
            return base, frames

        corr_base, corr_frames = correction_set(corr_train_episodes)
        corrections = (corr_base, corr_train_episodes)
        logger.info(
            f'Correction frames: {len(corr_frames)} (episodes {corr_train_episodes}, '
            f'sampled {args.corrections_weight}x), validation episodes {corr_val_episodes}'
        )
        demo_frames = FullChunks(train_dataset) if args.corrections_interventions_only else train_dataset
        train_set = torch.utils.data.ConcatDataset([demo_frames, corr_frames])
    else:
        train_set = train_dataset
    if getattr(policy_cfg, 'image_resize_pad', False) and policy_cfg.image_resize_shape:
        train_set = FitFrames(train_set, train_dataset.meta.camera_keys, policy_cfg.image_resize_shape)
        logger.info(f'Frames fitted to {policy_cfg.image_resize_shape} in the DataLoader workers')
    augment = None
    if args.augment == 'abc':
        cameras = list(train_dataset.meta.camera_keys)
        augment = ABCAugment(
            cameras, geometric=cameras if args.augment_geometric == ['all'] else args.augment_geometric
        )
        logger.info(
            f'Augmentation (on the GPU, per batch): ABC colour jitter on {augment.cameras}, rotation and '
            f'crop on {sorted(augment.geometric) or "none"}'
        )

    # ── policy ────────────────────────────────────────────────────────────────
    logger.info(f'Creating {args.policy_type} policy')
    if args.corrections_interventions_only:
        if not hasattr(policy_cfg, 'do_mask_loss_for_padding'):
            raise SystemExit(f'--corrections_interventions_only: {args.policy_type} has no loss mask')
        policy_cfg.do_mask_loss_for_padding = True  # the human chunk steps (CorrectionFrames, FullChunks)
    policy = make_policy(cfg=policy_cfg, ds_meta=train_dataset.meta)
    policy = policy.to(device)

    n_learn = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in policy.parameters())
    logger.info(f'Params: {n_learn:,} learnable / {n_total:,} total')

    # ── preprocessor (normalization + device transfer) ────────────────────────
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        dataset_stats=tensor_stats,
    )

    # ── sampler & dataloader ──────────────────────────────────────────────────
    ep_meta = base_train.meta.episodes
    sampler = EpisodeAwareSampler(
        ep_meta['dataset_from_index'],
        ep_meta['dataset_to_index'],
        episode_indices_to_use=train_episodes,
        drop_n_last_frames=getattr(policy_cfg, 'drop_n_last_frames', 0),
        shuffle=True,
        seed=args.seed,
        # Episode-filtered datasets are indexed relatively (0..len-1), not by absolute frame index.
        absolute_to_relative_idx=base_train.absolute_to_relative_idx,
    )
    if corrections is not None:
        corr_base, corr_train_episodes = corrections
        corr_sampler = EpisodeAwareSampler(
            corr_base.meta.episodes['dataset_from_index'],
            corr_base.meta.episodes['dataset_to_index'],
            episode_indices_to_use=corr_train_episodes,
            drop_n_last_frames=getattr(policy_cfg, 'drop_n_last_frames', 0),
            absolute_to_relative_idx=corr_base.absolute_to_relative_idx,
        )
        corr_indices = list(corr_sampler.indices)
        if args.corrections_interventions_only:
            held = intervention_mask(corr_base.hf_dataset.with_format('numpy')['intervention'])
            corr_indices = [i for i in corr_indices if held[i]]
            logger.info(
                f'Correction frames sampled: the {len(corr_indices)} intervention frames of '
                f'{len(corr_sampler.indices)}, the loss on the chunk steps a person drove'
            )
        elif args.corrections_skip_before > 0:
            columns = corr_base.hf_dataset.with_format('numpy')
            n_before = round(args.corrections_skip_before * corr_base.meta.fps)
            skip = frames_before_interventions(columns['intervention'], columns['episode_index'], n_before)
            corr_indices = [i for i in corr_indices if not skip[i]]
            logger.info(
                f'Correction frames sampled: {len(corr_indices)} of {len(corr_sampler.indices)}, leaving '
                f"out the policy's {int(skip.sum())} frames in the {args.corrections_skip_before} s before "
                f'each intervention ({int(np.asarray(columns["intervention"]).sum())} intervention frames)'
            )
        base_indices = list(sampler.indices)
        if args.corrections_share_episodes:
            # A correction round: the earlier correction episodes are replayed as the demonstrations are (once per
            # pass); only the new ones get the share.
            episode_of = corr_base.hf_dataset.with_format('numpy')['episode_index']
            corr_indices, replayed = split_by_episode(corr_indices, episode_of, args.corrections_share_episodes)
            base_indices += [len(train_dataset) + i for i in replayed]
            logger.info(
                f'Correction episodes {args.corrections_share_episodes}: {len(corr_indices)} frames get the '
                f"share; the other episodes' {len(replayed)} frames are replayed once per pass"
            )
        weight = args.corrections_weight
        if args.corrections_share is not None:
            weight = share_weight(args.corrections_share, len(base_indices), len(corr_indices))
            logger.info(
                f'Correction share {args.corrections_share}: each correction frame sampled {weight:.2f}x '
                f'per pass ({len(corr_indices)} beside {len(base_indices)} replayed frames)'
            )
        new = [len(train_dataset) + i for i in corr_indices]
        if args.passes is not None:
            g = torch.Generator().manual_seed(args.seed)
            sampler = ReplaySampler(new, base_indices, args.replay, args.passes, args.batch_size, generator=g)
            args.steps = sampler.steps
            args.decay_at = args.decay_at or ([args.steps] if args.schedule == 'wsd' else [])
            logger.info(
                f'Replay {args.replay:.0%}: {sampler.per_batch} of each {args.batch_size} frames new, '
                f'{sampler.passes:.1f} passes over {len(new)} new frames, {args.steps} steps '
                f'({len(base_indices)} replayed frames)'
            )
        else:
            sampler = MixedSampler(base_indices, new, weight, seed=args.seed)
    # ── optimizer ─────────────────────────────────────────────────────────────
    if args.warmup_steps is not None:
        if not hasattr(policy.config, 'scheduler_warmup_steps'):
            raise SystemExit(f'--warmup_steps: {args.policy_type} has no scheduler_warmup_steps')
        policy.config.scheduler_warmup_steps = args.warmup_steps
        logger.info(f'Learning-rate warmup: {args.warmup_steps} steps')
    for flag, field, value in (
        ('--vision_lr_multiplier', 'vision_encoder_lr_multiplier', args.vision_lr_multiplier),
        ('--weight_decay', 'optimizer_weight_decay', args.weight_decay),
        ('--adam_betas', 'optimizer_betas', tuple(args.adam_betas) if args.adam_betas else None),
    ):
        if value is None:
            continue
        if not hasattr(policy.config, field):
            raise SystemExit(f'{flag}: {args.policy_type} has no {field}')
        setattr(policy.config, field, value)
        logger.info(f'{field}: {value}')
    if args.lr is not None:
        if not hasattr(policy.config, 'optimizer_lr'):
            raise SystemExit(f'--lr: {args.policy_type} has no optimizer_lr')
        policy.config.optimizer_lr = args.lr
        logger.info(f'Peak learning rate: {args.lr}')
    optimizer, scheduler = build_optimizer(args.policy_type, policy, args.steps)
    if continue_from is not None:
        continue_optimizer(optimizer, continue_from, device)
    if args.schedule == 'wsd':
        warmup = args.warmup_steps if args.warmup_steps is not None else 0
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, wsd_lambda(warmup))
        branch = f'{args.decay_frac:.0%} of their step' if args.decay_frac else f'{args.decay_steps} steps'
        branch += f', {args.decay_shape}'
        logger.info(f'Schedule: warmup {warmup} steps, then constant; decay branches of {branch} at {args.decay_at}')

    collate_fn = lerobot_collate_fn if train_dataset.meta.has_language_columns else None
    dataloader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        drop_last=True,
        collate_fn=collate_fn,
        worker_init_fn=_reset_video_decoder_cache if args.num_workers > 0 else None,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )

    val_dataloader = None
    if args.val_freq > 0 and not val_episodes:
        logger.info('No validation episodes (--val_episodes): training on every episode, no validation loss')
    if args.val_freq > 0 and val_episodes:
        base_val = LeRobotDataset(
            repo_id=args.dataset_repo_id,
            root=dataset_dir,
            delta_timestamps=delta_timestamps,
            episodes=val_episodes,
            video_backend=args.video_backend,
            return_uint8=True,
        )
        val_dataset = CupToContainerDataset(base_val, stats_json, cameras=args.cameras, actions=args.actions)
        logger.info(f'Validation frames: {len(val_dataset)} (episodes {val_episodes})')
        val_workers = min(4, args.num_workers)
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=device.type == 'cuda',
            drop_last=False,
            collate_fn=collate_fn,
            worker_init_fn=_reset_video_decoder_cache if val_workers > 0 else None,
            persistent_workers=val_workers > 0,
        )
    corr_val_dataloader = None
    if args.val_freq > 0 and corrections is not None and corr_val_episodes:
        _, corr_val = correction_set(corr_val_episodes)
        logger.info(f'Correction validation frames: {len(corr_val)} (episodes {corr_val_episodes})')
        corr_val_dataloader = torch.utils.data.DataLoader(
            corr_val,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(4, args.num_workers),
            pin_memory=device.type == 'cuda',
            drop_last=False,
            collate_fn=collate_fn,
            worker_init_fn=_reset_video_decoder_cache if args.num_workers > 0 else None,
        )

    # Fixed samples of the training frames, one per data source, scored like validation (no gradient, the
    # RNG restored), so a warm start shows whether it learns the new data while keeping the old.
    probe_loaders = {}
    if args.probe_frames > 0 and args.val_freq > 0:
        rng = np.random.default_rng(0)
        sources = {'base': train_dataset}
        if corrections is not None:
            sources['extra'] = corr_frames
        for name, ds in sources.items():
            picked = sorted(rng.choice(len(ds), size=min(args.probe_frames, len(ds)), replace=False).tolist())
            probe_loaders[name] = torch.utils.data.DataLoader(
                torch.utils.data.Subset(ds, picked),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=min(2, args.num_workers),
                drop_last=False,
                collate_fn=collate_fn,
                worker_init_fn=_reset_video_decoder_cache if args.num_workers > 0 else None,
            )
        logger.info(f'Probe frames per source: { ({k: len(v.dataset) for k, v in probe_loaders.items()}) }')

    # ── WandB ─────────────────────────────────────────────────────────────────
    use_wandb = bool(args.wandb_project)
    # `model` runs the forward pass; `policy` stays uncompiled for save_pretrained / push_to_hub.
    model = policy
    if args.compile:
        # ABC compiles its whole policy for throughput.
        logger.info('torch.compile enabled (first steps will be slow while it compiles)')
        model = torch.compile(policy)

    if use_wandb:
        import wandb

        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=args.wandb_name or Path(args.output_dir).name,
            config=vars(args),
            group=args.wandb_group,
            tags=args.wandb_tags or None,
        )

    use_autocast = args.precision == 'bf16'

    logger.info(
        f'Training: {args.steps} steps  batch={args.batch_size}  '
        f'save_freq={args.save_freq}  device={device}  precision={args.precision}  '
        f'grad_clip={args.grad_clip}'
    )

    # ── training loop ─────────────────────────────────────────────────────────
    policy.train()
    dl_iter = [iter(dataloader)]  # a list, so next_batch can start a new pass
    recent_losses = []
    t_start = time.perf_counter()

    def next_batch():
        try:
            batch = next(dl_iter[0])
        except StopIteration:
            dl_iter[0] = iter(dataloader)
            batch = next(dl_iter[0])
        # uint8 images to float32 [0, 1], converted on the GPU
        for k in list(batch.keys()):
            if 'image' in k and batch[k].dtype == torch.uint8:
                batch[k] = batch[k].to(device, non_blocking=True).to(torch.float32) / 255.0
        return augment(batch) if augment is not None else batch

    trained_on = {
        'datasets': [args.dataset_repo_id] + ([args.corrections_repo_id] if corrections else []),
        'tasks': sorted(set(base_train.meta.tasks.index) | (set(corr_base.meta.tasks.index) if corrections else set())),
    }
    sync = None if args.no_ckpt_push else CheckpointSync.for_run(output_dir, args.ckpt_repo_id)
    if sync is not None:
        logger.info(f'Checkpoints push to {sync.repo_id}')

    def save(step, root, sched):
        ckpt = save_ckpt(
            policy,
            optimizer,
            sched,
            step,
            root,
            stats_json,
            None,
            args.actions,
            trained_on,
            training_record(step, time.perf_counter() - t_start, device),
            train_dataset.meta.features['observation.state'].get('names'),
        )
        if sync is not None:
            sync.push(ckpt)

    def train_step(batch):
        """Run one forward, backward, clip, and optimizer step on `batch`."""
        batch = preprocessor(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_autocast):
            loss, output_dict = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
        optimizer.step()
        return loss, output_dict

    if args.live_dir:
        if args.passes is None:
            raise SystemExit('--live_dir: needs --passes')

        def demo_set(episodes, repo_id, root):
            # A demonstration episode: every frame a person's, as the training set's are. A rollout's chunks count
            # only the steps a person drove (HG-DAgger, Kelly et al. 2019): a chunk that starts before the hand-back
            # would otherwise teach the policy's own actions after it.
            rollout = 'intervention' in LeRobotDatasetMetadata(repo_id, root=root).features
            base = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                delta_timestamps={**delta_timestamps, 'intervention': delta_timestamps['action']}
                if rollout
                else delta_timestamps,
                episodes=episodes,
                video_backend=args.video_backend,
                return_uint8=True,
            )
            trained_on['tasks'] = sorted(set(trained_on['tasks']) | set(base.meta.tasks.index))
            # A rollout's own columns (intervention: which frames a person corrected, read before this) dropped,
            # so it shares a batch with demos.
            extra = set(base.meta.features) - set(base_train.meta.features)
            return base, CorrectionFrames(
                CupToContainerDataset(base, stats_json, cameras=args.cameras, actions=args.actions),
                {},
                extra,
                human_steps=rollout,
            )

        def warm_up(batch):
            """Compile on `batch` (any values, the real shapes) without changing a weight: no optimizer step."""
            before = {k: v.detach().clone() for k, v in policy.state_dict().items()}
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_autocast):
                loss, _ = model(preprocessor(batch))
            loss.backward()
            optimizer.zero_grad(set_to_none=True)
            policy.load_state_dict(before)
            if any(not torch.equal(v, before[k]) for k, v in policy.state_dict().items()):
                raise RuntimeError('warm-up changed the weights')

        def restat(root, index, path):
            """Normalize by the first episode (ROOT, INDEX), its stats written to PATH, or by the stats already in PATH
            (ROOT None): compiled once, the policy takes the new stats outside the graph."""
            nonlocal preprocessor, postprocessor
            if root is None:
                new = json.loads(Path(path).read_text())
            else:
                new = compute_stats(
                    f'live/{root.name}',
                    root,
                    path,
                    args.video_backend,
                    chunk_size,
                    action_offsets[0],
                    [index],
                    args.actions,
                )
            if args.vision_encoder and VISION_RECIPES[args.vision_encoder].pretraining_stats:
                new.update({k: v for k, v in stats_json.items() if k.startswith('observation.images.')})
            stats_json.clear()
            stats_json.update(new)  # in place: the episode datasets and every save read this dict
            trained_on.update(datasets=['live'], tasks=[])  # the training set gave shapes only, not data or prompts
            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=policy_cfg, dataset_stats=_json_stats_to_tensors(stats_json, device)
            )

        fresh = corrections is None
        if fresh and args.init_from:
            raise SystemExit('--live_dir: a fresh model (no corrections) starts untrained, not --init_from')
        if args.live_load and not (fresh and args.live_stats):
            raise SystemExit('--live_load continues a fresh live model: it needs --live_stats, its normalization')
        live_rounds(
            Path(args.live_dir),
            args,
            # Continued: the demos and earlier corrections replayed. Fresh: nothing yet; the first episode sets
            # the stats and the training set only gives the shapes the model compiles for.
            quota_old=[] if fresh else base_indices + new,
            parts=[] if fresh else [demo_frames, corr_frames],
            correction_set=demo_set if fresh else correction_set,
            template=train_dataset if fresh else None,
            warm_up=warm_up,
            restat=restat if fresh else None,
            policy_cfg=policy_cfg,
            camera_keys=train_dataset.meta.camera_keys,
            collate_fn=collate_fn,
            device=device,
            train_step=train_step,
            save=save,
            scheduler=scheduler,
            optimizer=optimizer,
            policy=policy,
            augment=augment,
        )
        return

    if args.decay_from:
        # Only decay branches, each from a saved stable checkpoint (weights, optimizer state, step), as the
        # training loop branches them; saved under OUTPUT/decayed as they would have been.
        for ckpt in args.decay_from:
            step = load_stable_checkpoint(policy, optimizer, ckpt, device)
            length = round(args.decay_frac * step) if args.decay_frac else args.decay_steps
            end = step + length
            logger.info(f'decay branch of {ckpt} (step {step}) to step {end}')
            DecayBranch(policy, optimizer, length, args.decay_shape).run(
                lambda: train_step(next_batch()), lambda: save(end, output_dir / 'decayed', None)
            )
        logger.info('Decay branches complete.')
        return

    for step in range(1, args.steps + 1):
        batch = next_batch()

        loss, output_dict = train_step(batch)
        if scheduler is not None:
            scheduler.step()

        recent_losses.append(loss.item())

        if step % args.log_freq == 0:
            avg_loss = sum(recent_losses) / len(recent_losses)
            recent_losses.clear()
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.perf_counter() - t_start
            sps = step / elapsed
            logger.info(
                f'step {step:6d}/{args.steps}  loss={avg_loss:.4f}  '
                f'lr={lr:.2e}  {sps:.1f} steps/s  '
                f'eta={((args.steps - step) / sps / 3600):.1f}h'
            )
            if use_wandb:
                extra = (
                    {f'train/{k}': v for k, v in output_dict.items() if isinstance(v, (int, float))}
                    if isinstance(output_dict, dict)
                    else {}
                )
                wandb.log({'train/loss': avg_loss, 'train/lr': lr, 'train/steps_per_sec': sps, **extra}, step=step)

        if val_dataloader is not None and (step % args.val_freq == 0 or step == args.steps):
            val_metrics = evaluate(model, policy, val_dataloader, preprocessor, device, use_autocast)
            logger.info(f'step {step:6d}/{args.steps}  val_loss={val_metrics["loss"]:.4f}')
            if use_wandb:
                wandb.log({f'val/{k}': v for k, v in val_metrics.items()}, step=step)
            if corr_val_dataloader is not None:
                corr_metrics = evaluate(model, policy, corr_val_dataloader, preprocessor, device, use_autocast)
                logger.info(f'step {step:6d}/{args.steps}  val_corrections_loss={corr_metrics["loss"]:.4f}')
                if use_wandb:
                    wandb.log({f'val_corrections/{k}': v for k, v in corr_metrics.items()}, step=step)

        if probe_loaders and (step % args.val_freq == 0 or step == args.steps):
            probe = {
                name: evaluate(model, policy, loader, preprocessor, device, use_autocast)['loss']
                for name, loader in probe_loaders.items()
            }
            logger.info(
                f'step {step:6d}/{args.steps}  ' + '  '.join(f'probe_{k}_loss={v:.4f}' for k, v in probe.items())
            )
            if use_wandb:
                wandb.log({f'probe/{k}_loss': v for k, v in probe.items()}, step=step)

        if step % args.save_freq == 0 or step == args.steps:
            save(step, output_dir, scheduler)

        if step in args.decay_at:
            length = round(args.decay_frac * step) if args.decay_frac else args.decay_steps
            end = step + length
            logger.info(f'step {step:6d}  decay branch to step {end}')
            DecayBranch(policy, optimizer, length, args.decay_shape).run(
                lambda: train_step(next_batch()), lambda: save(end, output_dir / 'decayed', None)
            )
            if use_wandb:
                wandb.log({'decay/branch_end': end}, step=step)

    # ── push final checkpoint ─────────────────────────────────────────────────
    if args.hub_repo_id:
        final_ckpt = output_dir / 'checkpoints' / f'{args.steps:06d}' / 'pretrained_model'
        logger.info(f'Pushing final checkpoint to {args.hub_repo_id}')
        from huggingface_hub import HfApi

        # Upload the saved folder as-is so normalization_stats.json goes with the weights.
        api = HfApi()
        api.create_repo(args.hub_repo_id, repo_type='model', private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(final_ckpt),
            repo_id=args.hub_repo_id,
            commit_message=f'Final checkpoint (step {args.steps})',
        )

    if use_wandb:
        wandb.finish()
    if sync is not None:
        failed = sync.close()
        if failed:
            # A checkpoint that never left this machine is a failed run: scratch and pods do not keep it.
            raise SystemExit(f'CHECKPOINT PUSH FAILED to {sync.repo_id}, only in {output_dir}: {failed}')
        logger.info(f'All checkpoints pushed to {sync.repo_id}')
    logger.info('Training complete.')


def main():
    train(parse_args())


if __name__ == '__main__':
    main()
