"""Live continual-learning loop watching an incoming episode directory."""

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .quota_sampler import QuotaSampler
from .train_helpers import FitFrames, intervention_mask, load_optimizer_state
from .warmstart import DecayBranch

logger = logging.getLogger(__name__)


def _reset_video_decoder_cache(_worker_id: int = 0) -> None:
    """Clear inherited torchcodec FFmpeg decoders so forked DataLoader workers never share file descriptors."""
    try:
        from lerobot.datasets.video_utils import _default_decoder_cache

        _default_decoder_cache.clear()
    except Exception:
        pass


def live_rounds(
    live,
    args,
    quota_old,
    parts,
    correction_set,
    policy_cfg,
    camera_keys,
    collate_fn,
    device,
    train_step,
    save,
    scheduler,
    optimizer,
    policy,
    augment,
    template=None,
    warm_up=None,
    restat=None,
):
    """Train while episodes arrive (training/live.py), never ending on its own.

    An episode is one exported shard in LIVE/episodes/NAME (done.json once complete). Its human frames are owed
    --passes draws at the --replay mix (QuotaSampler), everything trained so far replayed. When nothing is owed, a
    decay branch of --decay_frac of the steps since the last model is saved as LIVE/models/N (N = 1, 2, ...), and the
    trunk waits at constant lr for the next episode. LIVE/status.json says what it is doing, for the window.
    """
    (live / 'episodes').mkdir(parents=True, exist_ok=True)
    (live / 'models').mkdir(exist_ok=True)
    quota = QuotaSampler(quota_old, args.replay, args.batch_size, torch.Generator().manual_seed(args.seed))
    drop = getattr(policy_cfg, 'drop_n_last_frames', 0)
    fit = policy_cfg.image_resize_shape if getattr(policy_cfg, 'image_resize_pad', False) else None
    episodes, losses = [], []
    min_episodes = max(1, args.live_min_episodes)
    state = dict(step=0, since=0, sps=0.0, models=len([d for d in (live / 'models').iterdir() if d.name.isdigit()]))

    def status(phase, **extra):
        now = time.time()
        loss_val = float(np.mean(losses)) if losses else None
        lr_val = optimizer.param_groups[0]['lr']
        tmp = live / 'status.json.tmp'
        tmp.write_text(
            json.dumps(
                dict(
                    phase=phase,
                    step=state['step'],
                    models=state['models'],
                    owed=quota.owed,
                    episodes=episodes,
                    min_episodes=min_episodes,
                    loss=loss_val,
                    updated=now,
                    lr=lr_val,
                    **extra,
                )
            )
        )
        tmp.replace(live / 'status.json')
        if phase in ('training', 'decaying') and loss_val is not None:
            with open(live / 'history.jsonl', 'a') as hist:
                hist.write(json.dumps([now, state['step'], loss_val, quota.owed, lr_val, phase]) + '\n')

    def arrived():
        known = {e['name'] for e in episodes}
        return [d for d in sorted((live / 'episodes').iterdir()) if (d / 'done.json').exists() and d.name not in known]

    def loader():
        ds = torch.utils.data.ConcatDataset(parts)
        ds = FitFrames(ds, camera_keys, fit) if fit else ds
        return torch.utils.data.DataLoader(
            ds,
            batch_sampler=quota,
            num_workers=args.num_workers,
            pin_memory=device.type == 'cuda',
            collate_fn=collate_fn,
            worker_init_fn=_reset_video_decoder_cache if args.num_workers > 0 else None,
            prefetch_factor=2 if args.num_workers > 0 else None,
            persistent_workers=args.num_workers > 0,
        )

    def prepared(batch):
        for k in list(batch):
            if 'image' in k and batch[k].dtype == torch.uint8:
                batch[k] = batch[k].to(device, non_blocking=True).to(torch.float32) / 255.0
        return augment(batch) if augment is not None else batch

    if template is not None:  # compile before the first episode, on zeros of a training batch's shapes
        status('compiling')
        ds = FitFrames(template, camera_keys, fit) if fit else template
        one = (collate_fn or torch.utils.data.default_collate)([ds[0]] * args.batch_size)
        warm_up(prepared({k: torch.zeros_like(v) if torch.is_tensor(v) else v for k, v in one.items()}))
        _reset_video_decoder_cache()
        logger.info('live: compiled, waiting for the first episode')
    normalized = False
    if restat is not None and args.live_stats:  # a session restarted: the normalization its first episode set
        shutil.copy(args.live_stats, live / 'stats.json')
        restat(None, None, live / 'stats.json')
        normalized = True
        logger.info(f'live: normalization from {args.live_stats}')

    def take(d):
        """Add episode folder D to the training set: (its frames, the indices of its human frames in the set)."""
        # An exported shard holds its one episode; done.json may name another dataset's (live_episode), to replay one.
        index = json.loads((d / 'done.json').read_text() or '{}').get('live_episode', 0)
        base, frames = correction_set([index], repo_id=f'live/{d.name}', root=d)
        columns = base.hf_dataset.with_format('numpy')
        held = (
            intervention_mask(columns['intervention']) if 'intervention' in columns.column_names else [True] * len(base)
        )
        offset = sum(len(p) for p in parts)
        parts.append(frames)
        return len(base), [offset + i for i in range(len(base) - drop) if held[i]]

    # A reset (LIVE/reset, the window's Reset) starts over in this process, compiled: the untrained weights, a fresh
    # optimizer and schedule, no episodes; the normalization stays.
    untrained = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    schedule0, lrs0 = scheduler.state_dict(), [g['lr'] for g in optimizer.param_groups]

    def restore(back, copy):
        """Continue the model saved in folder BACK (trainer.pt, episodes, models, as the switch keeps it): its folders
        are moved here, or with `copy` copied, so a saved model of another run stays where it is."""
        status('loading')
        saved = torch.load(back / 'trainer.pt', weights_only=False)
        for name in ('episodes', 'models'):
            if copy:
                shutil.copytree(back / name, live / name, dirs_exist_ok=True)
            else:
                (back / name).rename(live / name)
        if (back / 'history.jsonl').exists():
            if copy:
                shutil.copy(back / 'history.jsonl', live / 'history.jsonl')
            else:
                (back / 'history.jsonl').rename(live / 'history.jsonl')
        policy.load_state_dict(saved['policy'])
        load_optimizer_state(optimizer, saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        episodes[:], losses[:] = saved['episodes'], saved['losses']
        for e in episodes:  # the same order, so the sampler's frame indices mean the same frames
            take(live / 'episodes' / e['name'])
        quota.load_state_dict(saved['quota'])
        state.update(saved['state'])

    # Loader wait: host time blocked on the DataLoader, as a share of the time between log lines.
    waited, logged = 0.0, time.perf_counter()
    profiler = None
    if args.profile_dir:
        # torch.profiler over --profile_steps training steps once the run is warm, CPU and CUDA, written as a Chrome
        # trace for ui.perfetto.dev: where a step's time goes (loader, host dispatch, kernels, copies).
        steps = args.profile_steps
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=200, warmup=10, active=steps, repeat=1),
            on_trace_ready=lambda p: (
                p.export_chrome_trace(str(Path(args.profile_dir) / f'trace_{steps}steps.json.gz')),
                (Path(args.profile_dir) / 'summary.txt').write_text(
                    p.key_averages().table(sort_by='self_cuda_time_total', row_limit=40)
                ),
                logger.info(f'live: profile of {steps} steps written to {args.profile_dir}'),
            ),
        )
        Path(args.profile_dir).mkdir(parents=True, exist_ok=True)
        profiler.start()
    if args.live_load:
        restore(Path(args.live_load), copy=True)
        logger.info(f'live: continuing the model saved in {args.live_load} at step {state["step"]}')
    dl = None
    while True:
        if template is not None and (live / 'reset').exists():  # fresh models only: a continued one keeps its data
            stamp = time.strftime('%Y%m%d_%H%M%S')
            for name in ('episodes', 'models'):
                (live / name).rename(live / f'{name}_before_{stamp}')
                (live / name).mkdir()
            if (live / 'history.jsonl').exists():
                (live / 'history.jsonl').rename(live / f'history_before_{stamp}.jsonl')
            policy.load_state_dict(untrained)
            optimizer.state.clear()
            for group, lr in zip(optimizer.param_groups, lrs0, strict=True):
                group['lr'] = lr
            scheduler.load_state_dict(schedule0)
            parts.clear()
            episodes.clear()
            losses.clear()
            quota = QuotaSampler([], args.replay, args.batch_size, torch.Generator().manual_seed(args.seed))
            state.update(step=0, since=0, models=0)
            dl = None
            (live / 'reset').unlink()
            logger.info(f'live: reset; earlier episodes and models kept as *_before_{stamp}')
        if template is not None and (live / 'switch').exists():
            # The window's session switch: {"save": A, "load": B}. This model (weights, optimizer, schedule, sampler,
            # its episodes and models) is kept as LIVE/saved/A; B's comes back, or with no B an untrained one starts.
            request = json.loads((live / 'switch').read_text())
            keep = live / 'saved' / request['save']
            if keep.exists():
                keep.rename(keep.with_name(f'{keep.name}_before_{time.strftime("%Y%m%d_%H%M%S")}'))
            keep.mkdir(parents=True)
            status('saving')
            torch.save(
                dict(
                    policy=policy.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    quota=quota.state_dict(),
                    state=dict(state),
                    episodes=episodes,
                    losses=losses,
                ),
                keep / 'trainer.pt',
            )
            for name in ('episodes', 'models'):
                (live / name).rename(keep / name)
            if (live / 'history.jsonl').exists():
                (live / 'history.jsonl').rename(keep / 'history.jsonl')
            parts.clear()
            quota = QuotaSampler([], args.replay, args.batch_size, torch.Generator().manual_seed(args.seed))
            back = live / 'saved' / request['load'] if request.get('load') else None
            if back is not None and (back / 'trainer.pt').exists():
                restore(back, copy=False)
                (back / 'trainer.pt').unlink()
                back.rmdir()
            else:
                for name in ('episodes', 'models'):
                    (live / name).mkdir()
                policy.load_state_dict(untrained)
                optimizer.state.clear()
                for group, lr in zip(optimizer.param_groups, lrs0, strict=True):
                    group['lr'] = lr
                scheduler.load_state_dict(schedule0)
                episodes.clear()
                losses.clear()
                state.update(step=0, since=0, models=0)
            dl = None
            (live / 'switch').unlink()
            logger.info(f'live: kept this model as saved/{request["save"]}, now {request.get("load") or "a new one"}')
        fresh = arrived()
        for d in fresh:
            if restat is not None and not normalized:
                normalized = True
                status('normalizing')
                restat(d, json.loads((d / 'done.json').read_text() or '{}').get('live_episode', 0), live / 'stats.json')
                logger.info(f'live: normalization from {d.name}')
            frames, human = take(d)
            if human:
                quota.add(human, args.passes)
            episodes.append(dict(name=d.name, frames=frames, human=len(human), at_step=state['step']))
            logger.info(f'live: {d.name}, {len(human)} human frames of {frames}, {quota.owed} draws owed')
        if (live / 'min_episodes').exists():
            try:
                min_episodes = max(1, int((live / 'min_episodes').read_text().strip()))
                logger.info(f'live: min_episodes set to {min_episodes}')
            except ValueError:
                pass
            (live / 'min_episodes').unlink(missing_ok=True)
        if parts and (fresh or dl is None):
            dl = loader()
        if len(episodes) < min_episodes:
            status('waiting')
            time.sleep(2)
            continue
        if args.live_nonstop and parts and not quota.owed and state['since'] < args.save_freq:
            quota.revisit()  # a fresh model trains on, a pass over everything at a time, a model every --save_freq
        if not quota.owed and not state['since']:
            status('waiting')
            time.sleep(2)
            continue
        if not quota.owed:  # caught up: a decay branch of the steps since the last model becomes the next model
            length = max(1, round(args.decay_frac * state['since']))
            quota.decay(length)
            batches = iter(dl)
            # Numbered by the episodes it learned (model 3: episodes 1 to 3); nonstop, model N is made again every
            # --save_freq steps until episode N+1 arrives, each a decay of a longer-trained trunk.
            n = len(episodes)
            out = live / 'models' / str(n)
            new = live / 'models' / f'.{n}.new'
            shutil.rmtree(new, ignore_errors=True)
            status('decaying', decay_steps=length)
            decayed = [0]

            def decay_step():
                out = train_step(prepared(next(batches)))
                decayed[0] += 1
                if decayed[0] % 10 == 0:  # the window plots the lr falling
                    status('decaying', decay_steps=length)
                return out

            DecayBranch(policy, optimizer, length, args.decay_shape).run(
                decay_step, lambda: save(state['step'], new, None)
            )
            (new / 'info.json').write_text(
                json.dumps(
                    dict(
                        model=n,
                        trunk_step=state['step'],
                        decay_steps=length,
                        episodes=[e['name'] for e in episodes],
                        loss=float(np.mean(losses)) if losses else None,
                        saved=time.time(),
                    )
                )
            )
            if out.exists():  # the earlier model N: the new one replaces it whole, never mixed with it
                out.rename(live / 'models' / f'.{n}.old')
            new.rename(out)
            shutil.rmtree(live / 'models' / f'.{n}.old', ignore_errors=True)
            state.update(models=n, since=0)
            logger.info(f'live: model {n} (trunk step {state["step"]}, decay {length} steps)')
            continue
        mark = (state['step'], time.perf_counter())  # the rate counts training only, not compiling or waiting
        fetched = time.perf_counter()
        for batch in dl:
            waited += time.perf_counter() - fetched  # host time blocked on the loader for this batch
            loss, _ = train_step(prepared(batch))
            scheduler.step()
            if profiler is not None:
                profiler.step()
            state['step'] += 1
            if state['step'] % 10 == 0:
                state['sps'] = (state['step'] - mark[0]) / (time.perf_counter() - mark[1])
                mark = (state['step'], time.perf_counter())
            state['since'] += 1
            if args.live_nonstop and quota.owed < 2 * quota.per_batch and state['since'] < args.save_freq:
                # The next pass before this one runs dry: the DataLoader's iteration ends when the sampler does, and
                # Avoid recreating workers between rounds so the GPU does not stall on worker startup.
                quota.revisit()
            losses.append(loss.item())
            losses[:] = losses[-args.log_freq :]
            if state['step'] % args.log_freq == 0:
                spent = time.perf_counter() - logged
                logger.info(
                    f'live: step {state["step"]}  loss={np.mean(losses):.4f}  owed={quota.owed}  {state["sps"]:.1f} steps/s'
                    f'  loader wait {waited / spent:.0%}'
                )
                waited, logged = 0.0, time.perf_counter()
            if state['step'] % 10 == 0:
                status('training', steps_per_s=state['sps'])
            if state['step'] % 50 == 0 and arrived():
                break  # rebuild the loader with the new episode; a few prefetched batches are dropped
            fetched = time.perf_counter()
