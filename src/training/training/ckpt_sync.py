"""Every checkpoint a run saves, off the training machine as soon as it is written.

Cluster scratch is purged and pods are deleted, so a checkpoint that lives only where it was trained is one
step from lost. The ones that matter most are the constant-phase saves of a WSD run: a run is continued on
new data from those, at the same learning rate, with optimizer state (Ibrahim et al. 2024, "Simple and
Scalable Strategies to Continually Pre-train Large Language Models"); a cooled branch cannot stand in.

CheckpointSync uploads each saved checkpoint directory, whole (weights, normalization stats, optimizer,
scheduler, step), into one Hub repo at the same relative path it has under the run's output directory:
checkpoints/STEP for the run itself, decayed/checkpoints/STEP for cooldown branches. Uploads run one at a
time on a background thread, so training does not wait on the network, and each is retried before it is
reported as failed.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)


class CheckpointSync:
    """Mirror of a run's checkpoints in the Hub model repo `repo_id`."""

    def __init__(
        self,
        repo_id: str,
        output_dir: Path,
        api=None,
        private: bool = False,
        attempts: int = 3,
        backoff_s: float = 30.0,
    ):
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self.repo_id, self.output_dir, self.api = repo_id, Path(output_dir), api
        self.attempts, self.backoff_s = attempts, backoff_s
        # At startup, so a missing token or a refused repo stops the run before it trains, not after.
        api.create_repo(repo_id, repo_type='model', private=private, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ckpt_sync')
        self._pending: dict[str, Future] = {}

    @classmethod
    def for_run(cls, output_dir: Path, repo_id: str | None = None, **kw) -> CheckpointSync:
        """`repo_id`, or OWNER/<output dir name>_ckpt under the logged-in Hub account."""
        if repo_id is None:
            from huggingface_hub import HfApi

            api = kw.setdefault('api', HfApi())
            repo_id = f'{api.whoami()["name"]}/{Path(output_dir).name}_ckpt'
        return cls(repo_id, output_dir, **kw)

    def push(self, ckpt_dir: Path) -> None:
        """Queue `ckpt_dir` (a directory under the output directory) for upload."""
        rel = Path(ckpt_dir).resolve().relative_to(self.output_dir.resolve()).as_posix()
        self._pending[rel] = self._pool.submit(self._upload, Path(ckpt_dir), rel)

    def _upload(self, folder: Path, rel: str) -> None:
        for attempt in range(1, self.attempts + 1):
            try:
                self.api.upload_folder(
                    folder_path=str(folder), repo_id=self.repo_id, path_in_repo=rel, commit_message=f'Checkpoint {rel}'
                )
                logger.info(f'Checkpoint {rel} pushed to {self.repo_id}')
                return
            except Exception as e:  # network and Hub errors alike: retry, then report
                logger.warning(f'Checkpoint {rel} push attempt {attempt}/{self.attempts} failed: {e}')
                if attempt == self.attempts:
                    raise
                time.sleep(self.backoff_s * attempt)

    def close(self) -> list[str]:
        """Wait for every upload; the relative paths of those that failed (still only on this machine)."""
        failed = []
        for rel, future in self._pending.items():
            try:
                future.result()
            except Exception:
                failed.append(rel)
        self._pool.shutdown()
        return failed
