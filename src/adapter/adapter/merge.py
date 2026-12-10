"""Merge LeRobot datasets into one, for any task and any arm layout.

The merge is LeRobot's own aggregate_datasets, which this module wraps with two additions:

1. The sources must agree before anything is written: the same fps and the same features (every key with its
   dtype and shape). A dataset exported with grippers (30-D state) and one without (28-D) are refused.
2. Where each source's episodes land in the merged dataset is recorded in meta/rethoughtai_merge.json, beside the
   export's meta/rethoughtai_sources.json. Training reads these ranges to give the newest source its share of each
   batch (train.py --corrections_share_episodes).

Usage:
    sources = [DatasetInfo.load(repo, root) for repo, root in ...]
    merger = DatasetMerger(sources)  # raises MergeError when the sources disagree
    merger.write('user/Merged', root)  # the merged dataset, with its episode ranges
    DatasetMerger.read_ranges(root)  # the ranges, for training
"""

import json
from dataclasses import dataclass
from pathlib import Path

RANGES_FILE = Path('meta') / 'rethoughtai_merge.json'


class MergeError(ValueError):
    """The sources cannot be merged."""


@dataclass(frozen=True)
class DatasetInfo:
    """What a merge needs to know about one source dataset."""

    repo_id: str
    root: Path
    fps: int
    features: dict
    episodes: int

    @classmethod
    def load(cls, repo_id, root):
        """From the dataset's metadata under root (downloaded from the Hub if it is not there)."""
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(repo_id, root=root)
        return cls(repo_id, Path(root), int(meta.fps), dict(meta.features), int(meta.total_episodes))

    def signature(self):
        """Every feature's (dtype, shape): what must match for two datasets' frames to be interchangeable."""
        return {key: (spec.get('dtype'), tuple(spec.get('shape') or ())) for key, spec in self.features.items()}


@dataclass(frozen=True)
class EpisodeRange:
    """One source's episodes in the merged dataset, first and last inclusive."""

    repo_id: str
    first: int
    last: int

    def __str__(self):
        return f'{self.repo_id}: episodes {self.first}-{self.last}'


class DatasetMerger:
    """Datasets that agree, merged in the given order."""

    def __init__(self, sources):
        self.sources = list(sources)
        self._check()

    @property
    def ranges(self):
        ranges, start = [], 0
        for src in self.sources:
            ranges.append(EpisodeRange(src.repo_id, start, start + src.episodes - 1))
            start += src.episodes
        return ranges

    def write(self, repo_id, root):
        """Merge into a new dataset at root and record the episode ranges. Returns root."""
        from lerobot.datasets.aggregate import aggregate_datasets

        root = Path(root)
        if root.exists():
            raise MergeError(f'{root} exists; a merge writes a new dataset')
        aggregate_datasets(
            [s.repo_id for s in self.sources], repo_id, roots=[s.root for s in self.sources], aggr_root=root
        )
        record = {'sources': [{'repo_id': r.repo_id, 'episodes': [r.first, r.last]} for r in self.ranges]}
        (root / RANGES_FILE).write_text(json.dumps(record, indent=2) + '\n')
        return root

    @staticmethod
    def read_ranges(root):
        record = json.loads((Path(root) / RANGES_FILE).read_text())
        return [EpisodeRange(s['repo_id'], *s['episodes']) for s in record['sources']]

    def _check(self):
        if len(self.sources) < 2:
            raise MergeError('a merge needs at least two datasets')
        ref = self.sources[0]
        want = ref.signature()
        for src in self.sources[1:]:
            if src.fps != ref.fps:
                raise MergeError(f'{src.repo_id}: fps {src.fps}, {ref.repo_id} has {ref.fps}')
            got = src.signature()
            for key in sorted(set(want) | set(got)):
                if want.get(key) != got.get(key):
                    raise MergeError(f'{src.repo_id}: {key} is {got.get(key)}, {ref.repo_id} has {want.get(key)}')
