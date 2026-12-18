"""Append-only episode ledger (``episodes.jsonl``) for live continual-correction runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

VALID_OUTCOMES = ('success', 'failure', 'correction')


def hash_path(path: Path) -> str:
    """Compute a deterministic SHA-256 hex digest for a file or directory tree."""
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
        return digest.hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(f'Episode path does not exist: {path}')
    for child in sorted(p for p in path.rglob('*') if p.is_file()):
        rel = child.relative_to(path).as_posix()
        digest.update(rel.encode('utf-8'))
        digest.update(b'\0')
        digest.update(child.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class LedgerEntry:
    """One recorded episode in a live training run."""

    name: str
    sha256: str
    frames: int
    human_frames: int
    outcome: str
    timestamp: str

    def __post_init__(self) -> None:
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(f'outcome must be one of {VALID_OUTCOMES}, got {self.outcome!r}')
        if self.frames < 0 or self.human_frames < 0 or self.human_frames > self.frames:
            raise ValueError(f'Invalid frame counts: frames={self.frames}, human_frames={self.human_frames}')


class EpisodeLedger:
    """Append-only JSONL log of episodes consumed by a live training run."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: list[LedgerEntry] = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self._entries.append(LedgerEntry(**json.loads(line)))

    def entries(self) -> list[LedgerEntry]:
        """Return all recorded entries in arrival order."""
        return list(self._entries)

    def seen_hashes(self) -> set[str]:
        """Return the set of episode content hashes already in the ledger."""
        return {e.sha256 for e in self._entries}

    def total_human_frames(self) -> int:
        """Return total human-driven frames across all entries."""
        return sum(e.human_frames for e in self._entries)

    def add(
        self,
        episode_path: str | Path,
        frames: int,
        human_frames: int,
        outcome: str = 'success',
        name: str | None = None,
    ) -> LedgerEntry:
        """Hash ``episode_path``, append an entry to ``episodes.jsonl``, and return it."""
        path = Path(episode_path)
        digest = hash_path(path)
        if digest in self.seen_hashes():
            raise ValueError(f'Episode already recorded in ledger (sha256={digest[:12]}): {path}')
        entry = LedgerEntry(
            name=name or path.name,
            sha256=digest,
            frames=int(frames),
            human_frames=int(human_frames),
            outcome=outcome,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(entry)) + '\n')
        self._entries.append(entry)
        return entry
