"""Deterministic, named random streams.

Every random decision in the simulator draws from a *named* stream, e.g.
``run.rng.stream("shuffle")`` or ``run.rng.stream("lucky")``. Each stream is
seeded from ``(seed, name)`` with a stable hash, so:

* the same seed always replays the same run, and
* adding a new random effect (a new stream name) does not perturb existing ones.

Streams are plain ``random.Random`` objects, so the whole RNG deep-copies
cleanly (used by search to clone a run).
"""

from __future__ import annotations

import hashlib
import random


def _derive(seed: int | str, name: str) -> int:
    h = hashlib.sha256(f"{seed}/{name}".encode()).digest()
    return int.from_bytes(h[:8], "little")


class RNG:
    def __init__(self, seed: int | str = 0):
        self.seed = seed
        self._streams: dict[str, random.Random] = {}

    def stream(self, name: str) -> random.Random:
        s = self._streams.get(name)
        if s is None:
            s = random.Random(_derive(self.seed, name))
            self._streams[name] = s
        return s

    # Convenience wrappers -------------------------------------------------
    def random(self, name: str) -> float:
        return self.stream(name).random()

    def choice(self, name: str, seq):
        return self.stream(name).choice(seq)

    def shuffle(self, name: str, seq: list) -> None:
        self.stream(name).shuffle(seq)

    def randint(self, name: str, a: int, b: int) -> int:
        return self.stream(name).randint(a, b)

    def fork(self, name: str) -> "RNG":
        """A new independent RNG for dry-run scoring. It neither reads nor
        advances the real streams, so dry runs leave the run untouched (every
        dry run with the same ``name`` sees the same luck)."""
        return RNG(f"{self.seed}/fork/{name}")
