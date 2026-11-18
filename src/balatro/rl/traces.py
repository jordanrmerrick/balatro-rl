"""Teacher game traces: generation, storage and deterministic replay.

A trace is one whole game stored as engine actions, not observations, so
encoder changes don't invalidate the data (see ``docs/RL_CARDPLAY_SPEC.md``)::

    {"version": 1, "seed": 10007, "deck": "", "stake": 1, "samples": 32,
     "epsilon": 0.05,
     "actions": [["SelectBlind"], ["Discard", [0, 3, 5]], ["PlayHand", [1, 2, 4, 6, 7]], ...],
     "teacher_mask": [false, true, true, ...],
     "final": {"ante": 2, "money": 6, "round_num": 4, "phase": "game_over", "won": false,
               "blinds_cleared": 3},
     "seconds": 2.41}

Round decisions (``Phase.ROUND``) come from :class:`~balatro.search.SearchRoundPolicy`
(``teacher_mask`` True); strategic decisions come from
:class:`HeuristicStrategyPolicy` (``teacher_mask`` False).

Actions are serialised as ``(class name, *field values)`` with tuples for card
indices (lists after a JSON round trip): ``("PlayHand", (0, 2, 3))``,
``("UseConsumable", 0, (1,))``, ``("SelectBlind",)``.

Shards are gzip JSON lines (``*.jsonl.gz``), one trace per line.

Needs only the core simulator (no torch / numpy).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import random
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .. import actions as A
from ..engine import legal_actions, new_run, step
from ..hands import HAND_ORDER
from ..registry import CONSUMABLES, JOKERS, ConsumableKind
from ..state import Phase, Run

TRACE_VERSION = 1

_ACTION_CLASSES: dict[str, type[A.Action]] = {
    cls.__name__: cls for cls in vars(A).values()
    if isinstance(cls, type) and issubclass(cls, A.Action) and cls is not A.Action
}


# ---------------------------------------------------------------- serialisation

def action_to_tuple(action: A.Action) -> tuple:
    """``PlayHand((0, 2, 3))`` -> ``("PlayHand", (0, 2, 3))``."""
    return (type(action).__name__,
            *(getattr(action, f.name) for f in dataclasses.fields(action)))


def _as_tuples(v: Any) -> Any:
    return tuple(_as_tuples(x) for x in v) if isinstance(v, (list, tuple)) else v


def action_from_tuple(t: Iterable) -> A.Action:
    """Inverse of :func:`action_to_tuple`; accepts the lists JSON gives back."""
    name, *args = list(t)
    cls = _ACTION_CLASSES.get(name)
    if cls is None:
        raise ValueError(f"unknown action {name!r}")
    return cls(*(_as_tuples(a) for a in args))


def final_summary(run: Run, blinds_cleared: int) -> dict[str, Any]:
    return {"ante": run.ante, "money": run.money, "round_num": run.round_num,
            "phase": run.phase.value, "won": bool(run.won), "blinds_cleared": blinds_cleared}


# ---------------------------------------------------------------- heuristic

def most_played_hand(run: Run):
    """The hand type played most this run (ties: earlier in ``HAND_ORDER``)."""
    return max(HAND_ORDER, key=lambda h: (run.hand_play_counts[h], -HAND_ORDER.index(h)))


def _is_planet_for(key: str | None, hand) -> bool:
    d = CONSUMABLES.get(key) if key else None
    return d is not None and d.kind is ConsumableKind.PLANET and d.hand_type == hand


def _joker_rank(run: Run, item) -> tuple[int, int]:
    from ..shop.items import price

    return (JOKERS[item.key].rarity.value, price(run, item))


# Strategic actions epsilon-exploration may pick (nothing that destroys value,
# e.g. selling jokers).
_EXPLORE_TYPES = (A.SelectBlind, A.SkipBlind, A.BuyCard, A.BuyAndUse, A.BuyVoucher, A.BuyPack,
                  A.Reroll, A.LeaveShop, A.PickPackCard, A.SkipPack)


class HeuristicStrategyPolicy:
    """Simple strategic play used while generating teacher traces.

    * Blind select: always ``SelectBlind``.
    * Shop, in order: buy the rarest (then most expensive) affordable joker
      when a slot is free; buy-and-use planets for the most-played hand; buy a
      voucher when ``voucher_reserve`` dollars remain afterwards; otherwise
      ``LeaveShop``. Packs are never bought.
    * Pack (from a tag or exploration): the rarest joker with room, else a
      planet for the most-played hand, else the first pickable choice, else skip.
    * With probability ``epsilon`` a uniformly random action among the legal
      non-destructive ones (skip blind, any buy, reroll, leave, any pick).
    * After ``max_shop_actions`` actions in one shop visit it leaves.

    Randomness comes from a private ``random.Random`` seeded by ``seed``, never
    from ``run.rng``, so the run itself is unaffected.
    """

    def __init__(self, seed: int | str = 0, epsilon: float = 0.05, voucher_reserve: int = 10,
                 max_shop_actions: int = 20):
        self.rng = random.Random(f"heuristic-strategy/{seed}")
        self.epsilon = epsilon
        self.voucher_reserve = voucher_reserve
        self.max_shop_actions = max_shop_actions
        self._shop_visit: tuple[int, int] | None = None
        self._shop_actions = 0

    def act(self, run: Run) -> A.Action:
        assert run.phase in (Phase.BLIND_SELECT, Phase.SHOP, Phase.PACK), run.phase
        legal = legal_actions(run)
        if run.phase is Phase.SHOP:
            visit = (run.ante, run.round_num)
            if visit != self._shop_visit:
                self._shop_visit, self._shop_actions = visit, 0
            self._shop_actions += 1
            if self._shop_actions > self.max_shop_actions:
                return A.LeaveShop()
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            explore = [a for a in legal if isinstance(a, _EXPLORE_TYPES)]
            if explore:
                return self.rng.choice(explore)
        if run.phase is Phase.BLIND_SELECT:
            return A.SelectBlind()
        if run.phase is Phase.SHOP:
            return self._shop(run, legal)
        return self._pack(run, legal)

    def _shop(self, run: Run, legal: list[A.Action]) -> A.Action:
        from ..shop.items import voucher_price

        shop = run.shop
        assert shop is not None
        buys = [a for a in legal if isinstance(a, A.BuyCard) and shop.cards[a.index].kind == "joker"]
        if buys:
            return max(buys, key=lambda a: (_joker_rank(run, shop.cards[a.index]), -a.index))
        hand = most_played_hand(run)
        for a in legal:
            if isinstance(a, A.BuyAndUse) and _is_planet_for(shop.cards[a.index].key, hand):
                return a
        for a in legal:
            if (isinstance(a, A.BuyVoucher)
                    and run.money - voucher_price(run, shop.vouchers[a.index])
                    >= self.voucher_reserve):
                return a
        return A.LeaveShop()

    def _pack(self, run: Run, legal: list[A.Action]) -> A.Action:
        ps = run.pack
        assert ps is not None
        picks = [a for a in legal if isinstance(a, A.PickPackCard)]
        jokers = [a for a in picks if ps.choices[a.index].kind == "joker"]
        if jokers:
            return max(jokers, key=lambda a: (_joker_rank(run, ps.choices[a.index]), -a.index))
        hand = most_played_hand(run)
        for a in picks:
            if _is_planet_for(ps.choices[a.index].key, hand):
                return a
        if picks:
            return picks[0]
        return A.SkipPack()


# ---------------------------------------------------------------- generation

def play_teacher_game(seed: int, *, deck: str = "", stake: int = 1, samples: int = 32,
                      epsilon: float = 0.05, max_actions: int = 5000,
                      max_round_actions: int = 500) -> dict[str, Any]:
    """Play one game: rounds by ``SearchRoundPolicy(samples, seed=seed)``,
    everything else by :class:`HeuristicStrategyPolicy`. Returns the trace."""
    from ..search.searcher import SearchRoundPolicy

    t0 = time.perf_counter()
    run = new_run(seed=seed, deck=deck, stake=stake)
    teacher = SearchRoundPolicy(samples=samples, seed=seed)
    strategy = HeuristicStrategyPolicy(seed=seed, epsilon=epsilon)
    actions: list[tuple] = []
    teacher_mask: list[bool] = []
    blinds_cleared = 0
    round_actions = 0
    truncated = False
    while run.phase not in (Phase.WON, Phase.GAME_OVER):
        if len(actions) >= max_actions or round_actions >= max_round_actions:
            truncated = True
            break
        in_round = run.phase is Phase.ROUND
        if in_round:
            blind = run.round.blind
            a = teacher.act(run)
            round_actions += 1
        else:
            a = strategy.act(run)
        step(run, a)
        actions.append(action_to_tuple(a))
        teacher_mask.append(in_round)
        if in_round and run.phase is not Phase.ROUND:
            round_actions = 0
            blinds_cleared += blind.state == "defeated"
    return {
        "version": TRACE_VERSION, "seed": seed, "deck": deck, "stake": stake,
        "samples": samples, "epsilon": epsilon,
        "actions": actions, "teacher_mask": teacher_mask,
        "final": final_summary(run, blinds_cleared), "truncated": truncated,
        "seconds": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------- storage

def write_traces(path: str | Path, traces: Iterable[dict[str, Any]]) -> int:
    """Write traces as gzip JSON lines. Returns the number written."""
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, separators=(",", ":")) + "\n")
            n += 1
    return n


def generate_shard(path: str | Path, seeds: list[int], *, progress_every: int = 0,
                   **game_kwargs) -> dict[str, Any]:
    """Play ``seeds`` with :func:`play_teacher_game` and write each trace to the
    gzip JSON-lines shard ``path`` as soon as it finishes. Returns timing stats.
    Top-level so spawned worker processes can run it."""
    t0 = time.perf_counter()
    games = states = 0
    game_seconds = 0.0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for seed in seeds:
            t = play_teacher_game(seed, **game_kwargs)
            f.write(json.dumps(t, separators=(",", ":")) + "\n")
            games += 1
            states += sum(t["teacher_mask"])
            game_seconds += t["seconds"]
            if progress_every and games % progress_every == 0:
                print(f"  {Path(path).name}: {games}/{len(seeds)} games, "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    return {"path": str(path), "games": games, "teacher_states": states, "wall_s": wall,
            "game_s": game_seconds,
            "games_per_hour": games / wall * 3600 if wall > 0 else 0.0}


def trace_files(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """Expand files and directories (``*.jsonl.gz`` inside) into sorted shard paths."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[Path] = []
    for p in map(Path, paths):
        out.extend(sorted(p.glob("*.jsonl.gz")) if p.is_dir() else [p])
    return out


def load_traces(paths: str | Path | Iterable[str | Path]) -> Iterator[dict[str, Any]]:
    """Traces from shard files or directories, in sorted file order."""
    for p in trace_files(paths):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


# ---------------------------------------------------------------- replay

class ReplayMismatch(RuntimeError):
    pass


def replay(trace: dict[str, Any], *, validate: bool = True
           ) -> Iterator[tuple[Run, A.Action, bool]]:
    """Re-run a trace through the engine, yielding ``(run, action, is_teacher)``
    with ``run`` in the state *before* ``action``.

    ``run`` is the live run, advanced as soon as the consumer resumes the
    iterator: encode it (or ``run.clone()``) before asking for the next item.
    After the last action the final ante, money, round_num, phase and blinds
    cleared are compared with ``trace["final"]``; any difference (or an illegal
    action with ``validate``) raises :class:`ReplayMismatch`.
    """
    run = new_run(seed=trace["seed"], deck=trace["deck"], stake=trace["stake"])
    blinds_cleared = 0
    for i, (t, is_teacher) in enumerate(zip(trace["actions"], trace["teacher_mask"], strict=True)):
        a = action_from_tuple(t)
        yield run, a, bool(is_teacher)
        if validate and a not in legal_actions(run):
            raise ReplayMismatch(f"seed {trace['seed']}: action {i} {a!r} is illegal "
                                 f"in phase {run.phase}")
        blind = run.round.blind if run.phase is Phase.ROUND else None
        step(run, a, validate=False)
        if blind is not None and run.phase is not Phase.ROUND:
            blinds_cleared += blind.state == "defeated"
    got = final_summary(run, blinds_cleared)
    want = trace["final"]
    diff = {k: (got[k], want[k]) for k in want if got.get(k) != want[k]}
    if diff:
        raise ReplayMismatch(f"seed {trace['seed']}: final state differs (got, stored): {diff}")


def replay_final(trace: dict[str, Any], *, validate: bool = True) -> dict[str, Any]:
    """Replay a whole trace (raising on mismatch) and return its final summary."""
    for _ in replay(trace, validate=validate):
        pass
    return trace["final"]
