"""Entity-structured observations for the macro env.

An observation is a dict of fixed-size numpy arrays:

* ``scalars``, ``deck``, ``hand_levels``: one float vector each (global tokens).
* For every entity type in ``ENTITY_TYPES``: ``<name>_ids`` (int64 vocabulary
  ids), ``<name>_feats`` (float32 features) and ``<name>_mask`` (int8, 1 = real
  entity, 0 = padding).

Keys are mapped to ids with a :class:`Vocab` built from the registries when the
env is created, with an ``<unk>`` id for keys it has not seen, so content other
lanes add later gets real ids as soon as it is registered.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..blinds import BIG_MULT, SMALL_MULT, blind_target
from ..cards import Card, Edition, Enhancement, Rank, Seal, Suit
from ..hands import HAND_ORDER
from ..registry import BOSSES, CONSUMABLES, JOKERS, TAGS, VOUCHERS, ConsumableKind, Rarity
from ..state import BlindInfo, JokerInstance, Phase, Run, ShopItem
from .layout import (
    MAX_CONSUMABLES,
    MAX_JOKERS,
    MAX_PACK_CHOICES,
    MAX_SHOP_CARDS,
    MAX_SHOP_PACKS,
    MAX_SHOP_VOUCHERS,
)

MAX_OWNED_VOUCHERS = 32
MAX_TAGS = 8
N_BLINDS = 3
N_JOKER_STATE_FEATS = 4

PACK_KINDS = ("arcana", "celestial", "spectral", "standard", "buffoon")
PACK_SIZES = ("normal", "jumbo", "mega")
EDITIONS = (None, Edition.FOIL, Edition.HOLO, Edition.POLYCHROME, Edition.NEGATIVE)
ENHANCEMENTS = (None, *Enhancement)
SEALS = (None, *Seal)
RANKS = tuple(Rank)
SUITS = tuple(Suit)
RARITIES = tuple(Rarity)
ITEM_KINDS = ("joker", "tarot", "planet", "spectral", "card", "other")
BLIND_KINDS = ("small", "big", "boss")
BLIND_STATES = ("upcoming", "current", "defeated", "skipped")
PHASES = tuple(Phase)

SPECIAL_TOKENS = ("<pad>", "<unk>", "<none>", "<card>") + tuple(f"<pack:{k}>" for k in PACK_KINDS)
PAD_ID, UNK_ID, NONE_ID, CARD_ID = 0, 1, 2, 3


class Vocab:
    """Content-key vocabulary shared by every entity type (one embedding table)."""

    def __init__(self, keys: list[str]):
        self.tokens = list(SPECIAL_TOKENS) + [k for k in keys if k not in SPECIAL_TOKENS]
        self.index = {k: i for i, k in enumerate(self.tokens)}

    @classmethod
    def from_registries(cls) -> Vocab:
        keys: list[str] = []
        for table in (JOKERS, CONSUMABLES, VOUCHERS, BOSSES, TAGS):
            keys.extend(sorted(table))
        return cls(keys)

    def __len__(self) -> int:
        return len(self.tokens)

    def id(self, key: str | None) -> int:
        if key is None:
            return NONE_ID
        return self.index.get(key, UNK_ID)


def symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def _onehot(value, options) -> list[float]:
    return [1.0 if value == o else 0.0 for o in options]


# ---------------------------------------------------------------- feature blocks

CARD_FEATS = len(RANKS) + len(SUITS) + len(ENHANCEMENTS) + len(SEALS) + 1


def card_features(card: Card | None) -> list[float]:
    if card is None:
        return [0.0] * CARD_FEATS
    return (
        _onehot(card.rank, RANKS)
        + _onehot(card.suit, SUITS)
        + _onehot(card.enhancement, ENHANCEMENTS)
        + _onehot(card.seal, SEALS)
        + [card.perma_bonus / 10.0]
    )


def _consumable_kind(key: str | None) -> str:
    d = CONSUMABLES.get(key) if key else None
    if d is None:
        return "other"
    return {ConsumableKind.TAROT: "tarot", ConsumableKind.PLANET: "planet",
            ConsumableKind.SPECTRAL: "spectral"}.get(d.kind, "other")


ITEM_FEATS = len(ITEM_KINDS) + len(EDITIONS) + 2 + 3 + len(RARITIES) + CARD_FEATS + 2


def item_features(run: Run, item: ShopItem) -> list[float]:
    if item.kind == "joker":
        kind = "joker"
    elif item.kind == "card":
        kind = "card"
    elif item.kind == "consumable":
        kind = _consumable_kind(item.key)
    else:
        kind = "other"
    jd = JOKERS.get(item.key) if item.kind == "joker" and item.key else None
    cd = CONSUMABLES.get(item.key) if item.kind == "consumable" and item.key else None
    lo, hi = cd.targets if cd is not None else (0, 0)
    return (
        _onehot(kind, ITEM_KINDS)
        + _onehot(item.edition, EDITIONS)
        + [item.cost / 10.0, float(run.can_afford(item.cost))]
        + [float(item.eternal), float(item.perishable), float(item.rental)]
        + _onehot(jd.rarity if jd is not None else None, RARITIES)
        + card_features(item.card)
        + [lo / 5.0, hi / 5.0]
    )


def item_id(vocab: Vocab, item: ShopItem) -> int:
    if item.kind == "card":
        return CARD_ID
    return vocab.id(item.key)


JOKER_FEATS = len(EDITIONS) + 5 + len(RARITIES) + 3 + N_JOKER_STATE_FEATS


def joker_features(run: Run, j: JokerInstance) -> list[float]:
    d = JOKERS.get(j.key)
    # The first few numeric state values (by key name): counters, scaling mult, ...
    numeric = [symlog(float(v)) for _, v in sorted(j.state.items())
               if isinstance(v, (int, float))][:N_JOKER_STATE_FEATS]
    numeric += [0.0] * (N_JOKER_STATE_FEATS - len(numeric))
    sell = run.joker_sell_value(j) if d is not None else 0
    return (
        _onehot(j.edition, EDITIONS)
        + [float(j.eternal), float(j.perishable is not None),
           (j.perishable or 0) / 5.0, float(j.rental), float(j.debuffed)]
        + _onehot(d.rarity if d is not None else None, RARITIES)
        + [sell / 10.0, j.extra_sell_value / 10.0,
           float(d.blueprint_compatible) if d is not None else 0.0]
        + numeric
    )


CONS_FEATS = 4 + 1 + 1 + 2 + 1


def consumable_features(run: Run, c) -> list[float]:
    d = CONSUMABLES.get(c.key)
    kind = _consumable_kind(c.key)
    lo, hi = d.targets if d is not None else (0, 0)
    sell = max(1, run.item_cost(d.cost) // 2) if d is not None else 0
    planet_level = 0.0
    if d is not None and d.hand_type is not None:
        planet_level = (run.hand_levels.get(d.hand_type, 1) - 1) / 5.0
    return (
        _onehot(kind, ("tarot", "planet", "spectral", "other"))
        + [float(c.edition is Edition.NEGATIVE), sell / 10.0, lo / 5.0, hi / 5.0, planet_level]
    )


VOUCHER_FEATS = 3


def shop_voucher_features(run: Run, key: str) -> list[float]:
    d = VOUCHERS.get(key)
    cost = run.item_cost(d.cost) if d is not None else 10
    tier2 = float(d is not None and d.requires is not None)
    return [cost / 10.0, float(run.can_afford(cost)), tier2]


PACK_FEATS = len(PACK_KINDS) + len(PACK_SIZES) + 2


def pack_features(run: Run, p) -> list[float]:
    return (
        _onehot(p.kind, PACK_KINDS) + _onehot(p.size, PACK_SIZES)
        + [p.cost / 10.0, float(run.can_afford(p.cost))]
    )


def pack_id(vocab: Vocab, p) -> int:
    return vocab.index.get(f"<pack:{p.kind}>", UNK_ID)


BLIND_FEATS = len(BLIND_KINDS) + len(BLIND_STATES) + 3


def blind_size(b: BlindInfo) -> float:
    if b.kind == "small":
        return SMALL_MULT
    if b.kind == "big":
        return BIG_MULT
    boss = BOSSES.get(b.boss_key) if b.boss_key else None
    return boss.size if boss is not None else 2.0


def blind_chips(run: Run, b: BlindInfo) -> int:
    return blind_target(run.ante, blind_size(b), run.scaling, run.blind_size_mult)


def blind_reward(run: Run, b: BlindInfo) -> int:
    if b.kind == "small":
        return run.small_blind_reward
    if b.kind == "big":
        return run.big_blind_reward
    boss = BOSSES.get(b.boss_key) if b.boss_key else None
    return boss.reward if boss is not None else 5


def blind_features(run: Run, i: int, b: BlindInfo) -> list[float]:
    return (
        _onehot(b.kind, BLIND_KINDS) + _onehot(b.state, BLIND_STATES)
        + [float(i == run.blind_index), symlog(blind_chips(run, b)) / 10.0,
           blind_reward(run, b) / 10.0]
    )


DECK_DIM = 52 + len(Enhancement) + len(Edition) + len(Seal) + 1
HAND_LEVEL_DIM = 2 * len(HAND_ORDER)

SCALAR_NAMES = tuple(
    [f"phase_{p.value}" for p in PHASES]
    + ["ante", "blind_index", "money_symlog", "money_lin", "hands", "discards", "hand_size",
       "joker_slots", "n_jokers", "consumable_slots", "n_consumables", "reroll_cost",
       "free_rerolls", "picks_left", "next_target", "round_num", "stake", "interest_cap",
       "discount", "boss_rerolls_left", "deck_size", "win_ante", "clear_prob",
       "clear_prob_present"]
)
N_SCALARS = len(SCALAR_NAMES)

# name -> (max count, feature dim)
ENTITY_TYPES: dict[str, tuple[int, int]] = {
    "joker": (MAX_JOKERS, JOKER_FEATS),
    "consumable": (MAX_CONSUMABLES, CONS_FEATS),
    "shop_card": (MAX_SHOP_CARDS, ITEM_FEATS),
    "shop_voucher": (MAX_SHOP_VOUCHERS, VOUCHER_FEATS),
    "shop_pack": (MAX_SHOP_PACKS, PACK_FEATS),
    "pack_choice": (MAX_PACK_CHOICES, ITEM_FEATS),
    "owned_voucher": (MAX_OWNED_VOUCHERS, 1),
    "tag": (MAX_TAGS, 1),
    "blind": (N_BLINDS, BLIND_FEATS),
}
GLOBAL_VECTORS: dict[str, int] = {"scalars": N_SCALARS, "deck": DECK_DIM,
                                  "hand_levels": HAND_LEVEL_DIM}


def observation_shapes() -> dict[str, tuple[tuple[int, ...], type]]:
    out: dict[str, tuple[tuple[int, ...], type]] = {}
    for name, dim in GLOBAL_VECTORS.items():
        out[name] = ((dim,), np.float32)
    for name, (n, f) in ENTITY_TYPES.items():
        out[f"{name}_ids"] = ((n,), np.int64)
        out[f"{name}_feats"] = ((n, f), np.float32)
        out[f"{name}_mask"] = ((n,), np.int8)
    return out


def observation_space(vocab: Vocab):
    from gymnasium import spaces

    d = {}
    for key, (shape, dtype) in observation_shapes().items():
        if key.endswith("_ids"):
            d[key] = spaces.Box(0, len(vocab) - 1, shape, dtype=np.int64)
        elif key.endswith("_mask"):
            d[key] = spaces.Box(0, 1, shape, dtype=np.int8)
        else:
            d[key] = spaces.Box(-np.inf, np.inf, shape, dtype=np.float32)
    return spaces.Dict(d)


def empty_observation() -> dict[str, np.ndarray]:
    return {k: np.zeros(shape, dtype=dt) for k, (shape, dt) in observation_shapes().items()}


def _fill(obs: dict[str, np.ndarray], name: str, rows: list[tuple[int, list[float]]]) -> None:
    n, _ = ENTITY_TYPES[name]
    for i, (tok, feats) in enumerate(rows[:n]):
        obs[f"{name}_ids"][i] = tok
        obs[f"{name}_feats"][i] = feats
        obs[f"{name}_mask"][i] = 1


def deck_summary(run: Run) -> np.ndarray:
    v = np.zeros(DECK_DIM, dtype=np.float32)
    enh, eds, seals = list(Enhancement), list(Edition), list(Seal)
    base = 52
    for c in run.deck:
        if not c.is_stone:
            v[RANKS.index(c.rank) * 4 + SUITS.index(c.suit)] += 0.5
        if c.enhancement is not None:
            v[base + enh.index(c.enhancement)] += 0.1
        if c.edition is not None:
            v[base + len(enh) + eds.index(c.edition)] += 0.1
        if c.seal is not None:
            v[base + len(enh) + len(eds) + seals.index(c.seal)] += 0.1
    v[-1] = len(run.deck) / 52.0
    return v


def hand_level_vector(run: Run) -> np.ndarray:
    lv = [(run.hand_levels[h] - 1) / 5.0 for h in HAND_ORDER]
    pc = [math.log1p(run.hand_play_counts[h]) / 3.0 for h in HAND_ORDER]
    return np.asarray(lv + pc, dtype=np.float32)


def scalar_vector(run: Run, clear_prob: float | None) -> np.ndarray:
    shop, pack = run.shop, run.pack
    b = run.current_blind
    if run.boss_rerolls < 0:
        boss_left = 1.0
    else:
        boss_left = float(max(0, run.boss_rerolls - run.flags.get("boss_rerolls_used", 0)))
    vals = (
        _onehot(run.phase, PHASES)
        + [
            run.ante / 8.0,
            run.blind_index / 2.0,
            symlog(run.money) / 5.0,
            run.money / 25.0,
            run.hands_per_round / 5.0,
            run.discards_per_round / 5.0,
            run.hand_size / 10.0,
            run.joker_slots / 5.0,
            len(run.jokers) / 5.0,
            run.consumable_slots / 2.0,
            len(run.consumables) / 2.0,
            (shop.reroll_cost / 5.0) if shop is not None else 0.0,
            float(shop.free_rerolls) if shop is not None else 0.0,
            (pack.picks_left / 2.0) if pack is not None and run.phase is Phase.PACK else 0.0,
            symlog(blind_chips(run, b)) / 10.0 if b is not None else 0.0,
            run.round_num / 24.0,
            run.stake / 8.0,
            run.interest_cap / 25.0,
            run.discount,
            boss_left,
            len(run.deck) / 52.0,
            run.win_ante / 8.0,
            clear_prob if clear_prob is not None else 0.0,
            float(clear_prob is not None),
        ]
    )
    return np.asarray(vals, dtype=np.float32)


def encode(run: Run, vocab: Vocab,
           clear_prob_fn: Callable[[Run], float] | None = None) -> dict[str, np.ndarray]:
    obs = empty_observation()
    # The estimate is only defined for an upcoming or current blind.
    clear_prob = None
    if clear_prob_fn is not None and (
        run.phase is Phase.ROUND
        or (run.phase is Phase.BLIND_SELECT and run.current_blind is not None)
    ):
        clear_prob = float(clear_prob_fn(run))
    obs["scalars"][:] = scalar_vector(run, clear_prob)
    obs["deck"][:] = deck_summary(run)
    obs["hand_levels"][:] = hand_level_vector(run)
    _fill(obs, "joker", [(vocab.id(j.key), joker_features(run, j)) for j in run.jokers])
    _fill(obs, "consumable",
          [(vocab.id(c.key), consumable_features(run, c)) for c in run.consumables])
    shop = run.shop
    if shop is not None and run.phase in (Phase.SHOP, Phase.PACK):
        _fill(obs, "shop_card", [(item_id(vocab, it), item_features(run, it)) for it in shop.cards])
        _fill(obs, "shop_voucher",
              [(vocab.id(k), shop_voucher_features(run, k)) for k in shop.vouchers])
        _fill(obs, "shop_pack", [(pack_id(vocab, p), pack_features(run, p)) for p in shop.packs])
    if run.pack is not None and run.phase is Phase.PACK:
        _fill(obs, "pack_choice",
              [(item_id(vocab, it), item_features(run, it)) for it in run.pack.choices])
    _fill(obs, "owned_voucher", [(vocab.id(k), [1.0]) for k in run.vouchers])
    _fill(obs, "tag", [(vocab.id(t.key), [1.0]) for t in run.tags])
    blinds = []
    for i, b in enumerate(run.blinds):
        tok = vocab.id(b.boss_key) if b.kind == "boss" else vocab.id(b.tag_key)
        blinds.append((tok, blind_features(run, i, b)))
    _fill(obs, "blind", blinds)
    return obs
