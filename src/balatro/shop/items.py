"""Shop item generation and pricing: main-row cards, editions, stickers,
playing cards, booster-pack slots and the voucher of the ante.

Odds follow Balatro 1.0.1 (``create_card_for_shop`` / ``poll_edition``)."""

from __future__ import annotations

from collections.abc import Iterable

from .. import pools
from ..cards import Card, Edition, Enhancement, Rank, Suit
from ..registry import CONSUMABLES, JOKERS, VOUCHERS, ConsumableKind, Rarity
from ..state import PackItem, Run, ShopItem

EDITION_SURCHARGE = {
    Edition.FOIL: 2,
    Edition.HOLO: 3,
    Edition.POLYCHROME: 5,
    Edition.NEGATIVE: 5,
}

# RULE-UNSURE: shop playing cards (Magic Trick) cost $1 before edition
# surcharge, enhanced or not.
PLAYING_CARD_BASE_COST = 1
PACK_BASE_COST = {"normal": 4, "jumbo": 6, "mega": 8}

# (cards shown, picks) by pack kind and size.
PACK_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "arcana": {"normal": (3, 1), "jumbo": (5, 1), "mega": (5, 2)},
    "celestial": {"normal": (3, 1), "jumbo": (5, 1), "mega": (5, 2)},
    "standard": {"normal": (3, 1), "jumbo": (5, 1), "mega": (5, 2)},
    "spectral": {"normal": (2, 1), "jumbo": (4, 1), "mega": (4, 2)},
    "buffoon": {"normal": (2, 1), "jumbo": (4, 1), "mega": (4, 2)},
}

# Shop weights: the game has several art variants per pack (e.g. four normal
# Arcana packs at weight 1 each); these are the summed weights per (kind, size).
PACK_WEIGHTS: list[tuple[str, str, float]] = [
    ("arcana", "normal", 4.0), ("arcana", "jumbo", 2.0), ("arcana", "mega", 0.5),
    ("celestial", "normal", 4.0), ("celestial", "jumbo", 2.0), ("celestial", "mega", 0.5),
    ("standard", "normal", 4.0), ("standard", "jumbo", 2.0), ("standard", "mega", 0.5),
    ("buffoon", "normal", 1.2), ("buffoon", "jumbo", 0.6), ("buffoon", "mega", 0.15),
    ("spectral", "normal", 0.6), ("spectral", "jumbo", 0.3), ("spectral", "mega", 0.07),
]

KIND_BY_NAME = {k.value: k for k in ConsumableKind}


# ---------------------------------------------------------------------------
# Editions and stickers
# ---------------------------------------------------------------------------


def poll_edition(run: Run, stream: str, mod: float = 1.0, *, no_negative: bool = False
                 ) -> Edition | None:
    """The game's ``poll_edition``: at mod 1 and edition_rate 1 this is
    negative 0.3%, polychrome 0.3%, holo 1.4%, foil 2%. ``run.edition_rate``
    (Hone, Glow Up) scales everything but negative."""
    x = run.rng.random(stream)
    rate = run.edition_rate
    if not no_negative and x > 1 - 0.003 * mod:
        return Edition.NEGATIVE
    if x > 1 - 0.006 * rate * mod:
        return Edition.POLYCHROME
    if x > 1 - 0.02 * rate * mod:
        return Edition.HOLO
    if x > 1 - 0.04 * rate * mod:
        return Edition.FOIL
    return None


def roll_stickers(run: Run, item: ShopItem, stream: str) -> None:
    """Stake stickers on a shop/pack joker. One roll picks eternal (top
    ``eternal`` odds) or perishable (the next ``perishable`` odds), so they never
    stack; an incompatible joker just gets nothing. Rental rolls separately."""
    odds = run.sticker_odds
    eternal = odds.get("eternal", 0.0)
    perishable = odds.get("perishable", 0.0)
    defn = JOKERS[item.key]
    x = run.rng.random(stream + "_eternal_perishable")
    if x < eternal:
        item.eternal = defn.eternal_compatible
    elif x < eternal + perishable:
        item.perishable = defn.perishable_compatible
    if run.rng.random(stream + "_rental") < odds.get("rental", 0.0):
        item.rental = True


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


def base_cost(item: ShopItem) -> int:
    if item.kind == "joker":
        cost = JOKERS[item.key].cost
    elif item.kind == "consumable":
        cost = CONSUMABLES[item.key].cost
    else:
        cost = PLAYING_CARD_BASE_COST
    edition = item.card.edition if item.kind == "card" and item.card is not None else item.edition
    return cost + EDITION_SURCHARGE.get(edition, 0)


def list_price(run: Run, item: ShopItem) -> int:
    """Price when the item is created: base + edition, then the voucher
    discount. Rental jokers cost $1."""
    if item.rental:
        return 1
    # Discount rounding follows the game: floor((x + 0.5) * (1 - d)), min $1.
    return run.item_cost(base_cost(item))


def is_planet(item: ShopItem) -> bool:
    return item.kind == "consumable" and CONSUMABLES[item.key].kind is ConsumableKind.PLANET


def price(run: Run, item: ShopItem) -> int:
    """What buying the item costs now. Astronomer is checked live, so buying
    it makes planets already on sale free."""
    if is_planet(item) and "astronomer" in run.flag_set():
        return 0
    return item.cost


def pack_price(run: Run, pack: PackItem) -> int:
    if pack.kind == "celestial" and "astronomer" in run.flag_set():
        return 0
    return pack.cost


def voucher_price(run: Run, key: str) -> int:
    return run.item_cost(VOUCHERS[key].cost)


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------


def joker_item(run: Run, stream: str, exclude: Iterable[str] = (),
               rarity: Rarity | None = None) -> ShopItem | None:
    key = pools.pick_joker_key(run, rarity, stream, exclude)
    if key is None:
        return None
    item = ShopItem(kind="joker", key=key, edition=poll_edition(run, stream + "_edition"))
    # Shop and Buffoon-pack jokers both roll stake stickers, as in the game.
    roll_stickers(run, item, stream)
    item.cost = list_price(run, item)
    return item


def consumable_item(run: Run, kind: ConsumableKind, stream: str,
                    exclude: Iterable[str] = ()) -> ShopItem | None:
    key = pools.pick_consumable_key(run, kind, stream, exclude)
    if key is None:
        return None
    item = ShopItem(kind="consumable", key=key)
    item.cost = list_price(run, item)
    return item


def random_playing_card(run: Run, stream: str, *, enhanced: bool) -> Card:
    card = Card(run.rng.choice(stream + "_rank", list(Rank)),
                run.rng.choice(stream + "_suit", list(Suit)))
    if enhanced:
        card.enhancement = run.rng.choice(stream + "_enhancement", list(Enhancement))
    return card


def illusion_active(run: Run) -> bool:
    return run.playing_card_editions or run.has_voucher("v_illusion")


def shop_playing_card_item(run: Run) -> ShopItem:
    """Magic Trick card. With Illusion: 40% enhanced and 20% with an edition
    (foil 50%, holo 35%, polychrome 15%)."""
    illusion = illusion_active(run)
    enhanced = illusion and run.rng.random("illusion_enhanced") > 0.6
    card = random_playing_card(run, "shop_card", enhanced=enhanced)
    if illusion and run.rng.random("illusion_edition") > 0.8:
        x = run.rng.random("illusion_edition_type")
        if x > 0.85:
            card.edition = Edition.POLYCHROME
        elif x > 0.5:
            card.edition = Edition.HOLO
        else:
            card.edition = Edition.FOIL
    item = ShopItem(kind="card", card=card)
    item.cost = list_price(run, item)
    return item


def playing_card_rate(run: Run) -> float:
    # The voucher normally sets the rate; fall back for Magic Trick's 4.
    if run.playing_card_rate:
        return run.playing_card_rate
    return 4.0 if run.has_voucher("v_magic_trick") else 0.0


def main_row_item(run: Run, exclude: Iterable[str] = ()) -> ShopItem | None:
    """One main-row item: type by the Run rates, then the card."""
    rates = [
        ("joker", run.joker_rate),
        ("tarot", run.tarot_rate),
        ("planet", run.planet_rate),
        ("card", playing_card_rate(run)),
        ("spectral", run.spectral_rate),
    ]
    total = sum(r for _, r in rates)
    if total <= 0:
        return None
    x = run.rng.random("shop_type") * total
    kind = rates[-1][0]
    for name, r in rates:
        if x < r:
            kind = name
            break
        x -= r
    if kind == "card":
        return shop_playing_card_item(run)
    if kind != "joker":
        item = consumable_item(run, KIND_BY_NAME[kind], "shop_" + kind, exclude)
        if item is not None:
            return item
        # RULE-UNSURE: an empty consumable pool (content not loaded) falls
        # back to a joker; the real game always has a fallback card.
    return joker_item(run, "shop_joker", exclude)


def main_row(run: Run) -> list[ShopItem]:
    items: list[ShopItem] = []
    for _ in range(run.shop_slots):
        item = main_row_item(run, [i.key for i in items if i.key])
        if item is not None:
            items.append(item)
    return items


# ---------------------------------------------------------------------------
# Packs and vouchers
# ---------------------------------------------------------------------------


def make_pack(run: Run, kind: str, size: str = "normal") -> PackItem:
    return PackItem(kind=kind, size=size, cost=run.item_cost(PACK_BASE_COST[size]))


def random_pack(run: Run) -> PackItem:
    total = sum(w for _, _, w in PACK_WEIGHTS)
    x = run.rng.random("shop_pack") * total
    for kind, size, w in PACK_WEIGHTS:
        if x < w:
            return make_pack(run, kind, size)
        x -= w
    kind, size, _ = PACK_WEIGHTS[-1]
    return make_pack(run, kind, size)


FIRST_BUFFOON_FLAG = "shop_first_buffoon_given"


def shop_packs(run: Run) -> list[PackItem]:
    """``run.booster_slots`` packs; the first shop of a run leads with a
    normal Buffoon Pack."""
    packs: list[PackItem] = []
    for _ in range(run.booster_slots):
        if not run.flags.get(FIRST_BUFFOON_FLAG):
            run.flags[FIRST_BUFFOON_FLAG] = True
            packs.append(make_pack(run, "buffoon", "normal"))
        else:
            packs.append(random_pack(run))
    return packs


VOUCHER_ANTE_FLAG = "shop_voucher_ante"
VOUCHERS_FLAG = "shop_vouchers"


def ante_vouchers(run: Run) -> list[str]:
    """The voucher(s) of this ante: rolled at the first shop of each ante and
    kept until bought. Returns the run's live list (buying removes from it)."""
    # Keyed on bosses defeated, not the ante number: Hieroglyph/Petroglyph
    # lower the ante but do not grant a fresh voucher.
    epoch = run.flags.get("bosses_defeated", 0)
    if run.flags.get(VOUCHER_ANTE_FLAG) != epoch:
        # RULE-UNSURE: with voucher_slots > 1 each slot rolls a distinct voucher.
        keys: list[str] = []
        for _ in range(run.voucher_slots):
            key = pools.random_voucher_key(run, "voucher", exclude=keys)
            if key is not None:
                keys.append(key)
        run.flags[VOUCHER_ANTE_FLAG] = epoch
        run.flags[VOUCHERS_FLAG] = keys
    live = run.flags[VOUCHERS_FLAG]
    live[:] = [k for k in live if k not in run.vouchers]
    return live
