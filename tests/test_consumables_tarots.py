"""Tarot cards, exercised through step(UseConsumable) in a real round."""

from collections import Counter

import pytest

from balatro import actions as A
from balatro.cards import Edition, Enhancement, Rank, Seal, Suit, cards
from balatro.engine import IllegalAction, legal_actions, new_run, step, use_consumable
from balatro.registry import (
    BOSSES,
    CONSUMABLES,
    JOKERS,
    BossDef,
    ConsumableDef,
    ConsumableKind,
    Rarity,
)

TAROT_KEYS = [
    "c_fool", "c_magician", "c_high_priestess", "c_empress", "c_emperor", "c_hierophant",
    "c_lovers", "c_chariot", "c_justice", "c_hermit", "c_wheel_of_fortune", "c_strength",
    "c_hanged_man", "c_death", "c_temperance", "c_devil", "c_tower", "c_star", "c_moon",
    "c_sun", "c_world", "c_judgement",
]


def in_round(hand=None, jokers=(), seed=1):
    run = new_run(seed=seed, jokers=list(jokers))
    step(run, A.SelectBlind())
    if hand is not None:
        set_hand(run, hand)
    return run


def set_hand(run, spec):
    """Replace the hand with ``spec`` cards, keeping the deck consistent."""
    r = run.round
    old = {c.uid for c in r.hand}
    run.deck = [c for c in run.deck if c.uid not in old]
    new = cards(spec)
    run.deck.extend(new)
    r.hand = new
    return new


def use(run, key, targets=()):
    run.add_consumable(key, force=True)
    i = len(run.consumables) - 1
    step(run, A.UseConsumable(i, tuple(targets)))


def usable(run, key):
    return any(isinstance(a, A.UseConsumable) and run.consumables[a.index].key == key
               for a in legal_actions(run))


def test_all_tarots_registered_with_cost_and_kind():
    tarots = {k for k, d in CONSUMABLES.items() if d.kind is ConsumableKind.TAROT}
    assert set(TAROT_KEYS) <= tarots
    for k in TAROT_KEYS:
        d = CONSUMABLES[k]
        assert d.cost == 3 and not d.hidden
    assert CONSUMABLES["c_death"].targets == (2, 2)
    assert CONSUMABLES["c_star"].targets == (1, 3)
    assert CONSUMABLES["c_magician"].targets == (1, 2)
    assert CONSUMABLES["c_lovers"].targets == (1, 1)
    assert CONSUMABLES["c_hermit"].targets == (0, 0)


@pytest.mark.parametrize(
    "key,n,enh",
    [
        ("c_magician", 2, Enhancement.LUCKY),
        ("c_empress", 2, Enhancement.MULT),
        ("c_hierophant", 2, Enhancement.BONUS),
        ("c_lovers", 1, Enhancement.WILD),
        ("c_chariot", 1, Enhancement.STEEL),
        ("c_justice", 1, Enhancement.GLASS),
        ("c_devil", 1, Enhancement.GOLD),
        ("c_tower", 1, Enhancement.STONE),
    ],
)
def test_enhancement_tarots(key, n, enh):
    run = in_round("2S 3S 4S 5S 6S 7S 8S 9S")
    hand = list(run.round.hand)
    use(run, key, range(n))
    assert [c.enhancement for c in hand] == [enh] * n + [None] * (8 - n)
    assert len(run.deck) == 52 and len(run.round.hand) == 8
    # One more target than allowed is illegal.
    run.add_consumable(key, force=True)
    with pytest.raises(IllegalAction):
        step(run, A.UseConsumable(len(run.consumables) - 1, tuple(range(n + 1))))


@pytest.mark.parametrize(
    "key,suit",
    [("c_star", Suit.DIAMONDS), ("c_moon", Suit.CLUBS), ("c_sun", Suit.HEARTS),
     ("c_world", Suit.SPADES)],
)
def test_suit_tarots(key, suit):
    other = Suit.HEARTS if suit is not Suit.HEARTS else Suit.SPADES
    run = in_round(" ".join(f"{r}{other.value}" for r in "2345678") + " 9" + other.value)
    hand = list(run.round.hand)
    use(run, key, (0, 2, 5))
    assert [c.suit is suit for c in hand] == [True, False, True, False, False, True, False, False]


def test_suits_change_flush_detection():
    run = in_round("2H 4H 6H 8S TS KC 3D 5D")
    use(run, "c_world", (0, 1, 2))
    info = step(run, A.PlayHand((0, 1, 2, 3, 4)))
    assert info["hand"].value == "Flush"


def test_strength_raises_rank_and_wraps_ace():
    run = in_round("KS AH 2C 3C 4C 5C 6C 7C")
    hand = list(run.round.hand)
    use(run, "c_strength", (0, 1))
    assert hand[0].rank is Rank.ACE and hand[1].rank is Rank.TWO
    assert hand[2].rank is Rank.TWO


def test_hanged_man_destroys_two_cards():
    run = in_round("2S 3S 4S 5S 6S 7S 8S 9S")
    doomed = run.round.hand[:2]
    use(run, "c_hanged_man", (0, 1))
    assert len(run.deck) == 50 and len(run.round.hand) == 6
    assert not any(c in run.deck for c in doomed)


def test_death_turns_left_card_into_right_card():
    run = in_round("2S KH 4S 5S 6S 7S 8S 9S")
    left, right = run.round.hand[0], run.round.hand[1]
    right.enhancement, right.edition, right.seal, right.perma_bonus = (
        Enhancement.GLASS, Edition.FOIL, Seal.RED, 5)
    uid = left.uid
    use(run, "c_death", (0, 1))
    assert (left.rank, left.suit, left.enhancement, left.edition, left.seal, left.perma_bonus) == (
        Rank.KING, Suit.HEARTS, Enhancement.GLASS, Edition.FOIL, Seal.RED, 5)
    assert left.uid == uid and len(run.deck) == 52
    # The right card is unchanged and the cards stay distinct objects.
    assert right.rank is Rank.KING and left is not right


def test_death_uses_hand_order_not_selection_order():
    run = in_round("2S KH 4S 5S 6S 7S 8S 9S")
    run.add_consumable("c_death", force=True)
    use_consumable(run, 0, (1, 0))  # selection order reversed
    assert run.round.hand[0].rank is Rank.KING and run.round.hand[1].rank is Rank.KING


def test_hermit_doubles_money_capped_at_20_and_not_in_debt():
    run = in_round()
    run.money = 7
    use(run, "c_hermit")
    assert run.money == 14
    run.money = 30
    use(run, "c_hermit")
    assert run.money == 50
    run.money = -5
    use(run, "c_hermit")
    assert run.money == -5


def test_temperance_pays_joker_sell_values_capped_at_50():
    run = in_round(jokers=["j_joker", "j_baron"])  # sell 1 + 4
    run.money = 0
    use(run, "c_temperance")
    assert run.money == 5
    run.jokers[0].extra_sell_value = 100
    use(run, "c_temperance")
    assert run.money == 55
    empty = in_round()
    empty.money = 0
    use(empty, "c_temperance")
    assert empty.money == 0


def test_fool_copies_last_tarot_and_needs_one():
    run = in_round()
    run.add_consumable("c_fool")
    assert not usable(run, "c_fool")  # nothing used yet
    run.consumables.clear()
    use(run, "c_hermit")
    assert run.flags["last_tarot_or_planet"] == "c_hermit"
    use(run, "c_fool")
    assert [c.key for c in run.consumables] == ["c_hermit"]
    # The Fool does not overwrite the last-used card.
    assert run.flags["last_tarot_or_planet"] == "c_hermit"
    run.flags["last_tarot_or_planet"] = "c_fool"
    run.consumables.clear()
    run.add_consumable("c_fool")
    assert not usable(run, "c_fool")


def test_fool_uses_freed_slot_when_area_full():
    run = in_round()
    run.flags["last_tarot_or_planet"] = "c_strength"
    run.add_consumable("c_hermit")
    run.add_consumable("c_fool")
    assert len(run.consumables) == run.consumable_slots == 2
    use_consumable(run, 1, ())
    assert [c.key for c in run.consumables] == ["c_hermit", "c_strength"]


class _TestPlanet(ConsumableDef):
    kind = ConsumableKind.PLANET
    cost = 3

    def __init__(self, key):
        self.key = key
        self.name = key

    def use(self, run, targets):
        pass


def test_high_priestess_creates_up_to_two_planets(monkeypatch):
    for k in ("c_test_planet_a", "c_test_planet_b", "c_test_planet_c"):
        monkeypatch.setitem(CONSUMABLES, k, _TestPlanet(k))
    run = in_round()
    use(run, "c_high_priestess")
    keys = [c.key for c in run.consumables]
    assert len(keys) == 2 and len(set(keys)) == 2
    assert all(CONSUMABLES[k].kind is ConsumableKind.PLANET for k in keys)
    # With one other card held, only the High Priestess's own slot is free.
    run.consumables.clear()
    run.add_consumable("c_hermit")
    use(run, "c_high_priestess")
    assert len(run.consumables) == 2 and run.consumables[0].key == "c_hermit"
    assert CONSUMABLES[run.consumables[1].key].kind is ConsumableKind.PLANET


def test_emperor_creates_two_distinct_tarots():
    run = in_round()
    use(run, "c_emperor")
    keys = [c.key for c in run.consumables]
    assert len(keys) == 2 and len(set(keys)) == 2
    assert all(CONSUMABLES[k].kind is ConsumableKind.TAROT for k in keys)


def test_emperor_room_rules():
    run = in_round()
    run.add_consumable("c_hermit")
    run.add_consumable("c_hermit")
    # Used from outside the consumable area (e.g. a pack) with no free slot.
    assert not CONSUMABLES["c_emperor"].can_use(run, [])
    # From the area, its own slot frees up: one tarot is created.
    run.consumables.pop()
    run.add_consumable("c_emperor")
    use_consumable(run, 1, ())
    assert len(run.consumables) == 2 and run.consumables[0].key == "c_hermit"
    assert CONSUMABLES[run.consumables[1].key].kind is ConsumableKind.TAROT


def test_wheel_of_fortune_hit_rate_and_edition_weights():
    run = in_round(jokers=["j_joker"])
    wheel = CONSUMABLES["c_wheel_of_fortune"]
    joker = run.jokers[0]
    hits = Counter()
    for _ in range(2000):
        joker.edition = None
        wheel.use(run, [])
        hits[joker.edition] += 1
    assert set(hits) <= {None, Edition.FOIL, Edition.HOLO, Edition.POLYCHROME}
    assert 400 <= 2000 - hits[None] <= 600  # 1 in 4
    hit = 2000 - hits[None]
    assert hits[Edition.FOIL] > hits[Edition.HOLO] > hits[Edition.POLYCHROME] > 0
    assert 0.40 < hits[Edition.FOIL] / hit < 0.60


def test_wheel_of_fortune_uses_run_chance(monkeypatch):
    run = in_round(jokers=["j_joker", "j_baron"])
    run.jokers[1].edition = Edition.HOLO
    seen = []

    def fake_chance(stream, n, d):
        seen.append((stream, n, d))
        return True

    monkeypatch.setattr(run, "chance", fake_chance)
    use(run, "c_wheel_of_fortune")
    assert seen == [("wheel_of_fortune", 1, 4)]
    assert run.jokers[0].edition in (Edition.FOIL, Edition.HOLO, Edition.POLYCHROME)
    assert run.jokers[1].edition is Edition.HOLO
    # Every joker has an edition now: the Wheel can't be used.
    run.add_consumable("c_wheel_of_fortune")
    assert not usable(run, "c_wheel_of_fortune")


def test_wheel_of_fortune_miss_does_nothing(monkeypatch):
    run = in_round(jokers=["j_joker"])
    monkeypatch.setattr(run, "chance", lambda *a: False)
    use(run, "c_wheel_of_fortune")
    assert run.jokers[0].edition is None
    assert run.flags["consumables_used"]["tarot"] == 1


def test_judgement_creates_joker_and_needs_room():
    run = in_round()
    use(run, "c_judgement")
    assert len(run.jokers) == 1
    assert JOKERS[run.jokers[0].key].rarity in (Rarity.COMMON, Rarity.UNCOMMON, Rarity.RARE)
    assert not (run.jokers[0].eternal or run.jokers[0].rental or run.jokers[0].perishable)
    full = in_round(jokers=["j_joker"] * 5)
    full.add_consumable("c_judgement")
    assert not usable(full, "c_judgement")


class _HeartsBoss(BossDef):
    key = "bl_test_hearts"
    name = "Test Hearts Boss"

    def debuffs_card(self, run, card):
        return card.suit is Suit.HEARTS


def test_suit_change_refreshes_boss_debuffs(monkeypatch):
    monkeypatch.setitem(BOSSES, "bl_test_hearts", _HeartsBoss())
    run = in_round("2S 3S 4S 5S 6S 7S 8S 9S")
    run.round.blind.boss_key = "bl_test_hearts"
    run.round.boss_active = True
    card = run.round.hand[0]
    use(run, "c_sun", (0,))
    assert card.suit is Suit.HEARTS and card.debuffed
    use(run, "c_world", (0,))
    assert not card.debuffed
