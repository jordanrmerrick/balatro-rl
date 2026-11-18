"""Spectral cards, exercised through step(UseConsumable) in a real round."""

from collections import Counter

import pytest

from balatro import actions as A
from balatro.cards import Edition, Enhancement, Rank, Seal, Suit, cards
from balatro.engine import legal_actions, new_run, step
from balatro.hands import HAND_ORDER
from balatro.registry import CONSUMABLES, JOKERS, ConsumableKind, JokerDef, Rarity

SPECTRAL_KEYS = [
    "c_familiar", "c_grim", "c_incantation", "c_talisman", "c_aura", "c_wraith", "c_sigil",
    "c_ouija", "c_ectoplasm", "c_immolate", "c_ankh", "c_deja_vu", "c_hex", "c_trance",
    "c_medium", "c_cryptid", "c_soul", "c_black_hole",
]

HAND8 = "2S 3H 4C 5D 6S 7H 8C 9D"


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
    step(run, A.UseConsumable(len(run.consumables) - 1, tuple(targets)))


def usable(run, key):
    return any(isinstance(a, A.UseConsumable) and run.consumables[a.index].key == key
               for a in legal_actions(run))


def test_all_spectrals_registered_with_cost_kind_and_hidden():
    for k in SPECTRAL_KEYS:
        d = CONSUMABLES[k]
        assert d.kind is ConsumableKind.SPECTRAL and d.cost == 4
        assert d.hidden == (k in ("c_soul", "c_black_hole"))
    spectral = {k for k, d in CONSUMABLES.items() if d.kind is ConsumableKind.SPECTRAL}
    assert set(SPECTRAL_KEYS) <= spectral
    for k in ("c_talisman", "c_aura", "c_deja_vu", "c_trance", "c_medium", "c_cryptid"):
        assert CONSUMABLES[k].targets == (1, 1)


@pytest.mark.parametrize(
    "key,count,ranks",
    [
        ("c_familiar", 3, {Rank.JACK, Rank.QUEEN, Rank.KING}),
        ("c_grim", 2, {Rank.ACE}),
        ("c_incantation", 4, {Rank(r) for r in range(2, 11)}),
    ],
)
def test_destroy_one_and_add_enhanced_cards_to_hand(key, count, ranks):
    run = in_round("AS AH AC AD KS KH KC KD")
    old = list(run.round.hand)
    use(run, key)
    hand = run.round.hand
    assert len(hand) == 8 - 1 + count
    assert len(run.deck) == 52 - 1 + count
    assert sum(1 for c in old if c in hand) == 7
    new = [c for c in hand if c not in old]
    assert len(new) == count
    assert all(c.rank in ranks for c in new)
    assert all(c.enhancement is not None and c.enhancement is not Enhancement.STONE for c in new)
    assert all(c in run.deck for c in new)


def test_hand_spectrals_need_two_cards_in_hand():
    run = in_round("AS")
    for key in ("c_familiar", "c_grim", "c_incantation", "c_sigil", "c_ouija", "c_immolate"):
        run.add_consumable(key, force=True)
        assert not usable(run, key)
        run.consumables.clear()


@pytest.mark.parametrize(
    "key,seal",
    [("c_talisman", Seal.GOLD), ("c_deja_vu", Seal.RED), ("c_trance", Seal.BLUE),
     ("c_medium", Seal.PURPLE)],
)
def test_seal_spectrals(key, seal):
    run = in_round(HAND8)
    hand = list(run.round.hand)
    hand[3].seal = Seal.GOLD if seal is not Seal.GOLD else Seal.RED
    use(run, key, (3,))
    assert hand[3].seal is seal
    assert [c.seal for i, c in enumerate(hand) if i != 3] == [None] * 7


def test_talisman_gold_seal_pays_when_scored():
    run = in_round(HAND8)
    use(run, "c_talisman", (0,))
    money = run.money
    step(run, A.PlayHand((0,)))
    assert run.money == money + 3


def test_aura_adds_edition_to_one_card():
    run = in_round(HAND8)
    card = run.round.hand[2]
    use(run, "c_aura", (2,))
    assert card.edition in (Edition.FOIL, Edition.HOLO, Edition.POLYCHROME)
    # A card that already has an edition can't be targeted.
    run.add_consumable("c_aura")
    assert not CONSUMABLES["c_aura"].can_use(run, [card])
    assert all(a.targets != (2,) for a in legal_actions(run)
               if isinstance(a, A.UseConsumable))


def test_aura_edition_weights():
    run = in_round(HAND8)
    card = run.round.hand[0]
    seen = Counter()
    for _ in range(2000):
        card.edition = None
        CONSUMABLES["c_aura"].use(run, [card])
        seen[card.edition] += 1
    assert set(seen) == {Edition.FOIL, Edition.HOLO, Edition.POLYCHROME}
    assert 900 < seen[Edition.FOIL] < 1100
    assert 600 < seen[Edition.HOLO] < 800
    assert 220 < seen[Edition.POLYCHROME] < 380


def test_wraith_creates_rare_joker_and_zeroes_money():
    run = in_round()
    run.money = 37
    use(run, "c_wraith")
    assert run.money == 0
    assert len(run.jokers) == 1 and JOKERS[run.jokers[0].key].rarity is Rarity.RARE
    run.money = -10
    use(run, "c_wraith")
    assert run.money == 0 and len(run.jokers) == 2


def test_wraith_needs_joker_room():
    run = in_round(jokers=["j_joker"] * 5)
    run.add_consumable("c_wraith")
    assert not usable(run, "c_wraith")


def test_sigil_converts_hand_to_one_suit():
    run = in_round(HAND8)
    before = Counter(c.suit for c in run.round.draw_pile)
    use(run, "c_sigil")
    suits = {c.suit for c in run.round.hand}
    assert len(suits) == 1
    assert len(run.round.hand) == 8 and len(run.deck) == 52
    # Cards outside the hand are untouched.
    assert Counter(c.suit for c in run.round.draw_pile) == before


def test_ouija_converts_hand_to_one_rank_and_costs_hand_size():
    run = in_round(HAND8)
    use(run, "c_ouija")
    ranks = {c.rank for c in run.round.hand}
    assert len(ranks) == 1
    assert run.base_hand_size == 7 and run.hand_size == 7
    step(run, A.PlayHand((0,)))
    assert len(run.round.hand) == 7


def test_ectoplasm_negative_and_growing_hand_size_penalty():
    run = in_round(jokers=["j_joker", "j_baron"])
    run.jokers[1].edition = Edition.FOIL
    use(run, "c_ectoplasm")
    assert run.jokers[0].edition is Edition.NEGATIVE
    assert run.jokers[1].edition is Edition.FOIL
    assert run.hand_size == 7 and run.joker_slots == 6
    run.jokers[1].edition = None
    use(run, "c_ectoplasm")
    assert run.jokers[1].edition is Edition.NEGATIVE
    assert run.hand_size == 5  # -1 then -2
    run.add_consumable("c_ectoplasm")
    assert not usable(run, "c_ectoplasm")  # no editionless joker left


def test_immolate_destroys_five_and_pays_20():
    run = in_round(HAND8)
    run.money = 4
    use(run, "c_immolate")
    assert len(run.round.hand) == 3 and len(run.deck) == 47
    assert run.money == 24


def test_ankh_copies_one_joker_strips_negative_keeps_state():
    run = in_round(jokers=["j_ride_the_bus"])
    bus = run.jokers[0]
    bus.edition = Edition.NEGATIVE
    bus.state["mult"] = 3
    use(run, "c_ankh")
    assert [j.key for j in run.jokers] == ["j_ride_the_bus", "j_ride_the_bus"]
    dup = run.jokers[1]
    assert dup is not bus and dup.edition is None and dup.state == {"mult": 3}
    assert dup.state is not bus.state


def test_ankh_destroys_others_but_not_eternal():
    run = in_round(jokers=["j_joker", "j_hack", "j_baron"])
    run.jokers[1].eternal = True
    use(run, "c_ankh")
    keys = Counter(j.key for j in run.jokers)
    assert "j_hack" in keys  # eternal survives
    chosen = [k for k, n in keys.items() if n == 2]
    assert len(chosen) == 1
    assert sum(keys.values()) == (3 if chosen[0] != "j_hack" else 2)
    assert set(keys) == {"j_hack", chosen[0]}


def test_ankh_needs_a_joker_but_works_with_full_slots():
    run = in_round()
    run.add_consumable("c_ankh")
    assert not usable(run, "c_ankh")
    # Full slots are fine: the other jokers are destroyed before the copy.
    full = in_round(jokers=["j_joker", "j_baron", "j_hack", "j_jolly_joker", "j_greedy_joker"])
    full.add_consumable("c_ankh")
    assert usable(full, "c_ankh")
    use(full, "c_ankh")
    assert len(full.jokers) == 2 and full.jokers[0].key == full.jokers[1].key


def test_hex_polychromes_one_and_destroys_rest_except_eternal():
    run = in_round(jokers=["j_joker", "j_baron", "j_hack"])
    run.jokers[1].eternal = True
    run.jokers[2].edition = Edition.FOIL  # not eligible, and destroyed
    use(run, "c_hex")
    keys = {j.key: j for j in run.jokers}
    assert "j_hack" not in keys and "j_baron" in keys
    poly = [j for j in run.jokers if j.edition is Edition.POLYCHROME]
    assert len(poly) == 1 and poly[0].key in ("j_joker", "j_baron")
    assert len(run.jokers) == (1 if poly[0].key == "j_baron" else 2)


def test_hex_needs_editionless_joker():
    run = in_round(jokers=["j_joker"])
    run.jokers[0].edition = Edition.HOLO
    run.add_consumable("c_hex")
    assert not usable(run, "c_hex")


def test_cryptid_adds_two_copies_to_hand_and_deck():
    run = in_round(HAND8)
    src = run.round.hand[4]
    src.enhancement, src.edition, src.seal, src.perma_bonus = (
        Enhancement.STEEL, Edition.HOLO, Seal.RED, 7)
    use(run, "c_cryptid", (4,))
    assert len(run.round.hand) == 10 and len(run.deck) == 54
    copies = run.round.hand[8:]
    for c in copies:
        assert c.uid != src.uid
        assert (c.rank, c.suit, c.enhancement, c.edition, c.seal, c.perma_bonus) == (
            Rank.SIX, Suit.SPADES, Enhancement.STEEL, Edition.HOLO, Seal.RED, 7)


class _TestLegendary(JokerDef):
    key = "j_test_legendary"
    name = "Test Legendary"
    rarity = Rarity.LEGENDARY
    cost = 20


def test_soul_creates_legendary(monkeypatch):
    monkeypatch.setitem(JOKERS, "j_test_legendary", _TestLegendary())
    run = in_round()
    use(run, "c_soul")
    assert len(run.jokers) == 1 and JOKERS[run.jokers[0].key].rarity is Rarity.LEGENDARY
    full = in_round(jokers=["j_joker"] * 5)
    full.add_consumable("c_soul")
    assert not usable(full, "c_soul")


def test_black_hole_levels_every_hand():
    run = in_round()
    run.hand_levels[HAND_ORDER[0]] = 3
    use(run, "c_black_hole")
    assert run.hand_levels[HAND_ORDER[0]] == 4
    assert all(run.hand_levels[h] == 2 for h in HAND_ORDER[1:])
    assert run.flags["consumables_used"]["spectral"] == 1
    assert "last_tarot_or_planet" not in run.flags


def test_spectrals_never_offered_hidden():
    from balatro.pools import random_consumable_key

    run = in_round()
    seen = {random_consumable_key(run, ConsumableKind.SPECTRAL, "t") for _ in range(300)}
    assert "c_soul" not in seen and "c_black_hole" not in seen
    assert len(seen) == 16
