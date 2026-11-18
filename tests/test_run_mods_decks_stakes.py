"""Decks and stakes, through new_run."""

from collections import Counter

import pytest

from balatro import actions as A
from balatro.cards import FACE_RANKS, Suit, cards
from balatro.engine import new_run, step
from balatro.registry import (
    CONSUMABLES,
    DECKS,
    STAKES,
    TAGS,
    VOUCHERS,
    ConsumableDef,
    ConsumableKind,
    VoucherDef,
)
from balatro.scoring import score_hand

ALL_DECKS = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
]


def start(run):
    step(run, A.SelectBlind())
    return run.round


def test_deck_registry():
    assert sorted(DECKS) == sorted(ALL_DECKS)


def test_baseline_deck_has_no_effects():
    r = start(new_run(seed=1))
    assert (r.hands_left, r.discards_left, len(r.hand)) == (4, 3, 8)


def test_red_blue_black_painted():
    r = start(new_run(seed=1, deck="b_red"))
    assert (r.hands_left, r.discards_left) == (4, 4)
    r = start(new_run(seed=1, deck="b_blue"))
    assert (r.hands_left, r.discards_left) == (5, 3)
    run = new_run(seed=1, deck="b_black")
    assert run.joker_slots == 6 and start(run).hands_left == 3
    run = new_run(seed=1, deck="b_painted")
    assert run.joker_slots == 4 and len(start(run).hand) == 10


def test_yellow_deck_money():
    assert new_run(seed=1, deck="b_yellow").money == 14


def test_green_deck_cash_out():
    run = new_run(seed=1, deck="b_green")
    run.money = 30
    start(run)
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    cash = run.flags["last_cashout"]
    assert cash["hands"] == 3 * 2 and cash["discards"] == 3 * 1 and cash["interest"] == 0
    assert run.money == 30 + 3 + 6 + 3


def test_abandoned_checkered_erratic_cards():
    deck = new_run(seed=1, deck="b_abandoned").deck
    assert len(deck) == 40 and not any(c.rank in FACE_RANKS for c in deck)
    deck = new_run(seed=1, deck="b_checkered").deck
    assert Counter(c.suit for c in deck) == {Suit.SPADES: 26, Suit.HEARTS: 26}
    assert Counter((c.rank, c.suit) for c in deck).most_common(1)[0][1] == 2
    a = new_run(seed=1, deck="b_erratic").deck
    b = new_run(seed=1, deck="b_erratic").deck
    assert len(a) == 52 and [repr(c) for c in a] == [repr(c) for c in b]
    assert len({(c.rank, c.suit) for c in a}) < 52  # duplicates expected


def test_plasma_balances_and_doubles_blind():
    run = new_run(seed=1, deck="b_plasma")
    # AS AD: 32 chips x 2 mult -> balanced to 17 x 17
    assert score_hand(run, cards("AS AD"), []).total == 17 * 17
    assert start(run).target == 600


def test_ghost_deck_rate_and_hex(monkeypatch):
    class Hex(ConsumableDef):
        key = "c_hex"
        name = "Hex"
        kind = ConsumableKind.SPECTRAL

    run = new_run(seed=1, deck="b_ghost")
    assert run.spectral_rate == 2.0
    assert [c.key for c in run.consumables] == (["c_hex"] if "c_hex" in CONSUMABLES else [])
    monkeypatch.setitem(CONSUMABLES, "c_hex", Hex())
    assert [c.key for c in new_run(seed=1, deck="b_ghost").consumables] == ["c_hex"]


def _fake_voucher(key, applied):
    class V(VoucherDef):
        pass

    V.key, V.name = key, key

    def apply(self, run):
        applied.append(key)

    V.apply = apply
    return V()


@pytest.mark.parametrize(
    "deck,vouchers,cons",
    [
        ("b_magic", ["v_crystal_ball"], ["c_fool", "c_fool"]),
        ("b_nebula", ["v_telescope"], []),
        ("b_zodiac", ["v_tarot_merchant", "v_planet_merchant", "v_overstock"], []),
    ],
)
def test_starting_vouchers_and_consumables(monkeypatch, deck, vouchers, cons):
    applied = []
    for v in vouchers:
        monkeypatch.setitem(VOUCHERS, v, _fake_voucher(v, applied))
    for c in cons:

        class Fool(ConsumableDef):
            key = c
            name = c
            kind = ConsumableKind.TAROT

        monkeypatch.setitem(CONSUMABLES, c, Fool())
    run = new_run(seed=1, deck=deck)
    assert run.vouchers == vouchers and applied == vouchers
    assert [c.key for c in run.consumables] == cons


def test_starting_vouchers_skipped_when_unregistered(monkeypatch):
    for v in ("v_crystal_ball", "v_telescope"):
        monkeypatch.delitem(VOUCHERS, v, raising=False)
    monkeypatch.delitem(CONSUMABLES, "c_fool", raising=False)
    run = new_run(seed=1, deck="b_magic")
    assert run.vouchers == [] and run.consumables == []
    run = new_run(seed=1, deck="b_nebula")
    assert run.vouchers == [] and run.consumable_slots == 1


def test_anaglyph_double_tag_after_boss():
    run = new_run(seed=1, deck="b_anaglyph")
    for kind in ("small", "big", "boss"):
        run.blinds[2].boss_key = "bl_wall"
        start(run)
        run.round.target = 1
        step(run, A.PlayHand((0,)))
        if kind != "boss":
            assert run.tags == []
            step(run, A.LeaveShop())
    assert "tag_double" in TAGS and [t.key for t in run.tags] == ["tag_double"]


# ---------------------------------------------------------------------------
# Stakes
# ---------------------------------------------------------------------------


def test_stake_registry():
    assert {s.level: k for k, s in STAKES.items()} == {
        1: "stake_white",
        2: "stake_red",
        3: "stake_green",
        4: "stake_black",
        5: "stake_blue",
        6: "stake_purple",
        7: "stake_orange",
        8: "stake_gold",
    }


def test_white_stake_is_default():
    run = new_run(seed=1, stake=1)
    assert (run.small_blind_reward, run.scaling, run.base_discards) == (3, 1, 3)
    assert run.sticker_odds == {"eternal": 0.0, "perishable": 0.0, "rental": 0.0}


def test_red_stake_small_blind_no_reward():
    run = new_run(seed=1, stake=2)
    start(run)
    run.round.target = 1
    run.money = 0
    step(run, A.PlayHand((0,)))
    assert run.flags["last_cashout"]["blind"] == 0 and run.money == 3
    assert run.big_blind_reward == 4


def test_green_and_purple_stake_scaling():
    run = new_run(seed=1, stake=3)
    assert run.scaling == 2 and run.small_blind_reward == 0
    run.ante = 2
    assert start(run).target == 900
    run = new_run(seed=1, stake=6)
    run.ante = 2
    assert run.scaling == 3 and start(run).target == 1000


def test_black_blue_orange_gold_stakes():
    run = new_run(seed=1, stake=4)
    assert run.sticker_odds == {"eternal": 0.3, "perishable": 0.0, "rental": 0.0}
    run = new_run(seed=1, stake=5)
    assert start(run).discards_left == 2
    run = new_run(seed=1, stake=7)
    assert run.sticker_odds == {"eternal": 0.3, "perishable": 0.3, "rental": 0.0}
    run = new_run(seed=1, stake=8, deck="b_red")
    assert run.sticker_odds == {"eternal": 0.3, "perishable": 0.3, "rental": 0.3}
    assert (run.scaling, run.small_blind_reward, start(run).discards_left) == (3, 0, 3)
