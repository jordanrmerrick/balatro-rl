"""Boss blinds, each exercised through a real round."""

import pytest

from balatro import actions as A
from balatro import pools
from balatro.cards import Card, Enhancement, Rank, Suit, cards
from balatro.engine import legal_actions, new_run, step
from balatro.hands import HandType
from balatro.registry import BOSSES, JOKERS, JokerDef
from balatro.scoring import score_hand
from balatro.state import Phase

REGULAR = [
    "bl_hook",
    "bl_ox",
    "bl_house",
    "bl_wall",
    "bl_wheel",
    "bl_arm",
    "bl_club",
    "bl_fish",
    "bl_psychic",
    "bl_goad",
    "bl_water",
    "bl_window",
    "bl_manacle",
    "bl_eye",
    "bl_mouth",
    "bl_plant",
    "bl_serpent",
    "bl_pillar",
    "bl_needle",
    "bl_head",
    "bl_tooth",
    "bl_flint",
    "bl_mark",
]
SHOWDOWN = [
    "bl_amber_acorn",
    "bl_verdant_leaf",
    "bl_violet_vessel",
    "bl_crimson_heart",
    "bl_cerulean_bell",
]


def boss_round(key, deck=None, jokers=(), seed=1, money=None, setup=None):
    """Start the boss blind ``key`` in ante 1. ``deck``: card spec string or
    list (the whole deck, so small decks put every card in hand)."""
    run = new_run(seed=seed, jokers=list(jokers))
    if deck is not None:
        run.deck = cards(deck) if isinstance(deck, str) else deck
    if money is not None:
        run.money = money
    if setup:
        setup(run)
    run.blind_index = 2
    run.blinds[2].boss_key = key
    step(run, A.SelectBlind())
    return run


def find(run, spec):
    """Indices in hand of the given cards (by repr, e.g. "AS AD")."""
    out, used = [], set()
    for s in spec.split():
        for i, c in enumerate(run.round.hand):
            if i not in used and repr(c).split("[")[0] == s:
                out.append(i)
                used.add(i)
                break
        else:
            raise AssertionError(f"{s} not in hand {run.round.hand}")
    return tuple(sorted(out))


def play(run, spec):
    return step(run, A.PlayHand(find(run, spec)))


def test_registry_counts_and_values():
    assert sorted(k for k, b in BOSSES.items() if not b.showdown) == sorted(REGULAR)
    assert sorted(k for k, b in BOSSES.items() if b.showdown) == sorted(SHOWDOWN)
    assert {BOSSES[k].reward for k in REGULAR} == {5}
    assert {BOSSES[k].reward for k in SHOWDOWN} == {8}
    assert BOSSES["bl_ox"].min_ante == 6 and BOSSES["bl_serpent"].min_ante == 5
    assert BOSSES["bl_plant"].min_ante == 4 and BOSSES["bl_eye"].min_ante == 3


def test_boss_pool_respects_min_ante_and_showdown():
    run = new_run(seed=4)
    ante1 = {pools.pick_boss(run, 1) for _ in range(60)}
    assert ante1 <= {
        "bl_hook",
        "bl_club",
        "bl_psychic",
        "bl_goad",
        "bl_window",
        "bl_manacle",
        "bl_pillar",
        "bl_head",
    }
    assert {pools.pick_boss(run, 8) for _ in range(10)} <= set(SHOWDOWN)


def test_hook_discards_two_held_cards_per_hand():
    run = boss_round(
        "bl_hook", deck=[Card(r, s) for s in (Suit.SPADES, Suit.HEARTS) for r in list(Rank)[:10]]
    )
    r = run.round
    held_before = list(r.hand)
    played_card = r.hand[0]
    step(run, A.PlayHand((0,)))
    r.target = 10**9
    assert len(r.discard_pile) == 3  # 1 played + 2 hooked
    hooked = [c for c in r.discard_pile if c is not played_card]
    assert all(c in held_before for c in hooked)
    assert len(r.hand) == 8 and len(r.draw_pile) == 20 - 8 - 3
    assert not r.boss_triggered  # The Hook does not trigger Matador


def test_ox_sets_money_to_zero_on_most_played_hand():
    def setup(run):
        run.hand_play_counts[HandType.PAIR] = 3
        run.hand_play_counts[HandType.FLUSH] = 3  # tie: stronger hand wins
        run.hand_play_counts[HandType.HIGH_CARD] = 2

    run = boss_round("bl_ox", deck="AS AD KH 7C 5D 4S 3H 2C", money=20, setup=setup)
    run.round.target = 10**9
    assert run.round.state["ox_hand"] is HandType.FLUSH
    run.round.state["ox_hand"] = HandType.PAIR
    play(run, "KH")
    assert run.money == 20 and not run.round.boss_triggered
    play(run, "AS AD")
    assert run.money == 0 and run.round.boss_triggered


def test_house_first_hand_face_down():
    run = boss_round("bl_house", deck=" ".join(f"{r}S" for r in "23456789") + " 2H 3H 4H")
    r = run.round
    r.target = 10**9
    assert all(c.face_down for c in r.hand) and len(r.hand) == 8
    step(run, A.PlayHand((0, 1, 2)))
    assert sum(c.face_down for c in r.hand) == 5  # the 3 new cards are face up


def test_wall_and_needle_and_violet_vessel_sizes():
    assert boss_round("bl_wall").round.target == 1200
    assert boss_round("bl_needle").round.target == 300
    assert boss_round("bl_violet_vessel").round.target == 1800
    assert boss_round("bl_club").round.target == 600


def test_wheel_flips_one_in_seven(monkeypatch):
    run = new_run(seed=2)
    run.blind_index = 2
    run.blinds[2].boss_key = "bl_wheel"
    orig = run.rng.random
    rolls = iter([0.1, 0.5] * 10)  # 0.1 < 1/7 flips, 0.5 does not
    monkeypatch.setattr(
        run.rng, "random", lambda name: next(rolls) if name == "bl_wheel" else orig(name)
    )
    step(run, A.SelectBlind())
    assert [c.face_down for c in run.round.hand] == [True, False] * 4


def test_arm_lowers_level_before_scoring():
    run = boss_round("bl_arm", deck="AS AD 2C 3H 4D 6S 8H 9C")
    run.round.target = 10**9
    run.level_up(HandType.PAIR, 2)  # level 3
    info = play(run, "AS AD")
    assert run.hand_levels[HandType.PAIR] == 2
    assert info["score"] == (25 + 22) * 3  # level 2 pair
    assert run.round.boss_triggered
    info = play(run, "2C")  # high card at level 1: unchanged, not triggered
    assert run.hand_levels[HandType.HIGH_CARD] == 1 and not run.round.boss_triggered


def test_arm_dry_run_matches_real_play_and_is_pure():
    run = boss_round("bl_arm", deck="AS AD 2C 3H 4D 6S 8H 9C")
    run.round.target = 10**9
    run.level_up(HandType.PAIR, 2)
    idx = find(run, "AS AD")
    hand = run.round.hand
    est = score_hand(
        run, [hand[i] for i in idx], [c for i, c in enumerate(hand) if i not in idx], dry_run=True
    )
    assert run.hand_levels[HandType.PAIR] == 3
    assert est.total == (25 + 22) * 3 == step(run, A.PlayHand(idx))["score"]


@pytest.mark.parametrize(
    "key,suit", [("bl_club", "C"), ("bl_goad", "S"), ("bl_window", "D"), ("bl_head", "H")]
)
def test_suit_bosses_debuff_their_suit(key, suit):
    other = "H" if suit != "H" else "S"
    run = boss_round(
        key, deck=f"A{suit} A{other} 5{suit} 5{other} 7{other} 8{other} 9{other} 2{other}"
    )
    run.round.target = 10**9
    debuffed = sorted(repr(c) for c in run.round.hand if c.debuffed)
    assert debuffed == sorted([f"A{suit}", f"5{suit}"])
    info = play(run, f"A{suit} A{other}")
    assert info["score"] == (10 + 11) * 2  # the debuffed ace adds nothing
    assert run.round.boss_triggered


def test_club_debuffs_wild_cards_and_smeared_spades(monkeypatch):
    class Smear(JokerDef):
        key = "j_test_smear"
        name = "Test Smear"
        flags = frozenset({"smeared"})

    monkeypatch.setitem(JOKERS, "j_test_smear", Smear())
    deck = cards("AH 2H 3H 4H 5D 6D 7D 8S")
    deck[0].enhancement = Enhancement.WILD
    run = boss_round("bl_club", deck=deck)
    assert [repr(c).split("[")[0] for c in run.round.hand if c.debuffed] == ["AH"]
    run = boss_round("bl_club", deck=cards("AH 2H 3H 4H 5D 6D 7D 8S"), jokers=["j_test_smear"])
    assert [repr(c) for c in run.round.hand if c.debuffed] == ["8S"]


def test_fish_face_down_after_play_not_after_discard():
    run = boss_round("bl_fish", deck=" ".join(f"{r}{s}" for s in "SH" for r in "23456789"))
    r = run.round
    r.target = 10**9
    assert not any(c.face_down for c in r.hand)
    step(run, A.PlayHand((0, 1)))
    assert sum(c.face_down for c in r.hand) == 2
    down = sum(c.face_down for c in r.hand[1:])
    step(run, A.Discard((0,)))
    assert sum(c.face_down for c in r.hand) == down and not r.hand[-1].face_down


def test_psychic_requires_five_cards():
    run = boss_round("bl_psychic", deck="AS AD 2C 3H 4D 6S 8H 9C")
    run.round.target = 10**9
    info = play(run, "AS AD")
    assert info["blocked"] and info["score"] == 0 and run.round.boss_triggered
    info = play(run, "2C 3H 4D 6S 8H")
    assert not info["blocked"] and info["score"] == (5 + 8) * 1


def test_water_starts_with_zero_discards():
    run = boss_round("bl_water")
    assert run.round.discards_left == 0
    assert not any(isinstance(a, A.Discard) for a in legal_actions(run))


def test_manacle_minus_one_hand_size():
    run = boss_round("bl_manacle")
    assert len(run.round.hand) == 7
    run.round.target = 10**9
    step(run, A.PlayHand((0, 1)))
    assert len(run.round.hand) == 7


def test_eye_blocks_repeat_hand_types():
    run = boss_round("bl_eye", deck="AS AD KS KD 2C 3H 7D 9S")
    run.round.target = 10**9
    assert play(run, "AS AD")["score"] == 64
    info = play(run, "KS KD")
    assert info["blocked"] and info["score"] == 0 and run.round.boss_triggered
    assert play(run, "2C")["score"] > 0


def test_mouth_allows_only_first_hand_type():
    run = boss_round("bl_mouth", deck="AS AD KS KD 2C 3H 7D 9S")
    run.round.target = 10**9
    assert play(run, "AS AD")["score"] == 64
    info = play(run, "2C")
    assert info["blocked"] and run.round.boss_triggered
    assert play(run, "KS KD")["score"] == (10 + 20) * 2


def test_plant_debuffs_face_cards():
    run = boss_round("bl_plant", deck="KS KD QH JC 2C 3H 7D 9S")
    assert sorted(repr(c) for c in run.round.hand if c.debuffed) == ["JC", "KD", "KS", "QH"]
    run.round.target = 10**9
    assert play(run, "KS KD")["score"] == 10 * 2


def test_serpent_always_draws_three():
    run = boss_round("bl_serpent", deck=" ".join(f"{r}{s}" for s in "SHD" for r in "23456789"))
    r = run.round
    r.target = 10**9
    assert len(r.hand) == 8
    step(run, A.PlayHand((0, 1, 2, 3, 4)))
    assert len(r.hand) == 3 + 3
    step(run, A.Discard((0,)))
    assert len(r.hand) == 5 + 3
    step(run, A.Discard((0,)))
    assert len(r.hand) == 7 + 3  # may exceed hand size


def test_pillar_debuffs_cards_played_earlier_this_ante():
    run = new_run(seed=3)
    run.deck = cards("AS AD KS KD 2C 3H 7D 9S")
    run.blinds[2].boss_key = "bl_pillar"
    step(run, A.SelectBlind())
    run.round.target = 1
    played = [run.round.hand[i] for i in find(run, "AS AD")]
    step(run, A.PlayHand(find(run, "AS AD")))
    step(run, A.LeaveShop())
    run.blinds[1].tag_key = None
    step(run, A.SkipBlind())
    step(run, A.SelectBlind())
    assert run.round.blind.boss_key == "bl_pillar"
    deb = [c for c in run.round.hand if c.debuffed]
    assert sorted(map(id, deb)) == sorted(map(id, played))
    run.round.target = 10**9
    info = play(run, "AS AD")
    assert info["score"] == 10 * 2 and run.round.boss_triggered
    info = play(run, "KS KD")  # first play of the kings this ante
    assert info["score"] == (10 + 20) * 2


def test_pillar_resets_next_ante():
    run = boss_round("bl_pillar", deck="AS AD KS KD 2C 3H 7D 9S")
    run.flags["played_this_ante"] = {"ante": 0, "uids": {c.uid for c in run.deck}}
    from balatro.engine import refresh_debuffs

    refresh_debuffs(run)
    assert not any(c.debuffed for c in run.round.hand)


def test_tooth_costs_a_dollar_per_card():
    run = boss_round("bl_tooth", deck="AS AD 2C 3H 4D 6S 8H 9C", money=10)
    run.round.target = 10**9
    play(run, "AS AD 2C")
    assert run.money == 7


def test_flint_halves_base_chips_and_mult():
    run = boss_round("bl_flint", deck="AS AD 2C 3H 4D 6S 8H 9C")
    run.round.target = 10**9
    assert play(run, "AS AD")["score"] == (5 + 22) * 1
    assert play(run, "2C")["score"] == (3 + 2) * 1  # 5 chips round up to 3
    assert run.round.boss_triggered


def test_mark_draws_face_cards_face_down():
    run = boss_round("bl_mark", deck="KS KD QH JC 2C 3H 7D 9S")
    assert sorted(repr(c) for c in run.round.hand if c.face_down) == ["JC", "KD", "KS", "QH"]


def test_amber_acorn_shuffles_jokers():
    keys = ["j_joker", "j_greedy_joker", "j_jolly_joker", "j_hack", "j_baron"]
    orders = set()
    for seed in range(4):
        run = boss_round("bl_amber_acorn", jokers=keys, seed=seed)
        got = [j.key for j in run.jokers]
        assert sorted(got) == sorted(keys)
        orders.add(tuple(got))
    assert len(orders) > 1


def test_verdant_leaf_debuffs_all_until_joker_sold():
    run = boss_round(
        "bl_verdant_leaf", deck="AS AD KS KD 2C 3H 7D 9S", jokers=["j_joker", "j_joker"]
    )
    r = run.round
    r.target = 10**9
    assert all(c.debuffed for c in r.hand + r.draw_pile)
    assert play(run, "AS AD")["score"] == 10 * (2 + 4 + 4)
    assert r.boss_triggered
    step(run, A.SellJoker(0))
    assert not any(c.debuffed for c in r.hand)
    assert play(run, "KS KD")["score"] == (10 + 20) * (2 + 4)
    assert not r.boss_triggered


def test_crimson_heart_disables_a_different_joker_each_hand():
    run = boss_round("bl_crimson_heart", jokers=["j_joker", "j_greedy_joker", "j_jolly_joker"])
    run.round.target = 10**9
    seen = []
    for _ in range(3):
        deb = [j for j in run.jokers if j.debuffed]
        assert len(deb) == 1
        seen.append(deb[0].uid)
        step(run, A.PlayHand((0,)))
    assert seen[0] != seen[1] and seen[1] != seen[2]


def test_crimson_heart_skips_expired_perishable_and_clears_on_defeat():
    def setup(run):
        run.jokers[0].perishable = 0
        run.jokers[0].debuffed = True

    run = boss_round("bl_crimson_heart", jokers=["j_joker", "j_greedy_joker"], setup=setup)
    assert run.jokers[0].debuffed and run.jokers[1].debuffed  # only choice left
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.phase is Phase.SHOP
    assert run.jokers[0].debuffed and not run.jokers[1].debuffed
    assert run.flags["last_cashout"]["blind"] == 8


def test_crimson_heart_single_joker_stays_disabled():
    run = boss_round("bl_crimson_heart", jokers=["j_joker"])
    run.round.target = 10**9
    step(run, A.PlayHand((0,)))
    assert run.jokers[0].debuffed


def test_cerulean_bell_forces_a_card():
    run = boss_round("bl_cerulean_bell")
    r = run.round
    r.target = 10**9
    forced = r.forced_card_uid
    fi = next(i for i, c in enumerate(r.hand) if c.uid == forced)
    acts = [a for a in legal_actions(run) if isinstance(a, (A.PlayHand, A.Discard))]
    assert acts and all(fi in a.cards for a in acts)
    step(run, A.PlayHand((fi,)))
    assert r.forced_card_uid != forced and r.forced_card_uid in {c.uid for c in r.hand}
    assert len(r.hand) == 8
    fi = next(i for i, c in enumerate(r.hand) if c.uid == r.forced_card_uid)
    prev = r.forced_card_uid
    step(run, A.Discard((fi,)))
    assert r.forced_card_uid != prev and r.forced_card_uid in {c.uid for c in r.hand}


def test_chicot_flag_disables_boss(monkeypatch):
    class Chicot(JokerDef):
        key = "j_test_chicot"
        name = "Test Chicot"
        flags = frozenset({"chicot"})

    monkeypatch.setitem(JOKERS, "j_test_chicot", Chicot())
    run = boss_round("bl_water", jokers=["j_test_chicot"])
    assert run.round.discards_left == 3


def test_dry_run_tooth_and_ox_estimate_money():
    run = boss_round("bl_tooth", deck="AS AD 2C 3H 4D 6S 8H 9C", money=10)
    hand = run.round.hand
    ctx = score_hand(run, hand[:3], hand[3:], dry_run=True)
    assert ctx.money == -3 and run.money == 10


@pytest.mark.parametrize("key", REGULAR + SHOWDOWN)
def test_every_boss_survives_random_round(key):
    import random

    for seed in range(3):
        run = boss_round(key, jokers=["j_joker", "j_baron"], seed=seed)
        rnd = random.Random(seed)
        while run.phase is Phase.ROUND:
            acts = [a for a in legal_actions(run) if isinstance(a, (A.PlayHand, A.Discard))]
            step(run, rnd.choice(acts))
        assert run.phase in (Phase.SHOP, Phase.GAME_OVER)
        if run.phase is Phase.SHOP:
            assert not any(j.debuffed for j in run.jokers)
            assert run.ante == 2
