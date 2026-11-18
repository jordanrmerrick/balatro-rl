"""Run-event jokers of lane jokers_c, driven through the engine or run.emit."""

from helpers import make_run, score

from balatro import actions as A
from balatro.cards import Edition, Enhancement, Seal, cards
from balatro.engine import step
from balatro.hands import HandType
from balatro.registry import CONSUMABLES, JOKERS, ConsumableDef, ConsumableKind
from balatro.state import BlindInfo, ConsumableInstance, Phase, RoundState


class _TestTarot(ConsumableDef):
    key = "c_test_tarot"
    name = "Test Tarot"
    kind = ConsumableKind.TAROT

    def use(self, run, targets):
        pass


class _TestPlanet(ConsumableDef):
    kind = ConsumableKind.PLANET

    def __init__(self, key):
        self.key = key
        self.name = key

    def use(self, run, targets):
        pass


def _only_test_tarot(monkeypatch):
    for k, d in list(CONSUMABLES.items()):
        if d.kind is ConsumableKind.TAROT:
            monkeypatch.delitem(CONSUMABLES, k)
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot", _TestTarot())


def _round_with_hand(run, spec):
    step(run, A.SelectBlind())
    run.round.hand = cards(spec)
    run.round.target = 10**9
    return run.round


def test_castle_gains_chips_for_discarded_suit_and_rerolls():
    run = make_run(["j_castle"])
    r = _round_with_hand(run, "2H 3H 4S 5D 6C 7C 8C 9C")
    run.jokers[0].state["suit"] = "H"
    step(run, A.Discard((0, 1, 2)))
    assert run.jokers[0].state["chips"] == 6
    assert r.discards_left == 2
    assert score("AS AD", run=run).total == (32 + 6) * 2
    run.deck = cards("5D")
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["suit"] == "D"


def test_campfire_counts_sales_and_resets_on_boss():
    run = make_run(["j_campfire", "j_joker", "j_joker"])
    step(run, A.SellJoker(1))
    step(run, A.SellJoker(1))
    assert run.jokers[0].state["sold"] == 2
    assert score("AS AD", run=run).total == 64 * 1.5
    run.emit("consumable_sold", cons=None)
    assert run.jokers[0].state["sold"] == 3
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["sold"] == 3
    run.emit("round_end", boss=True)
    assert run.jokers[0].state["sold"] == 0


def test_glass_joker_counts_destroyed_glass():
    run = make_run(["j_glass_joker"])
    doomed = run.deck[:2]
    doomed[0].enhancement = Enhancement.GLASS
    run.destroy_cards(doomed)
    assert run.jokers[0].state["glass"] == 1
    assert score("AS AD", run=run).total == int(64 * 1.75)
    assert not JOKERS["j_glass_joker"].in_pool(make_run())
    assert JOKERS["j_glass_joker"].in_pool(run) is False  # the glass card is gone


def test_glass_joker_counts_shattered_glass_in_play():
    run = make_run(["j_glass_joker", "j_oops_all_6s", "j_oops_all_6s"])
    r = _round_with_hand(run, "AS AD 3C 4C 5C 6C 7C 8C")
    r.hand[0].enhancement = Enhancement.GLASS  # 4 in 4 to shatter with two Oops
    step(run, A.PlayHand((0, 1)))
    assert run.jokers[0].state["glass"] == 1


def test_hit_the_road():
    run = make_run(["j_hit_the_road"])
    _round_with_hand(run, "JS JD 3C 4C 5C 6C 7C 8C")
    step(run, A.Discard((0, 1, 2)))
    assert run.jokers[0].state["jacks"] == 2
    assert score("AS AD", run=run).total == 128
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["jacks"] == 0


def test_canio_counts_destroyed_faces():
    run = make_run(["j_canio"])
    run.destroy_cards([c for c in run.deck if c.rank == 13][:2] + run.deck[:1])
    assert run.jokers[0].state["faces"] == 2
    assert score("AS AD", run=run).total == 64 * 3


def test_yorick_every_23_discarded():
    run = make_run(["j_yorick"])
    run.emit("discard", cards=run.deck[:22], first=True)
    assert score("AS AD", run=run).total == 64
    run.emit("discard", cards=run.deck[:1], first=False)
    assert run.jokers[0].state == {"xmult": 2, "remaining": 23}
    assert score("AS AD", run=run).total == 128


def test_certificate_adds_sealed_card_to_hand():
    run = make_run(["j_certificate"])
    step(run, A.SelectBlind())
    assert len(run.round.hand) == 9 and len(run.deck) == 53
    new = run.deck[-1]
    assert new.seal in set(Seal) and new in run.round.hand


def test_cartomancer_creates_tarot_when_room(monkeypatch):
    _only_test_tarot(monkeypatch)
    run = make_run(["j_cartomancer"])
    run.add_consumable("c_test_tarot")
    run.add_consumable("c_test_tarot")
    step(run, A.SelectBlind())
    assert len(run.consumables) == 2  # full: nothing created
    run = make_run(["j_cartomancer"])
    step(run, A.SelectBlind())
    assert [c.key for c in run.consumables] == ["c_test_tarot"]


def test_burnt_joker_levels_first_discard_only():
    run = make_run(["j_burnt_joker"])
    _round_with_hand(run, "AS AD 3C 3D 5C 6C 7C 8C")
    step(run, A.Discard((0, 1)))
    assert run.hand_levels[HandType.PAIR] == 2
    step(run, A.Discard((0, 1)))
    assert run.hand_levels[HandType.PAIR] == 2


def test_matador_pays_when_boss_triggers():
    run = make_run(["j_matador"])
    run.round = RoundState(target=1000, blind=BlindInfo("boss"), draw_pile=[], boss_active=True)
    money = run.money
    ctx = score("AS AD", run=run)
    run.emit("hand_played", ctx=ctx)
    assert run.money == money
    run.round.boss_triggered = True
    run.emit("hand_played", ctx=ctx)
    assert run.money == money + 8
    run.round.boss_active = False  # disabled boss never triggers
    run.emit("hand_played", ctx=ctx)
    assert run.money == money + 8


def test_satellite_pays_per_unique_planet(monkeypatch):
    for k in ("c_test_p1", "c_test_p2"):
        monkeypatch.setitem(CONSUMABLES, k, _TestPlanet(k))
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot", _TestTarot())
    run = make_run()
    # Planets used before Satellite is obtained count too (whole run).
    for k in ("c_test_p1", "c_test_p1", "c_test_p2", "c_test_tarot"):
        run.add_consumable(k, force=True)
        step(run, A.UseConsumable(0))
    run.add_joker("j_satellite")
    assert run.jokers[0].defn.end_of_round_money(run, run.jokers[0]) == 2


def test_satellite_through_cashout(monkeypatch):
    monkeypatch.setitem(CONSUMABLES, "c_test_p1", _TestPlanet("c_test_p1"))
    run = make_run(["j_satellite"])
    run.add_consumable("c_test_p1")
    step(run, A.UseConsumable(0))
    step(run, A.SelectBlind())
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.flags["last_cashout"]["jokers"] == 1


def test_perkeo_copies_consumable_as_negative_on_shop_exit(monkeypatch):
    _only_test_tarot(monkeypatch)
    run = make_run(["j_perkeo"])
    step(run, A.SelectBlind())
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    run.add_consumable("c_test_tarot")
    run.add_consumable("c_test_tarot")
    step(run, A.LeaveShop())
    assert len(run.consumables) == 3
    assert run.consumables[-1].edition is Edition.NEGATIVE
    assert run.consumable_slots == 3


def test_invisible_joker_duplicates_after_two_rounds():
    run = make_run(["j_invisible_joker", "j_ride_the_bus"])
    run.jokers[1].state["mult"] = 5
    run.jokers[1].edition = Edition.NEGATIVE
    run.emit("round_end", boss=False)
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["rounds"] == 2
    step(run, A.SellJoker(0))
    assert [j.key for j in run.jokers] == ["j_ride_the_bus", "j_ride_the_bus"]
    assert run.jokers[1].state == {"mult": 5} and run.jokers[1].edition is None


def test_invisible_joker_too_early_does_nothing():
    run = make_run(["j_invisible_joker", "j_joker"])
    run.emit("round_end", boss=False)
    step(run, A.SellJoker(0))
    assert [j.key for j in run.jokers] == ["j_joker"]


def test_mr_bones_saves_at_quarter_score():
    run = make_run(["j_mr_bones"])
    step(run, A.SelectBlind())
    r = run.round
    r.target, r.hands_left, r.score = 10**6, 1, 10**6 // 4
    money = run.money
    info = step(run, A.PlayHand((0,)))
    assert info.get("saved") and run.phase is Phase.SHOP
    assert run.jokers == []
    # No blind reward when saved: only interest is paid (on $4 -> $0).
    assert run.money == money


def test_mr_bones_does_not_save_below_quarter():
    run = make_run(["j_mr_bones"])
    step(run, A.SelectBlind())
    r = run.round
    r.target, r.hands_left = 10**6, 1
    info = step(run, A.PlayHand((0,)))
    assert info.get("game_over") and len(run.jokers) == 1
