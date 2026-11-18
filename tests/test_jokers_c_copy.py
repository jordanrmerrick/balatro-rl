"""Blueprint and Brainstorm copying (scoring hooks, retriggers, run events)."""

from helpers import make_run, score

from balatro import actions as A
from balatro.cards import cards
from balatro.engine import step
from balatro.registry import CONSUMABLES, JOKERS, ConsumableDef, ConsumableKind, JokerDef
from balatro.scoring import score_hand
from balatro.state import BlindInfo, RoundState


class _TestTarot(ConsumableDef):
    kind = ConsumableKind.TAROT

    def __init__(self, key):
        self.key = key
        self.name = key

    def use(self, run, targets):
        pass


def _only_test_tarot(monkeypatch):
    for k, d in list(CONSUMABLES.items()):
        if d.kind is ConsumableKind.TAROT:
            monkeypatch.delitem(CONSUMABLES, k)
    for k in ("c_test_tarot", "c_test_tarot_2"):
        monkeypatch.setitem(CONSUMABLES, k, _TestTarot(k))


# ------------------------------------------------------------ scoring hooks


def test_blueprint_copies_main():
    assert score("AS AD", jokers=["j_blueprint", "j_joker"]).total == 32 * 10
    # Blueprint copies to its right only.
    assert score("AS AD", jokers=["j_joker", "j_blueprint"]).total == 32 * 6


def test_blueprint_copies_retriggers():
    # Each 2 triggers 1 + Hack + Blueprint(Hack) = 3 times.
    assert score("2S 2D", jokers=["j_blueprint", "j_hack"]).total == (10 + 6 + 6) * 2


def test_blueprint_copies_held_effects():
    total = score("AS AD", held="KS", jokers=["j_blueprint", "j_baron"]).total
    assert total == int(32 * 2 * 1.5 * 1.5)


def test_blueprint_copies_card_scored():
    assert score("AD AS", jokers=["j_blueprint", "j_greedy_joker"]).total == 32 * 8


def test_copy_does_not_scale_target_state():
    run = make_run(["j_blueprint", "j_ride_the_bus"])
    ctx = score("2S 2D", run=run)
    assert run.jokers[1].state["mult"] == 1
    assert ctx.total == 14 * (2 + 1 + 1)


def test_brainstorm_copies_wee_joker_without_scaling_it():
    run = make_run(["j_wee_joker", "j_brainstorm"])
    assert score("2S 2D", run=run).total == (14 + 16 + 16) * 2
    assert run.jokers[0].state["chips"] == 16


def test_blueprint_copies_seltzer_retriggers_but_not_countdown():
    run = make_run(["j_blueprint", "j_seltzer"])
    assert score("AS AD", run=run).total == (10 + 33 + 33) * 2
    assert run.jokers[1].state["hands_left"] == 9


def test_brainstorm_copies_leftmost():
    assert score("AS AD", jokers=["j_joker", "j_brainstorm"]).total == 32 * 10
    assert score("AS AD", jokers=["j_brainstorm", "j_joker"]).total == 32 * 6
    assert score("2S 2D", jokers=["j_hack", "j_brainstorm"]).total == 22 * 2


def test_copy_chains():
    assert score("AS AD", jokers=["j_blueprint", "j_blueprint", "j_joker"]).total == 32 * 14
    # Brainstorm -> leftmost Blueprint -> Joker.
    assert score("AS AD", jokers=["j_blueprint", "j_joker", "j_brainstorm"]).total == 32 * 14
    # Blueprint -> Brainstorm -> leftmost Blueprint: a loop copies nothing.
    assert score("AS AD", jokers=["j_blueprint", "j_brainstorm"]).total == 64


def test_copy_ignores_incompatible_and_debuffed():
    assert score("AS AD", jokers=["j_blueprint", "j_mr_bones"]).total == 64
    run = make_run(["j_blueprint", "j_joker"])
    run.jokers[1].debuffed = True
    assert score("AS AD", run=run).total == 64


def test_copy_dry_run_is_pure():
    run = make_run(["j_blueprint", "j_ride_the_bus"])
    ctx = score_hand(run, cards("2S 2D"), [], dry_run=True)
    assert ctx.total == 14 * 4
    assert run.jokers[1].state["mult"] == 0


# ------------------------------------------------------------ run events


def test_blueprint_copies_cartomancer(monkeypatch):
    _only_test_tarot(monkeypatch)
    run = make_run(["j_blueprint", "j_cartomancer"])
    step(run, A.SelectBlind())
    # Owned tarots leave the pool (no Showman), so the two picks differ.
    assert sorted(c.key for c in run.consumables) == ["c_test_tarot", "c_test_tarot_2"]


def test_brainstorm_copies_perkeo(monkeypatch):
    _only_test_tarot(monkeypatch)
    run = make_run(["j_perkeo", "j_brainstorm"])
    run.add_consumable("c_test_tarot")
    run.emit("shop_exit")
    assert len(run.consumables) == 3
    assert sum(c.edition is not None for c in run.consumables) == 2


def test_blueprint_copies_matador():
    run = make_run(["j_blueprint", "j_matador"])
    run.round = RoundState(target=1000, blind=BlindInfo("boss"), draw_pile=[], boss_active=True)
    p = cards("AS AD")
    p[0].debuffed = True
    ctx = score(p, run=run)
    money = run.money
    run.emit("hand_played", ctx=ctx)
    assert run.money == money + 16


def test_blueprint_does_not_copy_scaling_run_events():
    run = make_run(["j_blueprint", "j_castle"])
    run.jokers[1].state["suit"] = "H"
    run.emit("discard", cards=cards("2H 3H"), first=True)
    assert run.jokers[1].state["chips"] == 6
    # Blueprint still copies the resulting chips.
    assert score("AS AD", run=run).total == (32 + 12) * 2


def test_blueprint_copies_burnt_joker():
    from balatro.hands import HandType

    run = make_run(["j_blueprint", "j_burnt_joker"])
    run.emit("discard", cards=cards("AS AD"), first=True)
    assert run.hand_levels[HandType.PAIR] == 3


class _TestMime(JokerDef):
    key = "j_test_mime"
    name = "Test Mime"

    def repetitions_held(self, ctx, inst, card):
        return 1


def test_blueprint_copies_held_retriggers(monkeypatch):
    monkeypatch.setitem(JOKERS, "j_test_mime", _TestMime())
    # KS held triggers 1 + mime + Blueprint(mime) = 3 times for Baron.
    total = score("AS AD", held="KS", jokers=["j_blueprint", "j_test_mime", "j_baron"]).total
    assert total == int(32 * 2 * 1.5**3)
