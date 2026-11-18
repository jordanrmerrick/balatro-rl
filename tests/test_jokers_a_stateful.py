"""Jokers 1-50 (lane jokers_a): scaling, chance and per-hand state jokers."""

from balatro import actions as A
from balatro.cards import cards
from balatro.engine import step
from balatro.hands import HandType
from balatro.registry import CONSUMABLES, JOKERS, ConsumableDef, ConsumableKind
from balatro.scoring import ScoreContext, score_hand
from helpers import make_run, score


def in_round(jokers=(), seed=1):
    run = make_run(jokers, seed=seed)
    step(run, A.SelectBlind())
    run.round.target = 10**9
    return run


def play(run, spec):
    """Put ``spec`` cards at the front of the hand and play them."""
    new = cards(spec)
    run.round.hand[: len(new)] = new
    return step(run, A.PlayHand(tuple(range(len(new)))))


# ---------------------------------------------------------------- Runner
def test_runner_scales_on_straights():
    r = make_run(["j_runner"])
    score_hand(r, cards("2S 3D 4C 5H 6S"), [], dry_run=True)
    assert r.jokers[0].state["chips"] == 0
    assert score("2S 3D 4C 5H 6S", run=r).total == (50 + 15) * 4
    assert r.jokers[0].state["chips"] == 15
    assert score("AS AD", run=r).total == (32 + 15) * 2
    assert r.jokers[0].state["chips"] == 15
    score("2S 3D 4C 5H 6S", run=r)
    assert r.jokers[0].state["chips"] == 30


def test_runner_not_mutated_when_copied():
    r = make_run(["j_runner"])
    ctx = score_hand(r, cards("AS AD"), [])
    inst = r.jokers[0]
    ctx.result = score_hand(r, cards("2S 3D 4C 5H 6S"), [], dry_run=True).result
    with ctx.copy_scope(inst):
        inst.defn.before(ctx, inst)
    assert inst.state["chips"] == 0


# ---------------------------------------------------------------- Ice Cream
def test_ice_cream_melts():
    r = make_run(["j_ice_cream"])
    score_hand(r, cards("AS AD"), [], dry_run=True)
    assert r.jokers[0].state["chips"] == 100
    assert score("AS AD", run=r).total == 132 * 2
    assert r.jokers[0].state["chips"] == 95
    assert score("AS AD", run=r).total == 127 * 2
    r.jokers[0].state["chips"] = 5
    ctx = score("AS AD", run=r)
    assert ctx.total == 37 * 2
    assert len(ctx.deferred) == 1 and r.jokers  # removal waits for the engine
    for fn in ctx.deferred:
        fn(r)
    assert r.jokers == []


def test_ice_cream_removed_through_engine():
    run = in_round(["j_ice_cream"])
    run.jokers[0].state["chips"] = 10
    assert play(run, "AS AD")["score"] == 42 * 2
    assert run.jokers[0].state["chips"] == 5
    assert play(run, "AS AD")["score"] == 37 * 2
    assert run.jokers == []


# ---------------------------------------------------------------- Ceremonial Dagger
def test_ceremonial_dagger_eats_right_neighbour():
    run = make_run(["j_ceremonial_dagger", "j_egg", "j_joker"])
    step(run, A.SelectBlind())
    assert [j.key for j in run.jokers] == ["j_ceremonial_dagger", "j_joker"]
    assert run.jokers[0].state["mult"] == 4  # Egg sells for $2
    assert score_hand(run, cards("AS AD"), []).total == 32 * (2 + 4 + 4)


def test_ceremonial_dagger_spares_eternal_and_rightmost():
    run = make_run(["j_ceremonial_dagger", "j_joker"])
    run.jokers[1].eternal = True
    run.emit("blind_selected", blind=run.current_blind)
    assert len(run.jokers) == 2 and run.jokers[0].state["mult"] == 0
    run = make_run(["j_joker", "j_ceremonial_dagger"])
    run.emit("blind_selected", blind=run.current_blind)
    assert len(run.jokers) == 2 and run.jokers[1].state["mult"] == 0


def test_ceremonial_dagger_destroyed_joker_does_not_trigger():
    # Burglar right of Dagger is destroyed before its own blind_selected runs.
    run = make_run(["j_ceremonial_dagger", "j_burglar"])
    step(run, A.SelectBlind())
    assert [j.key for j in run.jokers] == ["j_ceremonial_dagger"]
    assert run.round.hands_left == run.hands_per_round
    assert run.jokers[0].state["mult"] == 2 * 3  # Burglar costs $6, sells for $3


# ---------------------------------------------------------------- Loyalty Card
def test_loyalty_card_every_sixth_hand():
    r = make_run(["j_loyalty_card"])
    totals = []
    for _ in range(12):
        # The engine counts each hand before scoring it.
        r.flags["hands_played_total"] = r.flags.get("hands_played_total", 0) + 1
        totals.append(score("AS AD", run=r).total)
    assert totals == [64] * 5 + [256] + [64] * 5 + [256]


def test_loyalty_card_counts_engine_hands():
    run = in_round(["j_loyalty_card"])
    scores = [play(run, "AS AD")["score"] for _ in range(3)]
    assert scores == [64, 64, 64] and run.flags["hands_played_total"] == 3
    # The 6th hand since obtaining it: dry-run preview and real play agree.
    run.flags["hands_played_total"] = 5
    assert score_hand(run, cards("AS AD"), [], dry_run=True).total == 256
    assert play(run, "AS AD")["score"] == 256


def test_loyalty_card_counts_hands_while_debuffed():
    run = in_round(["j_loyalty_card"])
    run.jokers[0].debuffed = True  # e.g. Crimson Heart
    for _ in range(3):
        play(run, "AS AD")
    run.jokers[0].debuffed = False
    run.flags["hands_played_total"] = 5
    assert play(run, "AS AD")["score"] == 256


# ---------------------------------------------------------------- Supernova
def test_supernova_counts_hand_plays():
    run = in_round(["j_supernova"])
    assert play(run, "AS AD")["score"] == 32 * 3
    assert play(run, "KS KD")["score"] == 30 * 4
    assert play(run, "AS")["score"] == 16 * 2
    # dry run previews the next play (count + 1)
    assert score_hand(run, cards("AS AD"), [], dry_run=True).total == 32 * 5
    assert run.hand_play_counts[HandType.PAIR] == 2


# ---------------------------------------------------------------- chance jokers
def _force_chance(monkeypatch, value):
    seen = []

    def chance(self, stream, n, d):
        seen.append(stream)
        return value

    monkeypatch.setattr(ScoreContext, "chance", chance)
    return seen


def test_space_joker_levels_before_scoring(monkeypatch):
    seen = _force_chance(monkeypatch, True)
    r = make_run(["j_space_joker"])
    ctx = score_hand(r, cards("AS AD"), [], dry_run=True)
    assert ctx.total == (25 + 22) * 3 and r.hand_levels[HandType.PAIR] == 1
    assert score("AS AD", run=r).total == (25 + 22) * 3
    assert r.hand_levels[HandType.PAIR] == 2
    assert "space_joker" in seen
    _force_chance(monkeypatch, False)
    assert score("AS AD", run=r).total == (25 + 22) * 3
    assert r.hand_levels[HandType.PAIR] == 2


class _TestTarot(ConsumableDef):
    kind = ConsumableKind.TAROT

    def __init__(self, key):
        self.key = key
        self.name = key

    def use(self, run, targets):
        pass


def test_8_ball_creates_tarots_with_room(monkeypatch):
    from helpers import isolate_registry

    isolate_registry(monkeypatch, CONSUMABLES)
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot_a", _TestTarot("c_test_tarot_a"))
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot_b", _TestTarot("c_test_tarot_b"))
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot_c", _TestTarot("c_test_tarot_c"))
    seen = _force_chance(monkeypatch, True)
    r = make_run(["j_8_ball"])
    ctx = score("8S 8D 8C", run=r)
    assert seen == ["8_ball"] * 3 and len(ctx.deferred) == 3
    assert r.consumables == []  # nothing created until the engine applies effects
    for fn in ctx.deferred:
        fn(r)
    assert len(r.consumables) == r.consumable_slots == 2
    assert all(c.key.startswith("c_test_tarot") for c in r.consumables)

    _force_chance(monkeypatch, False)
    assert score("8S 8D", jokers=["j_8_ball"]).deferred == []


def test_8_ball_ignores_other_ranks(monkeypatch):
    seen = _force_chance(monkeypatch, True)
    assert score("9S 9D", jokers=["j_8_ball"]).deferred == [] and seen == []


# ---------------------------------------------------------------- Gros Michel
def test_gros_michel_mult_and_extinction(monkeypatch):
    r = make_run(["j_gros_michel"])
    assert score("AS AD", run=r).total == 32 * 17
    gm = JOKERS["j_gros_michel"]
    monkeypatch.setattr(r, "chance", lambda s, n, d: False)
    r.emit("round_end", boss=False)
    assert len(r.jokers) == 1 and gm.in_pool(r)
    calls = []

    def chance(stream, n, d):
        calls.append((stream, n, d))
        return True

    monkeypatch.setattr(r, "chance", chance)
    r.emit("round_end", boss=False)
    assert r.jokers == [] and calls == [("gros_michel", 1, 6)]
    assert r.flags["gros_michel_extinct"] is True and not gm.in_pool(r)


def test_gros_michel_uses_run_chance():
    run = make_run(["j_gros_michel"], seed=7)
    rounds = 0
    while run.jokers and rounds < 200:
        run.emit("round_end", boss=False)
        rounds += 1
    assert run.jokers == [] and run.flags["gros_michel_extinct"]
    again = make_run(["j_gros_michel"], seed=7)
    for _ in range(rounds - 1):
        again.emit("round_end", boss=False)
    assert len(again.jokers) == 1  # same seed, same survival streak
