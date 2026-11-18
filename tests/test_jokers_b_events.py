"""Run-event, economy and rule-change jokers from lane jokers_b, tested through the engine
or ``run.emit``."""

from balatro import actions as A
from balatro.cards import Enhancement, Rank, Suit, cards
from balatro.engine import step
from balatro.hands import SECRET_HANDS, HandType
from balatro.registry import (
    BOSSES,
    CONSUMABLES,
    JOKERS,
    TAGS,
    BossDef,
    ConsumableDef,
    ConsumableKind,
    Rarity,
    TagDef,
)
from balatro.scoring import score_hand
from balatro.state import BlindInfo, ConsumableInstance, PackItem, Phase, Run
from helpers import make_run, score

PAIR = 32 * 2


def force_chance(monkeypatch, mult):
    monkeypatch.setattr(Run, "prob_mult", property(lambda self: mult))


def win_blind(run):
    """Select the current blind and win it with one card (3 hands left)."""
    step(run, A.SelectBlind())
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.phase is Phase.SHOP


def joker(run, key):
    return next(j for j in run.jokers if j.key == key)


class _Planet(ConsumableDef):
    key = "c_test_planet"
    name = "Test Planet"
    kind = ConsumableKind.PLANET


class _Tarot(ConsumableDef):
    key = "c_test_tarot"
    name = "Test Tarot"
    kind = ConsumableKind.TAROT


# --------------------------------------------------------------- hand size / discards
def test_juggler_and_drunkard_round_resources():
    run = make_run(["j_juggler", "j_drunkard"])
    assert run.hand_size == 9 and run.discards_per_round == 4
    step(run, A.SelectBlind())
    assert len(run.round.hand) == 9 and run.round.discards_left == 4


def test_turtle_bean_shrinks_then_disappears():
    run = make_run(["j_turtle_bean"])
    assert run.hand_size == 13
    win_blind(run)
    assert run.hand_size == 12
    for _ in range(4):
        run.emit("round_end", boss=False)
    assert run.jokers == [] and run.hand_size == 8


# --------------------------------------------------------------- cash-out money
def test_end_of_round_money_jokers():
    run = make_run(["j_golden_joker", "j_cloud_9", "j_rocket", "j_to_the_moon"])
    run.money = 10
    win_blind(run)
    # $10 + blind 3 + 3 hands + interest 2 + golden 4 + cloud 9 (four 9s) 4
    # + rocket 1 + to the moon 2
    assert run.money == 10 + 3 + 3 + 2 + 4 + 4 + 1 + 2
    assert run.flags["last_cashout"]["jokers"] == 4 + 4 + 1 + 2


def test_rocket_raises_after_boss():
    run = make_run(["j_rocket"])
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["dollars"] == 1
    run.emit("round_end", boss=True)
    assert JOKERS["j_rocket"].end_of_round_money(run, run.jokers[0]) == 3


def test_to_the_moon_respects_cap_and_green_deck():
    run = make_run(["j_to_the_moon"])
    d, inst = JOKERS["j_to_the_moon"], run.jokers[0]
    run.money = 100
    assert d.end_of_round_money(run, inst) == 5
    run.no_interest = True
    assert d.end_of_round_money(run, inst) == 0


def test_cloud_9_ignores_stone_nines():
    run = make_run(["j_cloud_9"])
    nine = next(c for c in run.deck if c.rank is Rank.NINE)
    nine.enhancement = Enhancement.STONE
    assert JOKERS["j_cloud_9"].end_of_round_money(run, run.jokers[0]) == 3


def test_gift_card_adds_sell_value(monkeypatch):
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot", _Tarot())
    run = make_run(["j_gift_card", "j_joker"])
    run.add_consumable("c_test_tarot")
    assert [run.joker_sell_value(j) for j in run.jokers] == [3, 1]
    run.emit("round_end", boss=False)
    run.emit("round_end", boss=False)
    assert [run.joker_sell_value(j) for j in run.jokers] == [5, 3]
    assert run.consumables[0].extra_sell_value == 2


# --------------------------------------------------------------- discards
def test_faceless_joker_three_faces_at_once():
    run = make_run(["j_faceless_joker"])
    run.emit("discard", cards=cards("KS QD JC"), first=True)
    assert run.money == 4 + 5
    run.emit("discard", cards=cards("KS QD 3C"), first=False)
    debuffed = cards("KS QD JC")
    debuffed[0].debuffed = True
    run.emit("discard", cards=debuffed, first=False)
    assert run.money == 9


def test_mail_in_rebate_pays_per_matching_rank():
    run = make_run(["j_mail_in_rebate"])
    run.jokers[0].state["rank"] = int(Rank.ACE)
    run.emit("discard", cards=cards("AS AD 3C"), first=True)
    assert run.money == 4 + 10


def test_mail_in_rebate_through_engine():
    run = make_run(["j_mail_in_rebate"])
    step(run, A.SelectBlind())
    target = run.round.hand[0].rank
    run.jokers[0].state["rank"] = int(target)
    n = sum(1 for c in run.round.hand[:3] if c.rank is target)
    step(run, A.Discard((0, 1, 2)))
    assert run.money == 4 + 5 * n


def test_mail_in_rebate_rank_from_deck():
    run = make_run(["j_mail_in_rebate"])
    for c in run.deck:
        if c.rank is not Rank.SEVEN:
            c.enhancement = Enhancement.STONE
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["rank"] == 7
    for c in run.deck:
        c.enhancement = Enhancement.STONE
    run.emit("round_end", boss=False)
    assert run.jokers[0].state["rank"] == 14


def test_trading_card_destroys_single_first_discard():
    run = make_run(["j_trading_card"])
    step(run, A.SelectBlind())
    doomed = run.round.hand[0]
    step(run, A.Discard((0,)))
    assert run.money == 4 + 3 and len(run.deck) == 51
    assert all(c.uid != doomed.uid for c in run.deck + run.round.discard_pile)
    step(run, A.Discard((0,)))  # not the first discard
    assert run.money == 7 and len(run.deck) == 51


def test_trading_card_ignores_multi_card_discard():
    run = make_run(["j_trading_card"])
    step(run, A.SelectBlind())
    step(run, A.Discard((0, 1)))
    assert run.money == 4 and len(run.deck) == 52


def test_ramen_decays_and_is_eaten():
    run = make_run(["j_ramen"])
    run.emit("discard", cards=cards("2S 3S 4S 5S 6S"), first=True)
    assert run.jokers[0].state["xmult"] == 1.95
    assert score("AS AD", run=run).total == int(PAIR * 1.95)
    run.jokers[0].state["xmult"] = 1.02
    run.emit("discard", cards=cards("2S 3S"), first=False)
    assert run.jokers == []


# --------------------------------------------------------------- round end
def test_popcorn_loses_four_per_round():
    run = make_run(["j_popcorn"])
    run.emit("round_end", boss=False)
    assert score("AS AD", run=run).total == 32 * 18
    for _ in range(3):
        run.emit("round_end", boss=False)
    assert run.jokers[0].state["mult"] == 4
    run.emit("round_end", boss=False)
    assert run.jokers == []


def test_cavendish_extinction_roll(monkeypatch):
    run = make_run(["j_cavendish"])
    force_chance(monkeypatch, 0)
    run.emit("round_end", boss=False)
    assert len(run.jokers) == 1
    force_chance(monkeypatch, 1000)
    run.emit("round_end", boss=False)
    assert run.jokers == []


def test_to_do_list_target_and_payout():
    run = make_run(["j_to_do_list"])
    inst = run.jokers[0]
    assert inst.state["hand"] != HandType.HIGH_CARD.value  # rolled on add
    inst.state["hand"] = HandType.PAIR.value
    assert score("AS AD", run=run).money == 4
    assert score("AS KD", run=run).money == 0
    seen = set()
    for _ in range(30):
        before = inst.state["hand"]
        run.emit("round_end", boss=False)
        assert inst.state["hand"] != before
        seen.add(inst.state["hand"])
    assert not seen & {h.value for h in SECRET_HANDS}  # secret hands not yet played


def test_ancient_joker_suit_changes():
    run = make_run(["j_ancient_joker"])
    inst = run.jokers[0]
    for _ in range(20):
        before = inst.state["suit"]
        run.emit("round_end", boss=False)
        assert inst.state["suit"] != before and Suit(inst.state["suit"])


# --------------------------------------------------------------- blind select
def test_madness_on_small_and_big_only():
    run = make_run(["j_madness", "j_joker", "j_golden_joker"])
    joker(run, "j_golden_joker").eternal = True
    run.emit("blind_selected", blind=BlindInfo("small"))
    assert [j.key for j in run.jokers] == ["j_madness", "j_golden_joker"]
    assert run.jokers[0].state["xmult"] == 1.5
    run.emit("blind_selected", blind=BlindInfo("boss"))
    assert run.jokers[0].state["xmult"] == 1.5
    run.emit("blind_selected", blind=BlindInfo("big"))  # nothing to destroy, still gains
    assert run.jokers[0].state["xmult"] == 2.0 and len(run.jokers) == 2
    assert score("AS AD", run=run).total == PAIR * 2


def test_madness_through_engine():
    run = make_run(["j_madness", "j_joker"])
    step(run, A.SelectBlind())
    assert [j.key for j in run.jokers] == ["j_madness"]


def test_riff_raff_creates_two_commons():
    run = make_run(["j_riff_raff"])
    step(run, A.SelectBlind())
    assert len(run.jokers) == 3
    assert all(j.defn.rarity is Rarity.COMMON for j in run.jokers[1:])


def test_riff_raff_needs_room():
    one_slot = make_run(["j_riff_raff"] + ["j_joker"] * 3)
    step(one_slot, A.SelectBlind())
    assert len(one_slot.jokers) == 5
    full = make_run(["j_riff_raff"] + ["j_joker"] * 4)
    step(full, A.SelectBlind())
    assert len(full.jokers) == 5


# --------------------------------------------------------------- consumables / shop events
def test_constellation_counts_planets(monkeypatch):
    monkeypatch.setitem(CONSUMABLES, "c_test_planet", _Planet())
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot", _Tarot())
    run = make_run(["j_constellation"])
    for _ in range(2):
        run.emit("consumable_used", cons=ConsumableInstance("c_test_planet"))
    run.emit("consumable_used", cons=ConsumableInstance("c_test_tarot"))
    assert run.jokers[0].state["xmult"] == 1.2
    assert score("AS AD", run=run).total == int(PAIR * 1.2)


def test_hologram_counts_added_cards():
    run = make_run(["j_hologram"])
    run.add_cards_to_deck(cards("2S 3S"))
    assert run.jokers[0].state["xmult"] == 1.5
    assert score("AS AD", run=run).total == int(PAIR * 1.5)


def test_red_card_and_flash_card():
    run = make_run(["j_red_card", "j_flash_card"])
    run.emit("pack_skipped", pack=PackItem("arcana"))
    for _ in range(3):
        run.emit("shop_reroll")
    assert [j.state["mult"] for j in run.jokers] == [3, 6]
    assert score("AS AD", run=run).total == 32 * 11


def test_hallucination_on_pack_open(monkeypatch):
    from helpers import isolate_registry

    isolate_registry(monkeypatch, CONSUMABLES)
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot", _Tarot())
    run = make_run(["j_hallucination"])
    force_chance(monkeypatch, 0)
    run.emit("pack_opened", pack=PackItem("buffoon"))
    assert run.consumables == []
    force_chance(monkeypatch, 1000)
    run.emit("pack_opened", pack=PackItem("buffoon"))
    assert [c.key for c in run.consumables] == ["c_test_tarot"]


# --------------------------------------------------------------- sell effects
class _DoubleTag(TagDef):
    key = "tag_double"
    name = "Double Tag"


def test_diet_cola_sell_gives_double_tag(monkeypatch):
    monkeypatch.setitem(TAGS, "tag_double", _DoubleTag())
    run = make_run(["j_diet_cola"])
    step(run, A.SellJoker(0))
    assert [t.key for t in run.tags] == ["tag_double"] and run.money == 4 + 3


class _WallOfHearts(BossDef):
    key = "bl_test_wall_of_hearts"
    name = "Test Wall of Hearts"
    size = 4.0

    def debuffs_card(self, run, card):
        return card.suit is Suit.HEARTS


def _to_boss(run, monkeypatch):
    monkeypatch.setitem(BOSSES, "bl_test_wall_of_hearts", _WallOfHearts())
    run.blinds[2].boss_key = "bl_test_wall_of_hearts"
    run.blind_index = 2
    step(run, A.SelectBlind())


def test_luchador_disables_boss(monkeypatch):
    run = make_run(["j_luchador"])
    _to_boss(run, monkeypatch)
    r = run.round
    assert r.boss_active and r.target == 1200
    assert any(c.debuffed for c in r.hand + r.draw_pile)
    step(run, A.SellJoker(0))
    assert not r.boss_active and r.target == 600
    assert not any(c.debuffed for c in r.hand + r.draw_pile)
    heart = next(c for c in r.hand + r.draw_pile if c.suit is Suit.HEARTS)
    ctx = score_hand(run, [heart], [], dry_run=True)  # scoring no longer sees the boss
    assert not ctx.boss_active and ctx.total == 5 + heart.base_chips()


def test_luchador_does_nothing_outside_boss():
    run = make_run(["j_luchador"])
    step(run, A.SelectBlind())
    step(run, A.SellJoker(0))
    assert run.round.target == 300 and run.money == 4 + 2


def test_debuffed_luchador_does_not_disable(monkeypatch):
    run = make_run(["j_luchador"])
    _to_boss(run, monkeypatch)
    run.jokers[0].debuffed = True
    step(run, A.SellJoker(0))
    assert run.round.boss_active and run.round.target == 1200
