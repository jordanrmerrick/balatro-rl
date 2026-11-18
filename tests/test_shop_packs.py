import pytest
from test_shop_support import add_voucher_def, events, isolate_content, shop_run

from balatro import actions as A
from balatro.cards import Edition, Enhancement, Seal
from balatro.engine import IllegalAction, legal_actions, new_run, step
from balatro.hands import HandType
from balatro.registry import CONSUMABLES, JOKERS, ConsumableKind, Rarity
from balatro.shop import items as I
from balatro.shop import open_pack
from balatro.shop import packs as P
from balatro.state import PackItem, Phase


@pytest.fixture
def content(monkeypatch):
    return isolate_content(monkeypatch)


def _open(run, kind, size="normal", return_phase=Phase.SHOP):
    open_pack(run, PackItem(kind, size), return_phase)
    return run.pack


@pytest.mark.parametrize("kind,size,shown,picks", [
    ("arcana", "normal", 3, 1), ("arcana", "jumbo", 5, 1), ("arcana", "mega", 5, 2),
    ("celestial", "normal", 3, 1), ("celestial", "jumbo", 5, 1), ("celestial", "mega", 5, 2),
    ("standard", "normal", 3, 1), ("standard", "jumbo", 5, 1), ("standard", "mega", 5, 2),
    ("spectral", "normal", 2, 1), ("spectral", "jumbo", 4, 1), ("spectral", "mega", 4, 2),
])
def test_pack_sizes(content, kind, size, shown, picks):
    # Enough throwaway cards that no pool runs dry.
    for i in range(6):
        for ck in ConsumableKind:
            key = f"c_t_fill_{ck.value}_{i}"
            content.setitem(CONSUMABLES, key, type(key, (CONSUMABLES["c_t_cash"].__class__,),
                                                   {"key": key, "kind": ck})())
    run = shop_run(seed=2)
    ps = _open(run, kind, size)
    assert len(ps.choices) == shown and ps.picks_left == picks
    assert run.phase is Phase.PACK
    want = {"arcana": "tarot", "celestial": "planet", "spectral": "spectral"}.get(kind)
    for item in ps.choices:
        if kind == "standard":
            assert item.kind == "card"
        else:
            assert item.kind == "consumable" and CONSUMABLES[item.key].kind.value == want
    keys = [i.key for i in ps.choices if i.key]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("size,shown,picks", [("normal", 2, 1), ("jumbo", 4, 1), ("mega", 4, 2)])
def test_buffoon_pack(content, size, shown, picks):
    for i in range(6):
        key = f"j_t_fill_{i}"
        content.setitem(JOKERS, key, type(key, (JOKERS["j_t_common_a"].__class__,),
                                          {"key": key})())
    run = shop_run(seed=3)
    ps = _open(run, "buffoon", size)
    assert len(ps.choices) == shown and ps.picks_left == picks
    assert all(i.kind == "joker" and JOKERS[i.key].rarity is not Rarity.LEGENDARY
               for i in ps.choices)
    first = ps.choices[0].key
    step(run, A.PickPackCard(0))
    assert run.jokers[-1].key == first
    if picks == 2:
        assert run.phase is Phase.PACK and run.pack.picks_left == 1
        step(run, A.PickPackCard(0))
    assert run.phase is Phase.SHOP and run.pack is None
    assert len(run.jokers) == picks


def test_pack_costs_and_weights(content):
    run = new_run(seed=4)
    assert [I.make_pack(run, "arcana", s).cost for s in ("normal", "jumbo", "mega")] == [4, 6, 8]
    total = sum(w for *_, w in I.PACK_WEIGHTS)
    assert round(total, 2) == 22.42
    n = 20000
    got = {}
    for _ in range(n):
        p = I.random_pack(run)
        got[p.kind] = got.get(p.kind, 0) + 1
    for kind, w in [("arcana", 6.5), ("celestial", 6.5), ("standard", 6.5),
                    ("buffoon", 1.95), ("spectral", 0.97)]:
        assert abs(got[kind] / n - w / total) < 0.012


def test_buffoon_pick_needs_slot(content):
    run = shop_run(seed=3, jokers=["j_t_common_a"] * 5)
    _open(run, "buffoon")
    assert legal_actions(run) == [A.SkipPack()]
    with pytest.raises(IllegalAction):
        step(run, A.PickPackCard(0), validate=False)


def test_buffoon_stickers(content):
    run = shop_run(seed=3)
    run.shop.cards = []  # free the two commons for the pack
    run.sticker_odds = {"eternal": 1.0, "perishable": 0.0, "rental": 1.0}
    _open(run, "buffoon")
    step(run, A.PickPackCard(0))
    j = run.jokers[-1]
    assert j.eternal and j.rental


def test_arcana_pack_hand_and_targets(content):
    run = shop_run(seed=5, jokers=["j_t_recorder"])
    ps = _open(run, "arcana", "mega")
    hand = run.round.hand
    assert len(hand) == run.hand_size == 8
    deck_ids = {c.uid for c in run.deck}
    assert all(c.uid in deck_ids for c in hand)
    assert ps.state["pack_hand"]
    keys = [i.key for i in ps.choices]
    assert sorted(keys) == ["c_t_cash", "c_t_gild"]  # the whole (deduplicated) tarot pool
    acts = legal_actions(run)
    gi = keys.index("c_t_gild")
    gild_targets = [a.targets for a in acts if isinstance(a, A.PickPackCard) and a.index == gi]
    assert len(gild_targets) == 8 + 28  # 1 or 2 of 8 cards
    target = hand[3]
    step(run, A.PickPackCard(gi, (3,)))
    assert target.enhancement is Enhancement.GOLD
    assert run.flags["consumables_used"] == {"tarot": 1}
    assert run.phase is Phase.PACK and run.pack.picks_left == 1
    step(run, A.SkipPack())
    assert run.round is None and run.phase is Phase.SHOP
    # The change lives on the deck card.
    assert sum(c.enhancement is Enhancement.GOLD for c in run.deck) == 1
    assert ("pack_skipped", "arcana") in events(run)


def test_arcana_bad_targets_rejected(content):
    run = shop_run(seed=5)
    ps = _open(run, "arcana", "mega")
    gi = [i.key for i in ps.choices].index("c_t_gild")
    with pytest.raises(IllegalAction):
        step(run, A.PickPackCard(gi, ()), validate=False)
    with pytest.raises(IllegalAction):
        step(run, A.PickPackCard(gi, (0, 1, 2)), validate=False)
    assert run.consumables == [] and len(run.pack.choices) == 2


def test_spectral_pack_uses_hand(content):
    run = shop_run(seed=6)
    _open(run, "spectral")
    keys = [i.key for i in run.pack.choices]
    assert keys == ["c_t_seal"]  # only one non-hidden spectral; no duplicates
    assert len(run.round.hand) == 8
    card = run.round.hand[0]
    step(run, A.PickPackCard(0, (0,)))
    assert card.seal is Seal.RED and run.round is None and run.phase is Phase.SHOP


def test_celestial_pack_used_immediately(content):
    run = shop_run(seed=7)
    ps = _open(run, "celestial")
    assert run.round is None  # no hand for celestial packs
    # Secret-hand planet (Eris) is not offered before Flush Five is played.
    assert {i.key for i in ps.choices} == {"c_t_pluto", "c_t_mercury"}
    k = ps.choices[0].key
    step(run, A.PickPackCard(0))
    hand = CONSUMABLES[k].hand_type
    assert run.hand_levels[hand] == 2 and run.consumables == []


def test_telescope(content):
    add_voucher_def(content, "v_telescope")
    run = shop_run(seed=8)
    run.vouchers.append("v_telescope")
    run.hand_play_counts[HandType.PAIR] = 3
    run.hand_play_counts[HandType.HIGH_CARD] = 2
    for _ in range(10):
        ps = _open(run, "celestial")
        assert ps.choices[0].key == "c_t_mercury"
        step(run, A.SkipPack())
    # Ties go to the stronger hand.
    run.hand_play_counts[HandType.HIGH_CARD] = 3
    assert P.most_played_planet(run) == "c_t_mercury"


def test_omen_globe(content):
    run = shop_run(seed=9)
    run.vouchers.append("v_omen_globe")
    kinds = []
    for _ in range(300):
        ps = _open(run, "arcana")
        kinds += [CONSUMABLES[i.key].kind for i in ps.choices]
        step(run, A.SkipPack())
    frac = kinds.count(ConsumableKind.SPECTRAL) / len(kinds)
    assert 0.12 < frac < 0.28


def test_no_spectrals_without_omen_globe(content):
    run = shop_run(seed=9)
    for _ in range(50):
        ps = _open(run, "arcana")
        assert all(CONSUMABLES[i.key].kind is ConsumableKind.TAROT for i in ps.choices)
        step(run, A.SkipPack())


def test_soul_and_black_hole(content):
    run = shop_run(seed=10)
    content.setattr(P, "SOUL_ODDS", 1.0)
    ps = _open(run, "arcana")
    # Only one Soul exists at a time (no Showman).
    assert [i.key for i in ps.choices].count("c_soul") == 1
    step(run, A.PickPackCard([i.key for i in ps.choices].index("c_soul")))
    assert JOKERS[run.jokers[-1].key].rarity is Rarity.LEGENDARY
    ps = _open(run, "celestial")
    assert ps.choices[0].key == "c_black_hole"
    step(run, A.PickPackCard(0))
    assert all(lv == 2 for lv in run.hand_levels.values())
    ps = _open(run, "spectral")
    assert ps.choices[0].key == "c_black_hole"  # Black Hole's roll wins in Spectral packs


def test_soul_never_in_shop(content):
    run = new_run(seed=1)
    run.joker_rate = 0
    run.spectral_rate = 4
    assert all(I.main_row_item(run).key not in ("c_soul", "c_black_hole") for _ in range(300))


def test_standard_pack_cards(content):
    run = shop_run(seed=11)
    n = enh = seals = eds = 0
    for _ in range(400):
        ps = _open(run, "standard", "jumbo")
        for i in ps.choices:
            n += 1
            enh += i.card.enhancement is not None
            seals += i.card.seal is not None
            eds += i.card.edition is not None
            assert i.card.edition is not Edition.NEGATIVE
        step(run, A.SkipPack())
    assert abs(enh / n - 0.4) < 0.04
    assert abs(seals / n - 0.2) < 0.03
    assert abs(eds / n - 0.08) < 0.02  # foil 4% + holo 2.8% + poly 1.2% at double odds
    ps = _open(run, "standard")
    card = ps.choices[1].card
    step(run, A.PickPackCard(1))
    assert len(run.deck) == 53 and run.deck[-1] is card


def test_tag_opened_pack_returns_to_blind_select(content):
    run = new_run(seed=12)
    open_pack(run, PackItem("arcana", "normal"), Phase.BLIND_SELECT)
    assert run.phase is Phase.PACK and len(run.round.hand) == 8
    step(run, A.SkipPack())
    assert run.phase is Phase.BLIND_SELECT and run.round is None and run.pack is None


def test_second_pack_queues(content):
    run = new_run(seed=12)
    open_pack(run, PackItem("buffoon", "normal"), Phase.BLIND_SELECT)
    open_pack(run, PackItem("celestial", "normal"), Phase.BLIND_SELECT)
    assert run.pack.pack.kind == "buffoon"
    step(run, A.SkipPack())
    assert run.phase is Phase.PACK and run.pack.pack.kind == "celestial"
    step(run, A.SkipPack())
    assert run.phase is Phase.BLIND_SELECT and run.pack is None


def test_pack_hand_from_pack_size_and_deck(content):
    run = shop_run(seed=13)
    run.base_hand_size = 5
    _open(run, "arcana")
    assert len(run.round.hand) == 5 and len(run.round.draw_pile) == 47
