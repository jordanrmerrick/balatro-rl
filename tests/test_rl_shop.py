"""Shop / pack / anytime masks against a tiny fake shop patched into balatro.shop.

The real shop is built by the shop lane in parallel; this fake follows the
contract in balatro/shop/__init__.py and docs/SPEC.md (ShopItem, PackItem,
ShopState, PackState) so the env's buy/sell/pick slots are exercised.
"""

import pytest

np = pytest.importorskip("numpy")

pytest.importorskip("gymnasium")

from test_rl_env import WinRoundPolicy, assert_mask_consistent, assert_obs_valid

import balatro.shop as shop_mod
from balatro import actions as A
from balatro.cards import Card, Enhancement, Rank, Suit
from balatro.engine import leave_shop
from balatro.registry import (
    CONSUMABLES,
    VOUCHERS,
    ConsumableDef,
    ConsumableKind,
    VoucherDef,
)
from balatro.rl import layout as L
from balatro.rl.env import BalatroMacroEnv
from balatro.rl.obs import CARD_ID, ITEM_KINDS
from balatro.state import PackItem, PackState, Phase, ShopItem, ShopState


class _Coin(ConsumableDef):
    """Targetless: +$2 when used."""

    key = "c_rl_test_coin"
    name = "Coin"
    kind = ConsumableKind.PLANET
    cost = 3

    def use(self, run, targets):
        run.money += 2


class _Brush(ConsumableDef):
    """Needs 1-2 hand cards."""

    key = "c_rl_test_brush"
    name = "Brush"
    kind = ConsumableKind.TAROT
    targets = (1, 2)

    def use(self, run, targets):
        pass


class _Coupon(VoucherDef):
    key = "v_rl_test_coupon"
    name = "Coupon"
    cost = 10

    def apply(self, run):
        run.flags["rl_test_coupon"] = True


def _enter_shop(run):
    run.shop = ShopState(
        cards=[
            ShopItem("joker", key="j_joker", cost=2),
            ShopItem("consumable", key="c_rl_test_coin", cost=3),
            ShopItem("card", card=Card(Rank.ACE, Suit.SPADES, Enhancement.GOLD), cost=1),
        ],
        vouchers=["v_rl_test_coupon"],
        packs=[PackItem("arcana", cost=4)],
        reroll_cost=5,
    )
    run.emit("shop_enter")


def _shop_actions(run):
    s = run.shop
    out = []
    for i, it in enumerate(s.cards):
        if not run.can_afford(it.cost):
            continue
        if it.kind == "joker" and len(run.jokers) >= run.joker_slots:
            continue
        if it.kind == "consumable" and len(run.consumables) >= run.consumable_slots:
            out.append(A.BuyAndUse(i))
            continue
        out.append(A.BuyCard(i))
        if it.kind == "consumable":
            out.append(A.BuyAndUse(i))
    out += [A.BuyVoucher(i) for i, k in enumerate(s.vouchers) if run.can_afford(10)]
    out += [A.BuyPack(i) for i, p in enumerate(s.packs) if run.can_afford(p.cost)]
    if s.free_rerolls > 0 or run.can_afford(s.reroll_cost):
        out.append(A.Reroll())
    return out + [A.LeaveShop()]


def _apply_shop_action(run, a):
    s = run.shop
    match a:
        case A.BuyCard(index=i) | A.BuyAndUse(index=i):
            it = s.cards.pop(i)
            run.money -= it.cost
            if it.kind == "joker":
                run.add_joker(it.key)
            elif it.kind == "card":
                run.add_cards_to_deck([it.card])
            elif isinstance(a, A.BuyAndUse):
                CONSUMABLES[it.key].use(run, [])
            else:
                run.add_consumable(it.key)
        case A.BuyVoucher(index=i):
            run.money -= 10
            run.redeem_voucher(s.vouchers.pop(i))
        case A.BuyPack(index=i):
            p = s.packs.pop(i)
            run.money -= p.cost
            _open_pack(run, p)
        case A.Reroll():
            run.money -= s.reroll_cost
            s.reroll_cost += 1
            s.cards = [ShopItem("joker", key="j_hack", cost=6)]
        case A.LeaveShop():
            leave_shop(run)
    return {}


def _open_pack(run, pack, return_phase=Phase.SHOP):
    run.pack = PackState(
        pack=pack,
        choices=[ShopItem("consumable", key="c_rl_test_brush"),
                 ShopItem("joker", key="j_baron")],
        picks_left=1,
        return_phase=return_phase,
    )
    run.phase = Phase.PACK


def _pack_actions(run):
    out = []
    for i, it in enumerate(run.pack.choices):
        if it.kind == "consumable":
            out += [A.PickPackCard(i, t) for t in ((0,), (1,), (0, 1), (0, 2))]
        else:
            out.append(A.PickPackCard(i))
    return out + [A.SkipPack()]


def _apply_pack_action(run, a):
    if isinstance(a, A.PickPackCard):
        it = run.pack.choices.pop(a.index)
        run.flags["rl_test_pick"] = (it.key, a.targets)
        if it.kind == "joker":
            run.add_joker(it.key)
        run.pack.picks_left -= 1
        if run.pack.picks_left > 0:
            return {}
    run.phase = run.pack.return_phase
    run.pack = None
    return {}


@pytest.fixture
def fake_shop(monkeypatch):
    monkeypatch.setitem(CONSUMABLES, _Coin.key, _Coin())
    monkeypatch.setitem(CONSUMABLES, _Brush.key, _Brush())
    monkeypatch.setitem(VOUCHERS, _Coupon.key, _Coupon())
    for name, fn in [("enter_shop", _enter_shop), ("shop_actions", _shop_actions),
                     ("apply_shop_action", _apply_shop_action), ("pack_actions", _pack_actions),
                     ("apply_pack_action", _apply_pack_action), ("open_pack", _open_pack)]:
        monkeypatch.setattr(shop_mod, name, fn)


def _to_shop(money=20, seed=0):
    env = BalatroMacroEnv(round_policy=WinRoundPolicy())
    env.reset(seed=seed)
    env.step(L.OFFSETS["select_blind"])
    assert env.run.phase is Phase.SHOP
    env.run.money = money
    env._advance()
    return env


def _slots(env):
    return {L.slot_name(int(s)) for s in np.flatnonzero(env.action_masks())}


def test_shop_mask_matches_fake_shop(fake_shop):
    env = _to_shop(money=20)
    assert_mask_consistent(env)
    assert _slots(env) == {
        "buy_card[0]", "buy_card[1]", "buy_and_use[1]", "buy_card[2]", "buy_voucher[0]",
        "buy_pack[0]", "reroll", "leave_shop",
    }
    env.run.money = 3
    env._advance()
    assert _slots(env) == {"buy_card[0]", "buy_card[1]", "buy_and_use[1]", "buy_card[2]",
                           "leave_shop"}


def test_shop_observation_items(fake_shop):
    env = _to_shop(money=20)
    obs = env._obs()
    assert_obs_valid(env, obs)
    v = env.vocab
    assert obs["shop_card_ids"][:4].tolist() == [v.id("j_joker"), v.id("c_rl_test_coin"),
                                                 CARD_ID, 0]
    assert obs["shop_card_mask"].tolist() == [1, 1, 1, 0, 0, 0]
    f = obs["shop_card_feats"]
    nk = len(ITEM_KINDS)
    assert f[0, :nk].tolist() == [1, 0, 0, 0, 0, 0]  # joker
    assert f[1, :nk].tolist() == [0, 0, 1, 0, 0, 0]  # planet-kind consumable
    assert f[2, :nk].tolist() == [0, 0, 0, 0, 1, 0]  # playing card
    cost_i = nk + 5
    assert f[0, cost_i] == pytest.approx(0.2) and f[0, cost_i + 1] == 1.0
    assert obs["shop_voucher_ids"][0] == v.id("v_rl_test_coupon")
    assert obs["shop_pack_ids"][0] == v.index["<pack:arcana>"]
    assert obs["shop_pack_feats"][0, :5].tolist() == [1, 0, 0, 0, 0]


def test_buy_sell_and_use_change_state(fake_shop):
    env = _to_shop(money=20)
    _, r, *_ = env.step(L.OFFSETS["buy_card"] + 0)  # joker for $2
    assert r == 0.0 and env.run.money == 18 and [j.key for j in env.run.jokers] == ["j_joker"]
    # shop row shifted: coin is now index 0
    env.step(L.OFFSETS["buy_card"] + 0)
    assert env.run.money == 15 and [c.key for c in env.run.consumables] == ["c_rl_test_coin"]
    assert "use_consumable[0]" in _slots(env) and "sell_consumable[0]" in _slots(env)
    env.step(L.OFFSETS["use_consumable"] + 0)  # targetless use outside a round: +$2
    assert env.run.money == 17 and env.run.consumables == []
    deck_before = len(env.run.deck)
    env.step(L.OFFSETS["buy_card"] + 0)  # gold ace for $1
    assert env.run.money == 16 and len(env.run.deck) == deck_before + 1
    obs = env._obs()
    assert obs["deck"][-1] == pytest.approx(53 / 52)
    sell_value = env.run.joker_sell_value(env.run.jokers[0])
    env.step(L.OFFSETS["sell_joker"] + 0)
    assert env.run.jokers == [] and env.run.money == 16 + sell_value
    env.step(L.OFFSETS["buy_voucher"] + 0)
    assert env.run.vouchers == ["v_rl_test_coupon"] and env.run.flags["rl_test_coupon"]
    assert env._obs()["owned_voucher_ids"][0] == env.vocab.id("v_rl_test_coupon")
    money = env.run.money
    env.step(L.OFFSETS["reroll"])
    assert env.run.money == money - 5 and env.run.shop.reroll_cost == 6
    assert env._obs()["shop_card_ids"][0] == env.vocab.id("j_hack")
    env.step(L.OFFSETS["leave_shop"])
    assert env.run.phase is Phase.BLIND_SELECT and env.run.current_blind.kind == "big"


def test_buy_and_use(fake_shop):
    env = _to_shop(money=20)
    env.step(L.OFFSETS["buy_and_use"] + 1)
    assert env.run.money == 20 - 3 + 2 and env.run.consumables == []


def test_pack_pick_uses_target_chooser(fake_shop):
    env = _to_shop(money=20)
    env.step(L.OFFSETS["buy_pack"] + 0)
    assert env.run.phase is Phase.PACK and env.run.money == 16
    assert_mask_consistent(env)
    assert _slots(env) == {"pick_pack_card[0]", "pick_pack_card[1]", "skip_pack"}
    obs = env._obs()
    assert obs["pack_choice_ids"][:2].tolist() == [env.vocab.id("c_rl_test_brush"),
                                                  env.vocab.id("j_baron")]
    assert obs["pack_choice_mask"].sum() == 2
    # the default chooser takes the most targets, first in engine order: (0, 1)
    assert env.engine_action(L.OFFSETS["pick_pack_card"]) == A.PickPackCard(0, (0, 1))
    env.step(L.OFFSETS["pick_pack_card"] + 0)
    assert env.run.flags["rl_test_pick"] == ("c_rl_test_brush", (0, 1))
    assert env.run.phase is Phase.SHOP


def test_custom_target_chooser(fake_shop):
    def last(run, cands):
        return cands[-1]

    env = _to_shop(money=20)
    env.target_chooser = last
    env.step(L.OFFSETS["buy_pack"] + 0)
    env.step(L.OFFSETS["pick_pack_card"] + 0)
    assert env.run.flags["rl_test_pick"] == ("c_rl_test_brush", (0, 2))


def test_random_actions_with_fake_shop(fake_shop):
    env = BalatroMacroEnv(round_policy=WinRoundPolicy(), max_episode_steps=80)
    rng = np.random.default_rng(5)
    seen = set()
    for seed in range(3):
        _obs, _info = env.reset(seed=seed)
        env.run.money = 40
        env._advance()
        done = False
        while not done:
            assert_mask_consistent(env)
            assert_obs_valid(env, env._obs())
            mask = env.action_masks()
            seen |= {L.slot_name(int(s)).split("[")[0] for s in np.flatnonzero(mask)}
            _, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
            done = term or trunc
    assert {"buy_card", "buy_and_use", "buy_voucher", "buy_pack", "pick_pack_card",
            "skip_pack", "reroll", "leave_shop", "sell_joker"} <= seen


def test_only_unmapped_legal_actions_are_auto_stepped(fake_shop, monkeypatch):
    """A pack choice beyond the padded slots has no slot: the env takes it
    itself so the agent is never left with an all-zero mask."""
    def far_pick_only(run):
        return [A.PickPackCard(9)]

    def pick(run, a):
        run.flags["rl_test_far_pick"] = a.index
        run.phase, run.pack = run.pack.return_phase, None

    monkeypatch.setattr(shop_mod, "pack_actions", far_pick_only)
    monkeypatch.setattr(shop_mod, "apply_pack_action", pick)
    env = _to_shop(money=20)
    _, r, term, trunc, info = env.step(L.OFFSETS["buy_pack"] + 0)
    assert env.run.flags["rl_test_far_pick"] == 9
    assert env.run.phase is Phase.SHOP and info["action_mask"][L.OFFSETS["leave_shop"]]
    assert r == 0.0 and not term and not trunc
