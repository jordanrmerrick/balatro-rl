"""Strategy guidance: potential shaping, strategy features, the swap action,
and loading pre-guidance checkpoints."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from balatro import actions as A
from balatro.engine import step
from balatro.rl import layout as L
from balatro.rl.env import BalatroMacroEnv, RewardConfig
from balatro.rl.model import BalatroPolicy
from balatro.rl.obs import N_SCALARS, SCALAR_NAMES
from balatro.rl.strategy import STRATEGY_FEATURE_NAMES, late_weight, potential
from balatro.shop.items import price
from balatro.state import Phase, ShopItem


def _shop_env(**kw):
    env = BalatroMacroEnv(round_mode="agent", deck="", **kw)
    env.reset(seed=3)
    run = env.run
    step(run, A.SelectBlind())
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.phase is Phase.SHOP
    env._advance()
    return env


def test_late_weight_ramp():
    assert [late_weight(a) for a in (3, 4, 5, 6, 8)] == [0.0, 0.0, 0.5, 1.0, 1.0]


def test_potential_values():
    env = _shop_env()
    run = env.run
    run.jokers.clear()
    run.money = 25
    assert potential(run) == pytest.approx(0.5)
    run.money = 100  # nothing beyond the interest cap
    assert potential(run) == pytest.approx(0.5)
    run.add_joker("j_golden_joker")
    run.ante = 2
    assert potential(run) == pytest.approx(0.5 + 0.2)
    run.add_joker("j_cavendish")
    run.ante = 6  # economy weight gone, xMult full
    assert potential(run) == pytest.approx(0.5 + 0.3)
    run.ante = 5
    assert potential(run) == pytest.approx(0.5 + 0.1 + 0.15)


def test_shaping_telescopes_over_an_episode():
    cfg = RewardConfig(shaping=1.0, shaping_gamma=1.0)
    env = BalatroMacroEnv(round_mode="agent", deck="", reward=cfg, max_episode_steps=400)
    _, info = env.reset(seed=5)
    phi0 = env._phi
    rng = np.random.default_rng(0)
    done = False
    while not done:
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        _, _, term, trunc, info = env.step(a)
        done = term or trunc
    ep = info["episode"]
    final_phi = 0.0 if term else env._phi
    assert ep["shaping"] == pytest.approx(final_phi - phi0, abs=1e-9)


def test_strategy_features_only_when_enabled():
    idx = [SCALAR_NAMES.index(f"strategy_{n}") for n in STRATEGY_FEATURE_NAMES]
    assert idx == list(range(N_SCALARS - len(idx), N_SCALARS))
    off = _shop_env()._obs()["scalars"][idx]
    on = _shop_env(strategy_features=True)._obs()["scalars"][idx]
    assert not off.any() and on.any()


def _full_slots_env():
    env = _shop_env(allow_swap=True)
    run = env.run
    run.jokers.clear()
    for k in ["j_joker", "j_jolly_joker", "j_zany_joker", "j_mad_joker", "j_crazy_joker"]:
        run.add_joker(k)
    run.shop.cards = [ShopItem(kind="joker", key="j_cavendish", cost=8)]
    run.money = 7  # with the cheapest sale (Joker: $1) exactly affords the $8 joker
    env._advance()
    return env


def test_swap_offered_only_when_slots_full_and_affordable():
    env = _full_slots_env()
    run = env.run
    cost = price(run, run.shop.cards[0])
    mask = env.action_masks()
    swaps = [s for s in np.flatnonzero(mask) if L.swap_of(int(s)) is not None]
    sell = run.joker_sell_value(run.jokers[0])
    assert run.money + sell >= cost
    assert sorted(L.swap_of(int(s)) for s in swaps) == [(0, j) for j in range(5)]
    assert not mask[L.OFFSETS["buy_card"]]  # no room: can't buy directly
    off = _shop_env()
    assert not off.action_masks()[L.OFFSETS["swap_joker"]:].any()


def test_swap_sells_then_buys():
    env = _full_slots_env()
    run = env.run
    env.step(L.swap_slot(0, 2))
    keys = [j.key for j in run.jokers]
    assert "j_zany_joker" not in keys and "j_cavendish" in keys and len(keys) == 5
    assert env.shop_counts["swaps"] == 1 and env.shop_counts["sells"] == 1


def test_old_checkpoint_loads_and_new_inputs_start_inert(tmp_path):
    from balatro.rl.ppo import PPOConfig, build_model, init_from_checkpoint

    env = _shop_env(strategy_features=True)
    cfg = PPOConfig(d_model=32, n_layers=1, n_heads=2, ff_dim=64)
    old = build_model(cfg, len(env.vocab))
    sd = old.state_dict()
    # Simulate a checkpoint from before the strategy scalars and the swap head.
    k = "global_proj.scalars.0.weight"
    n_strat = len(STRATEGY_FEATURE_NAMES)
    sd[k] = sd[k][:, :-n_strat].clone()
    for name in [n for n in sd if n.startswith("swap_")]:
        del sd[name]
    torch.save({"model": {n: v.clone() for n, v in sd.items()}, "vocab": env.vocab.tokens,
                "config": {"d_model": 32, "n_layers": 1, "n_heads": 2, "ff_dim": 64}},
               tmp_path / "old.pt")
    new = build_model(cfg, len(env.vocab))
    rep = init_from_checkpoint(new, tmp_path / "old.pt", env.vocab.tokens)
    assert rep["widened_keys"] == [k] and all(m.startswith("swap_") for m in rep["missing_keys"])
    obs = {kk: torch.as_tensor(v)[None] for kk, v in env._obs().items()}
    obs_zero = {kk: v.clone() for kk, v in obs.items()}
    obs_zero["scalars"][:, -n_strat:] = 0
    l1, _ = new(obs)
    l2, _ = new(obs_zero)
    torch.testing.assert_close(l1, l2)  # new inputs have zero weight
    assert isinstance(new, BalatroPolicy)


def test_preset_v2_values():
    from balatro.rl.strategy import SHAPING_PRESETS

    env = _shop_env()
    run = env.run
    run.jokers.clear()
    run.ante = 2
    run.money = 50  # $25 over the cap: full early excess penalty
    w = SHAPING_PRESETS["v2"]
    assert potential(run, w) == pytest.approx(0.5 - 0.25)
    run.add_joker("j_golden_joker")
    assert potential(run, w) == pytest.approx(0.5 - 0.25 + 0.4)
    run.ante = 6  # late game: no excess penalty, no economy weight
    assert potential(run, w) == pytest.approx(0.5)
    assert potential(run, SHAPING_PRESETS["v1"]) == pytest.approx(0.5)


def test_preset_v3_values():
    from balatro.rl.strategy import SHAPING_PRESETS

    env = _shop_env()
    run = env.run
    run.jokers.clear()
    run.vouchers.clear()
    w = SHAPING_PRESETS["v3"]
    run.ante, run.money = 6, 50  # late game, $25 over the cap: full late penalty
    assert potential(run, w) == pytest.approx(0.5 - 0.25)
    run.vouchers += ["v_grabber", "v_wasteful"]
    assert potential(run, w) == pytest.approx(0.5 - 0.25 + 0.5)
    run.ante = 2  # early: the early penalty instead, same size
    assert potential(run, w) == pytest.approx(0.5 - 0.25 + 0.5)
    assert potential(run, SHAPING_PRESETS["v2"]) == pytest.approx(0.5 - 0.25)


def test_strategic_entropy_coefficient_only_changes_shop_rows():
    from balatro.rl.ppo import CARD_SLOTS

    env = _shop_env()
    assert not env.action_masks()[CARD_SLOTS].any()  # shop state: strategic row
