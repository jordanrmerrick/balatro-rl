"""BalatroMacroEnv: reset/step, masks vs engine.legal_actions, observations, rewards."""

import pytest

np = pytest.importorskip("numpy")

pytest.importorskip("gymnasium")

from balatro import actions as A
from balatro.engine import legal_actions
from balatro.policy import GreedyRoundPolicy
from balatro.registry import JOKERS, JokerDef, Rarity
from balatro.rl import layout as L
from balatro.rl.env import BalatroMacroEnv, EnvSpec, RewardConfig
from balatro.rl.obs import SCALAR_NAMES, UNK_ID, observation_shapes
from balatro.state import Phase


class WinRoundPolicy:
    """Test policy: makes every blind trivially beatable, then plays greedily."""

    def act(self, run):
        run.round.target = 1
        return GreedyRoundPolicy().act(run)


class LoseRoundPolicy:
    def act(self, run):
        run.round.target = 10**12
        return A.PlayHand((0,))


def assert_mask_consistent(env):
    """Every unmasked slot maps to a legal engine action, and every legal
    engine action that has a slot is unmasked."""
    run = env.run
    mask = env.action_masks()
    if run.phase in (Phase.WON, Phase.GAME_OVER):
        assert not mask.any()
        return
    legal = legal_actions(run)
    for a in legal:
        s = L.slot_of(a)
        if s is not None:
            assert mask[s], f"legal {a} has masked slot {L.slot_name(s)}"
    for s in np.flatnonzero(mask):
        assert env.engine_action(int(s)) in legal, L.slot_name(int(s))
        assert L.slot_of(env.engine_action(int(s))) == s
    assert run.phase is not Phase.ROUND


def assert_obs_valid(env, obs):
    shapes = observation_shapes()
    assert set(obs) == set(shapes)
    for k, (shape, dtype) in shapes.items():
        assert obs[k].shape == shape and obs[k].dtype == dtype, k
    assert env.observation_space.contains(obs)


def random_rollout(env, seed, n_episodes, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    trace = []
    obs, info = env.reset(seed=seed)
    for _ in range(n_episodes):
        done = False
        while not done:
            assert_mask_consistent(env)
            assert_obs_valid(env, obs)
            assert np.array_equal(info["action_mask"], env.action_masks())
            a = int(rng.choice(np.flatnonzero(info["action_mask"])))
            obs, r, term, trunc, info = env.step(a)
            trace.append((a, r, obs["scalars"].tobytes(), obs["joker_ids"].tobytes()))
            done = term or trunc
        assert "episode" in info
        obs, info = env.reset()
    return trace


def test_random_masked_actions_are_legal_and_complete():
    env = BalatroMacroEnv()
    trace = random_rollout(env, seed=0, n_episodes=15)
    assert len(trace) >= 15


def test_random_actions_with_jokers_and_winning_rounds():
    env = BalatroMacroEnv(round_policy=WinRoundPolicy(), max_episode_steps=60)
    _obs, _info = env.reset(seed=3)
    for k in ("j_joker", "j_hack", "j_baron"):
        env.run.add_joker(k)
    env.run.money = 30
    env._advance()  # refresh the mask after editing the run
    rng = np.random.default_rng(1)
    names = set()
    for _ in range(60):
        assert_mask_consistent(env)
        mask = env.action_masks()
        names |= {L.slot_name(int(s)).split("[")[0] for s in np.flatnonzero(mask)}
        _, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
        if term or trunc:
            break
    assert {"select_blind", "skip_blind", "sell_joker", "move_joker_right", "leave_shop"} <= names


def test_deterministic_under_seed():
    a = random_rollout(BalatroMacroEnv(), seed=42, n_episodes=4, rng_seed=7)
    b = random_rollout(BalatroMacroEnv(), seed=42, n_episodes=4, rng_seed=7)
    assert a == b
    c = random_rollout(BalatroMacroEnv(), seed=43, n_episodes=4, rng_seed=7)
    assert a != c


def test_reset_with_run_seed_option():
    env = BalatroMacroEnv()
    env.reset(seed=0, options={"run_seed": 1234})
    assert env.run.seed == 1234 and env.run_seed == 1234


def test_rewards_clear_skip_and_win():
    env = BalatroMacroEnv(round_policy=WinRoundPolicy(),
                          reward=RewardConfig(blind_cleared=1.0, win=10.0, blind_skipped=0.25))
    _, info = env.reset(seed=0)
    env.run.win_ante = 1
    _, r, term, _, info = env.step(L.OFFSETS["skip_blind"])
    assert r == 0.25 and env.run.blind_index == 1 and not term
    _, r, term, _, info = env.step(L.OFFSETS["select_blind"])  # big blind
    assert r == 1.0 and env.run.phase is Phase.SHOP and info["blinds_cleared"] == 1
    _, r, _, _, _ = env.step(L.OFFSETS["leave_shop"])
    assert r == 0.0 and env.run.current_blind.kind == "boss"
    mask = env.action_masks()
    assert mask[L.OFFSETS["select_blind"]] and not mask[L.OFFSETS["skip_blind"]]
    _, r, term, trunc, info = env.step(L.OFFSETS["select_blind"])
    assert r == 11.0 and term and not trunc
    assert info["episode"] == {"r": 12.25, "l": 4, "ante": 2, "blinds_cleared": 2, "won": True,
                               "hands_played": 2, "rerolls": 0, "sells": 0, "swaps": 0,
                               "swap_failed": 0, "shaping": 0.0}
    assert not info["action_mask"].any()


def test_game_over_reward():
    env = BalatroMacroEnv(round_policy=LoseRoundPolicy(), reward=RewardConfig(game_over=-0.5))
    env.reset(seed=0)
    _, r, term, _, info = env.step(L.OFFSETS["select_blind"])
    assert r == -0.5 and term and env.run.phase is Phase.GAME_OVER
    assert info["episode"]["blinds_cleared"] == 0 and info["episode"]["l"] == 1


def test_masked_action_raises():
    env = BalatroMacroEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(L.OFFSETS["leave_shop"])


def test_truncation_on_free_joker_moves():
    env = BalatroMacroEnv(max_episode_steps=3)
    env.reset(seed=0)
    env.run.add_joker("j_joker")
    env.run.add_joker("j_hack")
    env._advance()
    for i in range(3):
        _, r, term, trunc, info = env.step(L.OFFSETS["move_joker_right"])
        assert r == 0.0 and not term
    assert trunc and info["episode"]["l"] == 3
    assert [j.key for j in env.run.jokers] == ["j_hack", "j_joker"]  # swapped 3 times


def test_joker_observation_order_and_features():
    env = BalatroMacroEnv()
    env.reset(seed=0)
    env.run.add_joker("j_joker")
    env.run.add_joker("j_ride_the_bus").state["mult"] = 3
    env.run.money = 25
    env._advance()
    obs = env._obs()
    v = env.vocab
    assert obs["joker_ids"][:3].tolist() == [v.id("j_joker"), v.id("j_ride_the_bus"), 0]
    assert obs["joker_mask"].tolist() == [1, 1] + [0] * 8
    # ride the bus state {"mult": 3} -> first numeric state feature is log1p(3)
    assert obs["joker_feats"][1, -4] == pytest.approx(np.log1p(3), rel=1e-6)
    s = dict(zip(SCALAR_NAMES, obs["scalars"]))
    assert s["phase_blind_select"] == 1.0 and s["money_lin"] == 1.0
    assert s["n_jokers"] == pytest.approx(0.4) and s["ante"] == pytest.approx(1 / 8)
    # standard deck: every rank/suit count 1 (scaled 0.5), size 52
    assert np.allclose(obs["deck"][:52], 0.5) and obs["deck"][-1] == 1.0
    assert obs["blind_mask"].tolist() == [1, 1, 1]
    # small blind target 300 -> symlog / 10
    assert obs["blind_feats"][0, 7] == 1.0
    assert obs["blind_feats"][0, 8] == pytest.approx(np.log1p(300) / 10, rel=1e-6)


def test_clear_prob_feature_hook():
    calls = []

    def fn(run):
        calls.append(run.phase)
        return 0.75

    env = BalatroMacroEnv(clear_prob_fn=fn)
    obs, _ = env.reset(seed=0)
    s = dict(zip(SCALAR_NAMES, obs["scalars"]))
    assert s["clear_prob"] == 0.75 and s["clear_prob_present"] == 1.0 and calls
    obs, _ = BalatroMacroEnv().reset(seed=0)
    s = dict(zip(SCALAR_NAMES, obs["scalars"]))
    assert s["clear_prob"] == 0.0 and s["clear_prob_present"] == 0.0


class _LaterJoker(JokerDef):
    key = "j_rl_test_later"
    name = "Later Joker"
    rarity = Rarity.RARE
    cost = 8


def test_vocab_from_registries_and_unk(monkeypatch):
    before = BalatroMacroEnv()
    assert before.vocab.id("j_rl_test_later") == UNK_ID
    monkeypatch.setitem(JOKERS, "j_rl_test_later", _LaterJoker())
    env = BalatroMacroEnv()
    assert len(env.vocab) == len(before.vocab) + 1
    tid = env.vocab.id("j_rl_test_later")
    assert tid > UNK_ID
    env.reset(seed=0)
    env.run.add_joker("j_rl_test_later")
    assert env._obs()["joker_ids"][0] == tid
    # an env built before the content was registered still works (UNK id)
    before.reset(seed=0)
    before.run.add_joker("j_rl_test_later")
    obs = before._obs()
    assert obs["joker_ids"][0] == UNK_ID and before.observation_space.contains(obs)


def test_env_spec_builds_configured_env():
    env = EnvSpec(stake=1, max_episode_steps=7, win_reward=3.0).build()
    assert env.max_episode_steps == 7 and env.reward_cfg.win == 3.0
    assert isinstance(env.round_policy, GreedyRoundPolicy)


def test_looping_round_policy_is_caught():
    from balatro.rl.env import RoundPolicyError

    class Shuffler:
        def act(self, run):
            return A.MoveJoker(0, 1)

    env = BalatroMacroEnv(round_policy=Shuffler(), max_round_actions=5)
    env.reset(seed=0)
    env.run.add_joker("j_joker")
    env.run.add_joker("j_hack")
    with pytest.raises(RoundPolicyError):
        env.step(L.OFFSETS["select_blind"])
