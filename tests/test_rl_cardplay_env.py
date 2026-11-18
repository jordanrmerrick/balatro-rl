"""BalatroMacroEnv(round_mode="agent"): round masks, observations, determinism,
the hand_progress / ante_bonus rewards and equivalence with policy mode."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

from balatro import actions as A
from balatro.cards import cards
from balatro.engine import legal_actions
from balatro.policy import GreedyRoundPolicy
from balatro.rl import layout as L
from balatro.rl.env import (
    DEFAULT_MAX_EPISODE_STEPS,
    BalatroMacroEnv,
    EnvSpec,
    RewardConfig,
)
from balatro.rl.obs import encode, observation_shapes
from balatro.search import GreedyDiscardPolicy
from balatro.state import Phase

PLAY = L.OFFSETS["play_subset"]
DISCARD = L.OFFSETS["discard_subset"]
CARD_GROUPS = ("play_subset", "discard_subset")
ANYTIME_GROUPS = ("sell_joker", "move_joker_right", "sell_consumable", "use_consumable")


def play_slot(*cards_):
    return PLAY + L.SUBSET_INDEX[tuple(sorted(cards_))]


def assert_mask_matches_legal(env):
    """Every unmasked slot maps to a legal engine action of that slot, and every
    legal engine action with a slot is unmasked (any phase, rounds included)."""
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
        a = env.engine_action(int(s))
        assert a in legal, L.slot_name(int(s))
        assert L.slot_of(a) == s
    if run.phase is Phase.ROUND:
        groups = {L.slot_name(int(s)).split("[")[0] for s in np.flatnonzero(mask)}
        assert "play_subset" in groups
        assert groups <= set(CARD_GROUPS) | set(ANYTIME_GROUPS)
        assert ("discard_subset" in groups) == (run.round.discards_left > 0)
    else:
        assert not mask[PLAY:].any()


def assert_obs_valid(env, obs):
    shapes = observation_shapes()
    assert set(obs) == set(shapes)
    for k, (shape, dtype) in shapes.items():
        assert obs[k].shape == shape and obs[k].dtype == dtype, k
    assert env.observation_space.contains(obs)


class EasyGreedyDiscard:
    """Round policy for tests: shrinks the target so runs get further, then
    plays GreedyDiscardPolicy, restricted to actions that have a slot.
    Deterministic given the state."""

    def __init__(self, cap=200):
        self.cap = cap
        self.inner = GreedyDiscardPolicy(seed=0)

    def act(self, run):
        run.round.target = min(run.round.target, self.cap)
        a = self.inner.act(run)
        if L.slot_of(a) is None:  # uses hand position 10+ (hand size 11+)
            a = next(x for x in legal_actions(run)
                     if isinstance(x, A.PlayHand) and L.slot_of(x) is not None)
        return a


def setup_extras(env):
    """Give the run jokers, consumables and money so anytime slots show up."""
    run = env.run
    for k in ("j_joker", "j_hack", "j_baron"):
        run.add_joker(k)
    for k in ("c_magician", "c_hermit"):
        run.add_consumable(k)
    run.money = 30
    env._advance()


def random_agent_rollout(env, seed, n_episodes, rng_seed=0, extras=False, oracle_p=0.0,
                         anytime_p=0.0, round_slots=None):
    """Masked random play in agent mode. In rounds, with probability
    ``anytime_p`` a random legal anytime slot is taken, else with probability
    ``oracle_p`` the action of an easy greedy policy (to reach later blinds).
    Slot groups used in rounds are added to ``round_slots``."""
    rng = np.random.default_rng(rng_seed)
    oracle = EasyGreedyDiscard()
    trace, phases = [], set()
    obs, info = env.reset(seed=seed)
    for _ in range(n_episodes):
        if extras:
            setup_extras(env)
            obs, info = env._obs(), env._info()
        done = False
        while not done:
            assert_mask_matches_legal(env)
            assert_obs_valid(env, obs)
            assert np.array_equal(info["action_mask"], env.action_masks())
            phases.add(env.run.phase)
            legal_slots = np.flatnonzero(info["action_mask"])
            anytime = legal_slots[legal_slots < PLAY]
            if env.run.phase is Phase.ROUND and len(anytime) and rng.random() < anytime_p:
                a = int(rng.choice(anytime))
            elif env.run.phase is Phase.ROUND and rng.random() < oracle_p:
                a = L.slot_of(oracle.act(env.run))
            else:
                a = int(rng.choice(legal_slots))
            if env.run.phase is Phase.ROUND and round_slots is not None:
                round_slots.add(L.slot_name(a).split("[")[0])
            obs, r, term, trunc, info = env.step(a)
            trace.append((a, r, obs["scalars"].tobytes(), obs["hand_card_feats"].tobytes()))
            done = term or trunc
        assert {"r", "l", "ante", "blinds_cleared", "won", "hands_played"} <= set(info["episode"])
        obs, info = env.reset()
    return trace, phases


def test_agent_mode_random_masks_legal_and_complete_over_seeds():
    total = 0
    for seed in range(12):
        env = BalatroMacroEnv(round_mode="agent")
        trace, phases = random_agent_rollout(env, seed=seed, n_episodes=2, rng_seed=seed)
        assert Phase.ROUND in phases and Phase.BLIND_SELECT in phases
        total += len(trace)
    assert total > 200


def test_agent_mode_masks_with_jokers_consumables_and_later_blinds():
    env = BalatroMacroEnv(round_mode="agent", max_episode_steps=300)
    used = set()
    trace, phases = random_agent_rollout(env, seed=5, n_episodes=3, rng_seed=4, extras=True,
                                         oracle_p=0.7, anytime_p=0.15, round_slots=used)
    assert {Phase.ROUND, Phase.SHOP, Phase.BLIND_SELECT} <= phases
    assert set(CARD_GROUPS) | {"use_consumable", "sell_joker", "move_joker_right"} <= used
    assert len(trace) > 60


def test_round_mask_exact_contents():
    env = BalatroMacroEnv(round_mode="agent")
    env.reset(seed=0)
    env.step(L.OFFSETS["select_blind"])
    assert env.run.phase is Phase.ROUND and len(env.run.round.hand) == 8
    mask = env.action_masks()
    assert mask[PLAY:DISCARD].sum() == 218 and mask[DISCARD:].sum() == 218
    assert mask.sum() == 436  # no jokers / consumables yet
    env.run.add_joker("j_joker")
    env.run.add_joker("j_hack")
    env.run.add_consumable("c_magician")  # 1-2 targets
    env._advance()
    mask = env.action_masks()
    names = {L.slot_name(int(s)) for s in np.flatnonzero(mask[:PLAY])}
    assert names == {"sell_joker[0]", "sell_joker[1]", "move_joker_right[0]",
                     "sell_consumable[0]", "use_consumable[0]"}
    # the shared use_consumable slot resolves through the target chooser:
    # the most targets, first in engine order
    assert env.engine_action(L.OFFSETS["use_consumable"]) == A.UseConsumable(0, (0, 1))
    assert env.engine_action(play_slot(3, 1)) == A.PlayHand((1, 3))
    assert env.engine_action(DISCARD + L.SUBSET_INDEX[(0, 7)]) == A.Discard((0, 7))


def test_agent_mode_obs_shapes_stable_in_rounds():
    env = BalatroMacroEnv(round_mode="agent")
    obs, _ = env.reset(seed=0)
    assert obs["hand_card_mask"].sum() == 0
    obs, *_ = env.step(L.OFFSETS["select_blind"])
    assert_obs_valid(env, obs)
    assert obs["hand_card_mask"].tolist() == [1] * 8 + [0] * 2
    assert obs["round"][0] == 1.0 and obs["round"][5] == pytest.approx(4 / 5)
    obs, *_ = env.step(DISCARD + L.SUBSET_INDEX[(0, 1, 2)])
    assert_obs_valid(env, obs)
    assert obs["round"][6] == pytest.approx(3 / 5)  # b_red: 4 discards, one used


def test_agent_mode_deterministic_under_seed():
    a, _ = random_agent_rollout(BalatroMacroEnv(round_mode="agent"), 42, 3, rng_seed=7)
    b, _ = random_agent_rollout(BalatroMacroEnv(round_mode="agent"), 42, 3, rng_seed=7)
    assert a == b
    c, _ = random_agent_rollout(BalatroMacroEnv(round_mode="agent"), 43, 3, rng_seed=7)
    assert a != c


def test_round_obs_hides_draw_order_and_face_down_identity():
    env = BalatroMacroEnv(round_mode="agent")
    env.reset(seed=3)
    env.step(L.OFFSETS["select_blind"])
    run, r = env.run, env.run.round
    base = encode(run, env.vocab)
    r.draw_pile.reverse()
    np.random.default_rng(0).shuffle(r.draw_pile)
    for k, v in encode(run, env.vocab).items():
        assert np.array_equal(v, base[k]), k
    # Swap a face-down hand card with a draw-pile card of another rank: the
    # observation must not change (the composition of unseen cards is the same).
    r.hand[2].face_down = True
    hidden = encode(run, env.vocab)
    j = next(i for i, c in enumerate(r.draw_pile) if c.rank != r.hand[2].rank)
    other = r.draw_pile[j]
    other.face_down = True
    r.draw_pile[j], r.hand[2] = r.hand[2], other
    r.draw_pile[j].face_down = False
    for k, v in encode(run, env.vocab).items():
        assert np.array_equal(v, hidden[k]), k


def _known_hand_env(reward, hand="AS AH 2C 3D 5H 7S 9C JD"):
    env = BalatroMacroEnv(round_mode="agent", reward=reward)
    env.reset(seed=0)
    env.step(L.OFFSETS["select_blind"])
    r = env.run.round
    assert r.target == 300 and r.blind.kind == "small" and not env.run.jokers
    r.hand = cards(hand)
    env._advance()
    return env, r


def test_hand_progress_reward_exact():
    env, r = _known_hand_env(RewardConfig(hand_progress=3.0))
    # Pair of aces: (10 + 11 + 11) * 2 = 64 chips -> progress 64/300
    _, rew, *_ = env.step(play_slot(0, 1))
    assert r.score == 64 and rew == pytest.approx(3.0 * 64 / 300, abs=1e-12)
    # A discard pays no progress reward
    _, rew, *_ = env.step(DISCARD + L.SUBSET_INDEX[(0,)])
    assert rew == 0.0
    # Progress is capped at 1: lower the target so the next hand overshoots;
    # the blind is cleared on the same step (+1).
    r.hand = cards("KS KH 2C 3D 5H 7S 9C JD")
    r.target = 100
    env._advance()
    _, rew, _, _, info = env.step(play_slot(0, 1))  # pair of kings: (10+10+10)*2 = 60
    assert r.score == 124 and env.run.phase is Phase.SHOP
    assert rew == pytest.approx(1.0 + 3.0 * (1.0 - 64 / 100), abs=1e-12)
    assert info["blinds_cleared"] == 1


def test_hand_progress_defaults_to_zero():
    env, r = _known_hand_env(None)
    _, rew, *_ = env.step(play_slot(0, 1))
    assert r.score == 64 and rew == 0.0


class WinRoundPolicy:
    def act(self, run):
        run.round.target = 1
        return GreedyRoundPolicy().act(run)


def _boss_rewards(reward, round_mode):
    """Clear the first two antes (win_ante=2); returns the per-boss rewards."""
    env = BalatroMacroEnv(round_policy=WinRoundPolicy(), reward=reward, round_mode=round_mode)
    env.reset(seed=0)
    env.run.win_ante = 2
    winner = WinRoundPolicy()
    boss_rewards, total, info = [], 0.0, {}
    while True:
        run = env.run
        if run.phase is Phase.ROUND:
            a = L.slot_of(winner.act(run))
        elif run.phase is Phase.SHOP:
            a = L.OFFSETS["leave_shop"]
        else:
            a = L.OFFSETS["select_blind"]
        boss = run.phase is not Phase.SHOP and run.current_blind.kind == "boss"
        _, rew, term, trunc, info = env.step(a)
        total += rew
        if boss and (run.phase is not Phase.ROUND):
            boss_rewards.append(rew)
        if term or trunc:
            break
    assert info["episode"]["won"] and info["episode"]["blinds_cleared"] == 6
    assert info["episode"]["hands_played"] == 6
    assert info["episode"]["r"] == pytest.approx(total)
    return boss_rewards, info["episode"]


@pytest.mark.parametrize("mode", ["policy", "agent"])
def test_ante_bonus_constant_and_per_ante(mode):
    rews, ep = _boss_rewards(RewardConfig(ante_bonus=0.5), mode)
    assert rews == [1.0 + 0.5, 1.0 + 0.5 + 10.0]
    assert ep["r"] == pytest.approx(6 * 1.0 + 2 * 0.5 + 10.0)
    rews, ep = _boss_rewards(RewardConfig(ante_bonus=0.5, ante_bonus_scale="ante"), mode)
    assert rews == [1.0 + 0.5 * 1, 1.0 + 0.5 * 2 + 10.0]
    rews, _ = _boss_rewards(RewardConfig(), mode)
    assert rews == [1.0, 11.0]
    # hand_progress in either mode: each round is won by its first hand (+coef)
    _, ep = _boss_rewards(RewardConfig(hand_progress=0.25), mode)
    assert ep["r"] == pytest.approx(6 * (1.0 + 0.25) + 10.0)


def test_reward_config_rejects_unknown_scale():
    with pytest.raises(ValueError):
        RewardConfig(ante_bonus_scale="quadratic")


def test_policy_mode_and_agent_mode_agree_on_strategy():
    """Agent mode whose round actions copy the round policy reproduces
    policy mode: same strategic observations, masks, rewards and episode stats."""
    reward = RewardConfig(hand_progress=0.7, ante_bonus=0.3, ante_bonus_scale="ante")
    for seed in (0, 1, 2):
        pol_env = BalatroMacroEnv(round_policy=EasyGreedyDiscard(), reward=reward)
        ag_env = BalatroMacroEnv(round_policy=EasyGreedyDiscard(), reward=reward,
                                 round_mode="agent")
        ag_pol = EasyGreedyDiscard()
        rng_p, rng_a = np.random.default_rng(seed), np.random.default_rng(seed)
        obs_p, info_p = pol_env.reset(seed=seed)
        obs_a, info_a = ag_env.reset(seed=seed)
        strategic_steps, round_steps = 0, 0
        done_p = False
        while not done_p:
            assert np.array_equal(info_p["action_mask"], info_a["action_mask"])
            for k in obs_p:
                assert np.array_equal(obs_p[k], obs_a[k]), k
            a = int(rng_p.choice(np.flatnonzero(info_p["action_mask"])))
            assert a == int(rng_a.choice(np.flatnonzero(info_a["action_mask"])))
            obs_p, rew_p, term_p, trunc_p, info_p = pol_env.step(a)
            obs_a, rew_a, term_a, trunc_a, info_a = ag_env.step(a)
            strategic_steps += 1
            while ag_env.run.phase is Phase.ROUND:
                obs_a, r, term_a, trunc_a, info_a = ag_env.step(L.slot_of(ag_pol.act(ag_env.run)))
                rew_a += r
                round_steps += 1
            assert rew_a == pytest.approx(rew_p, abs=1e-12)
            done_p = term_p or trunc_p
            assert (term_a or trunc_a) == done_p
        ep_p, ep_a = info_p["episode"], info_a["episode"]
        assert ep_p["l"] == strategic_steps and ep_a["l"] == strategic_steps + round_steps
        for k in ("r", "ante", "blinds_cleared", "won", "hands_played"):
            assert ep_p[k] == pytest.approx(ep_a[k]), k
        assert ep_p["hands_played"] > 0 and round_steps >= ep_p["hands_played"]


def test_forced_card_beyond_position_9_uses_round_policy_fallback():
    env = BalatroMacroEnv(round_mode="agent")
    env.reset(seed=0)
    env.step(L.OFFSETS["select_blind"])
    r = env.run.round
    r.hand.extend(r.draw_pile.pop() for _ in range(3))  # 11 cards
    r.forced_card_uid = r.hand[10].uid
    env._advance()
    # the only legal plays include position 10, which has no slot: the default
    # round policy (greedy) played one hand, then the agent has card slots again
    assert env.hands_played == 1 and r.hands_played == 1
    assert env.action_masks()[PLAY:].any()
    assert_mask_matches_legal(env)


def test_max_episode_steps_defaults_and_env_spec():
    assert BalatroMacroEnv().max_episode_steps == DEFAULT_MAX_EPISODE_STEPS["policy"] == 1000
    assert BalatroMacroEnv(round_mode="agent").max_episode_steps == 5000
    assert BalatroMacroEnv(round_mode="agent", max_episode_steps=7).max_episode_steps == 7
    with pytest.raises(ValueError):
        BalatroMacroEnv(round_mode="cards")
    spec = EnvSpec(round_mode="agent", hand_progress_reward=0.5, ante_bonus_reward=2.0,
                   ante_bonus_scale="ante")
    env = spec.build()
    assert env.round_mode == "agent" and env.max_episode_steps == 5000
    assert env.reward_cfg == RewardConfig(hand_progress=0.5, ante_bonus=2.0,
                                          ante_bonus_scale="ante")
    assert EnvSpec().build().reward_cfg == RewardConfig()
    assert EnvSpec().build().round_mode == "policy"


def test_agent_mode_subproc_matches_sync():
    from balatro.rl.vec_env import SubprocVecEnv, SyncVecEnv

    spec = EnvSpec(round_mode="agent", hand_progress_reward=1.0)
    fns = [spec.build for _ in range(3)]

    def run(vec):
        rng = np.random.default_rng(0)
        out = []
        _, masks = vec.reset(seed=11)
        for _ in range(40):
            acts = [int(rng.choice(np.flatnonzero(m))) for m in masks]
            obs, rew, done, masks, _ = vec.step(acts)
            out.append((acts, rew.tolist(), done.tolist(), obs["hand_card_feats"].tobytes()))
        vec.close()
        return out

    assert run(SyncVecEnv(fns)) == run(SubprocVecEnv(fns, num_workers=2))
