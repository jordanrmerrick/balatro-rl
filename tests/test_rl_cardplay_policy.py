"""rl.policy_adapter.ModelRoundPolicy: legal actions, agreement with the agent-mode
env, seeded sampling, pickling, subprocess envs and full no-shop games."""

import pickle

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro import actions as A
from balatro.engine import legal_actions, new_run, step
from balatro.rl import layout as L
from balatro.rl.env import BalatroMacroEnv, EnvSpec
from balatro.rl.model import BalatroPolicy
from balatro.rl.obs import Vocab
from balatro.rl.policy_adapter import (
    ModelRoundPolicy,
    load_checkpoint_model,
    play_no_shop_run,
)
from balatro.rl.ppo import PPOConfig, obs_to_tensors, save_checkpoint
from balatro.search.evaluate import drive_step, play_round
from balatro.state import Phase

SMALL = {"d_model": 32, "n_layers": 1, "n_heads": 2, "ff_dim": 64}
PLAY = L.OFFSETS["play_subset"]


def small_model(seed=0):
    torch.manual_seed(seed)
    vocab = Vocab.from_registries()
    model = BalatroPolicy(len(vocab), **SMALL)
    # Larger card-head weights so the untrained policy is not near-uniform.
    with torch.no_grad():
        model.card_head.weight.normal_(std=0.5)
    return model.eval(), vocab


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    model, vocab = small_model()
    cfg = PPOConfig(**SMALL)
    opt = torch.optim.Adam(model.parameters())
    path = save_checkpoint(tmp_path_factory.mktemp("ckpt"), model, opt, cfg, vocab.tokens, 1, 0)
    return path


class CheckedPolicy:
    """Asserts every action is legal and has a card slot."""

    def __init__(self, inner):
        self.inner = inner
        self.kinds = set()

    def act(self, run):
        a = self.inner.act(run)
        assert a in legal_actions(run)
        assert isinstance(a, (A.PlayHand, A.Discard)) and L.slot_of(a) is not None
        self.kinds.add(type(a).__name__)
        return a


def _same_result(a, b):
    return (a.seed, a.ante, a.won, a.blinds_cleared, a.decisions) == (
        b.seed, b.ante, b.won, b.blinds_cleared, b.decisions)


def test_checkpoint_policy_plays_full_no_shop_game(checkpoint):
    policy = CheckedPolicy(ModelRoundPolicy(checkpoint))
    # search.evaluate's driver, step by step
    run = new_run(seed=0)
    rounds = 0
    while run.phase not in (Phase.WON, Phase.GAME_OVER):
        if run.phase is Phase.ROUND:
            rounds += 1
            play_round(run, policy)
        else:
            step(run, drive_step(run))
    assert rounds >= 1 and run.phase is Phase.GAME_OVER
    # An untrained model may never discard; it must at least play legal hands.
    assert "PlayHand" in policy.kinds and policy.kinds <= {"PlayHand", "Discard"}
    res = play_no_shop_run(ModelRoundPolicy(checkpoint), seed=0)
    assert res.ante == run.ante and res.decisions > 0 and not res.won
    assert _same_result(res, play_no_shop_run(ModelRoundPolicy(checkpoint), seed=0))
    assert res.decision_seconds > 0


def test_from_model_matches_checkpoint_and_is_deterministic(checkpoint):
    model, vocab = small_model()
    _, loaded_vocab, payload = load_checkpoint_model(checkpoint)
    assert loaded_vocab.tokens == vocab.tokens == payload["vocab"]
    a = play_no_shop_run(ModelRoundPolicy.from_model(model, vocab), seed=3)
    b = play_no_shop_run(ModelRoundPolicy(checkpoint), seed=3)
    c = play_no_shop_run(ModelRoundPolicy.from_model(model, vocab.tokens), seed=3)
    assert _same_result(a, b) and _same_result(a, c)


def test_greedy_policy_matches_agent_mode_env_argmax():
    model, vocab = small_model(1)
    env = BalatroMacroEnv(round_mode="agent")
    env.reset(seed=4)
    env.run.add_joker("j_joker")
    env.run.add_joker("j_hack")
    env.run.add_consumable("c_magician")
    env._advance()
    anytime = ModelRoundPolicy.from_model(model, vocab, anytime=True)
    cards_only = ModelRoundPolicy.from_model(model, vocab)
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(60):
        obs, mask = env._obs(), env.action_masks()
        if env.run.phase is Phase.ROUND:
            with torch.no_grad():
                logits, _ = model(obs_to_tensors({k: v[None] for k, v in obs.items()},
                                                 torch.device("cpu")))
            logits = torch.where(torch.as_tensor(mask)[None], logits, -1e8)[0]
            slot = int(torch.argmax(logits))
            assert anytime.act(env.run) == env.engine_action(slot)
            card_mask = mask.copy()
            card_mask[:PLAY] = False
            card_slot = int(torch.argmax(torch.where(torch.as_tensor(card_mask), logits, -1e8)))
            assert cards_only.act(env.run) == env.engine_action(card_slot)
            checked += 1
            a = card_slot
        else:
            a = int(rng.choice(np.flatnonzero(mask)))
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    assert checked >= 5


def test_sampling_is_seeded():
    model, vocab = small_model()

    def actions(seed):
        policy = ModelRoundPolicy.from_model(model, vocab, greedy=False, seed=seed)
        run = new_run(seed=1)
        step(run, A.SelectBlind())
        return [policy.act(run) for _ in range(30)]  # same state, 30 samples

    a, b, c = actions(5), actions(5), actions(6)
    assert a == b and a != c
    assert len(set(a)) > 1  # really sampling
    run = new_run(seed=1)
    step(run, A.SelectBlind())
    legal = legal_actions(run)
    assert all(x in legal for x in a + c)


def test_pickle_drops_lazy_model(checkpoint):
    policy = ModelRoundPolicy(checkpoint, greedy=False, seed=2)
    assert len(pickle.dumps(policy)) < 5_000
    run = new_run(seed=2)
    step(run, A.SelectBlind())
    first = policy.act(run)
    assert policy._model is not None and policy._generator is not None
    blob = pickle.dumps(policy)
    assert len(blob) < 5_000  # model and generator are not pickled
    clone = pickle.loads(blob)
    assert clone._model is None and clone.act(run) == first  # fresh stream, same seed
    model, vocab = small_model()
    wrapped = pickle.loads(pickle.dumps(ModelRoundPolicy.from_model(model, vocab)))
    assert wrapped.act(run) == ModelRoundPolicy.from_model(model, vocab).act(run)


def test_forced_card_beyond_slots_uses_fallback():
    model, vocab = small_model()

    class Fallback:
        def act(self, run):
            return next(a for a in legal_actions(run) if isinstance(a, A.PlayHand))

    run = new_run(seed=0)
    step(run, A.SelectBlind())
    r = run.round
    r.hand.extend(r.draw_pile.pop() for _ in range(3))
    r.forced_card_uid = r.hand[10].uid
    policy = ModelRoundPolicy.from_model(model, vocab, fallback=Fallback())
    assert policy.act(run) == A.PlayHand((10,))


def const_clear_prob(run):
    return 0.625


def test_clear_prob_fn_from_checkpoint_config(tmp_path):
    model, vocab = small_model()
    cfg = PPOConfig(**SMALL)
    cfg.env.clear_prob_fn = "test_rl_cardplay_policy:const_clear_prob"
    path = save_checkpoint(tmp_path, model, torch.optim.Adam(model.parameters()), cfg,
                           vocab.tokens, 1, 0)
    policy = ModelRoundPolicy(path)
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    policy.act(run)
    assert policy._clear_prob is const_clear_prob


def test_policy_mode_env_with_checkpoint_round_policy_in_subprocess(checkpoint):
    from balatro.rl.vec_env import SubprocVecEnv, SyncVecEnv

    spec = EnvSpec(round_policy=f"checkpoint:{checkpoint}", max_episode_steps=40)
    env = spec.build()
    assert isinstance(env.round_policy, ModelRoundPolicy)
    obj_spec = EnvSpec(round_policy=ModelRoundPolicy(checkpoint), max_episode_steps=40)
    fns = [spec.build, obj_spec.build]

    def run(vec):
        rng = np.random.default_rng(0)
        out = []
        _, masks = vec.reset(seed=3)
        for _ in range(12):
            acts = [int(rng.choice(np.flatnonzero(m))) for m in masks]
            obs, rew, done, masks, infos = vec.step(acts)
            out.append((acts, rew.tolist(), done.tolist(), obs["scalars"].tobytes(), infos))
        vec.close()
        return out

    a = run(SyncVecEnv(fns))
    assert a == run(SubprocVecEnv(fns, num_workers=2))
    assert any("episode" in i for step_ in a for i in step_[4])
