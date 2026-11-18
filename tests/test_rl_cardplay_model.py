"""BalatroPolicy card head: the default factorized head is unchanged and the
optional pairwise term (card_pair_dim) adds exactly the pair scores."""

import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro import actions as A
from balatro.engine import new_run, step
from balatro.rl import layout as L
from balatro.rl.model import CARD_PAIRS, BalatroPolicy, count_parameters, pair_membership
from balatro.rl.obs import Vocab, encode
from balatro.rl.policy_adapter import ModelRoundPolicy, load_checkpoint_model
from balatro.rl.ppo import PPOConfig, save_checkpoint

SMALL = {"d_model": 32, "n_layers": 1, "n_heads": 2, "ff_dim": 64}
PLAY, DISCARD = L.OFFSETS["play_subset"], L.OFFSETS["discard_subset"]


def round_obs(seed=0):
    run = new_run(seed=seed)
    step(run, A.SelectBlind())
    vocab = Vocab.from_registries()
    return {k: torch.as_tensor(v)[None] for k, v in encode(run, vocab).items()}, vocab


def test_pair_membership_matrix():
    m = pair_membership()
    assert m.shape == (637, 45) and len(CARD_PAIRS) == 45
    sizes = torch.tensor([len(s) for s in L.SUBSETS])
    assert torch.equal(m.sum(1), (sizes * (sizes - 1) / 2).float())
    k = L.SUBSET_INDEX[(1, 4, 7)]
    assert {CARD_PAIRS[int(j)] for j in torch.nonzero(m[k]).flatten()} == {(1, 4), (1, 7), (4, 7)}


def test_default_head_has_no_pair_parameters():
    _, vocab = round_obs()
    base = BalatroPolicy(len(vocab), **SMALL)
    assert base.card_pair_dim == 0
    assert not any(k.startswith("card_pair") for k in base.state_dict())
    pair = BalatroPolicy(len(vocab), card_pair_dim=8, **SMALL)
    d, p = SMALL["d_model"], 8
    assert count_parameters(pair) - count_parameters(base) == d * 4 * p + 4 * p


def test_pair_term_adds_exact_pair_scores():
    obs, vocab = round_obs()
    torch.manual_seed(0)
    model = BalatroPolicy(len(vocab), card_pair_dim=4, **SMALL).eval()
    with torch.no_grad():
        model.card_pair_proj.weight.normal_(std=0.3)
        logits, _ = model(obs)
        _, ent = model.encode(obs)
        qk = model.card_pair_proj(ent["hand_card"])[0].view(10, 2, 2, 4)
        saved = model.card_pair_proj.weight.clone()
        model.card_pair_proj.weight.zero_()
        model.card_pair_proj.bias.zero_()
        base, _ = model(obs)
        model.card_pair_proj.weight.copy_(saved)
    diff = logits - base
    strategic = slice(0, PLAY)
    assert torch.equal(diff[0, strategic], torch.zeros(PLAY))
    for kind, offset in ((0, PLAY), (1, DISCARD)):
        q, k = qk[:, kind, 0], qk[:, kind, 1]
        for subset in [(0,), (3,), (0, 1), (2, 5, 7), (0, 1, 2, 3, 4)]:
            want = sum(float(q[i] @ k[j] + q[j] @ k[i]) / math.sqrt(4)
                       for i, j in CARD_PAIRS if i in subset and j in subset)
            got = float(diff[0, offset + L.SUBSET_INDEX[subset]])
            assert got == pytest.approx(want, abs=1e-5), (kind, subset)


def test_pair_model_trains_and_reloads(tmp_path):
    obs, vocab = round_obs()
    torch.manual_seed(0)
    model = BalatroPolicy(len(vocab), card_pair_dim=8, **SMALL)
    logits, value = model(obs)
    (logits[0, PLAY:].pow(2).mean() + value.pow(2).mean()).backward()
    assert model.card_pair_proj.weight.grad is not None
    assert model.card_pair_proj.weight.grad.abs().sum() > 0
    path = save_checkpoint(tmp_path, model, torch.optim.Adam(model.parameters()),
                           PPOConfig(**SMALL), vocab.tokens, 1, 0)
    loaded, _, _ = load_checkpoint_model(path)
    assert loaded.card_pair_dim == 8
    with torch.no_grad():
        assert torch.allclose(loaded(obs)[0], model.eval()(obs)[0])
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    assert ModelRoundPolicy(path).act(run) == ModelRoundPolicy.from_model(model, vocab).act(run)
