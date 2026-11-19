"""BalatroPolicy: shapes, masking, logit layout, forward/backward on CPU."""

import pytest

np = pytest.importorskip("numpy")

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl import layout as L
from balatro.rl.env import BalatroMacroEnv
from balatro.rl.model import BalatroPolicy, count_parameters
from balatro.rl.ppo import obs_to_tensors


def _batch(n=6, seed=0):
    env = BalatroMacroEnv(max_episode_steps=50)
    obs_list, masks = [], []
    obs, info = env.reset(seed=seed)
    env.run.add_joker("j_joker")
    env.run.add_joker("j_hack")
    env._advance()
    obs, info = env._obs(), {"action_mask": env.action_masks()}
    rng = np.random.default_rng(seed)
    while len(obs_list) < n:
        obs_list.append(obs)
        masks.append(info["action_mask"])
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            obs, info = env.reset()
    stacked = {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
    return env, obs_to_tensors(stacked, torch.device("cpu")), torch.as_tensor(np.stack(masks))


def test_default_model_size_and_shapes():
    torch.manual_seed(0)
    env, obs, mask = _batch()
    model = BalatroPolicy(len(env.vocab))
    assert 500_000 <= count_parameters(model) <= 2_000_000
    logits, value = model(obs)
    assert logits.shape == (6, L.ACTION_DIM) and value.shape == (6,)
    action, logp, ent, _v = model.get_action_and_value(obs, mask)
    assert action.shape == (6,) and logp.shape == (6,) and ent.shape == (6,)
    assert torch.all(mask[torch.arange(6), action])
    assert torch.all(logp <= 0) and torch.all(ent >= 0)


def test_sampling_never_picks_masked_and_single_legal_has_zero_entropy():
    torch.manual_seed(0)
    env, obs, mask = _batch(n=4)
    model = BalatroPolicy(len(env.vocab), d_model=32, n_layers=1, n_heads=2, ff_dim=64)
    only = torch.zeros_like(mask)
    only[:, L.OFFSETS["select_blind"]] = True
    for _ in range(20):
        a, logp, ent, _ = model.get_action_and_value(obs, mask)
        assert torch.all(mask[torch.arange(4), a])
    a, logp, ent, _ = model.get_action_and_value(obs, only)
    assert torch.all(a == L.OFFSETS["select_blind"])
    assert torch.allclose(logp, torch.zeros(4), atol=1e-5)
    assert torch.allclose(ent, torch.zeros(4), atol=1e-5)


def test_entity_logits_come_from_their_tokens():
    """With the transformer zeroed out (identity residual path), the buy_card[i]
    logit depends only on shop-card token i."""
    torch.manual_seed(0)
    env, obs, _mask = _batch(n=2)
    model = BalatroPolicy(len(env.vocab), d_model=32, n_layers=1, n_heads=2, ff_dim=64)
    for layer in model.encoder.layers:
        for p in (layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias,
                  layer.linear2.weight, layer.linear2.bias):
            torch.nn.init.zeros_(p)
    obs2 = {k: v.clone() for k, v in obs.items()}
    obs2["shop_card_feats"][:, 2] += 1.0
    l1, _ = model(obs)
    l2, _ = model(obs2)
    changed = torch.nonzero((l1 - l2).abs().sum(0) > 1e-6).flatten().tolist()
    swaps = [L.swap_slot(2, j) for j in range(L.MAX_JOKERS)]  # pairs with shop card 2
    assert changed == [L.OFFSETS["buy_card"] + 2, L.OFFSETS["buy_and_use"] + 2, *swaps]


def test_forward_backward_updates_all_parameters():
    torch.manual_seed(0)
    env, obs, mask = _batch()
    model = BalatroPolicy(len(env.vocab), d_model=64, n_layers=2, n_heads=4, ff_dim=128)
    logits, value = model(obs)
    loss = logits.pow(2).mean() + value.pow(2).mean()
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert no_grad == []
    _, logp, ent, v = model.get_action_and_value(obs, mask)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt.zero_grad()
    (-(logp.mean()) - 0.01 * ent.mean() + v.pow(2).mean()).backward()
    before = model.value_head[0].weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model.value_head[0].weight)


def test_obs_ids_are_not_mutated_by_forward():
    env, obs, _mask = _batch(n=2)
    obs["joker_ids"][0, 0] = 10**6  # out-of-vocab id gets clamped inside, not in place
    model = BalatroPolicy(len(env.vocab), d_model=32, n_layers=1, n_heads=2, ff_dim=64)
    model(obs)
    assert obs["joker_ids"][0, 0] == 10**6
