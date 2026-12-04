"""Card-play look-ahead: it never changes the real run, and it is reproducible."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl import layout as L
from balatro.rl.env import BalatroMacroEnv
from balatro.rl.lookahead import CARD_SLOTS, Lookahead, determinize
from balatro.rl.model import BalatroPolicy
from balatro.state import Phase


def _round_state(seed=1):
    env = BalatroMacroEnv(round_mode="agent", deck="")
    env.reset(seed=seed)
    while env.run.phase is not Phase.ROUND:
        env.step(int(np.flatnonzero(env.action_masks())[0]))
    return env


def _fingerprint(run):
    r = run.round
    return (
        [c.uid for c in r.draw_pile],
        [c.uid for c in r.hand],
        r.score,
        r.hands_left,
        {k: s.getstate() for k, s in run.rng._streams.items()},
    )


def _model(env):
    torch.manual_seed(0)
    return BalatroPolicy(len(env.vocab.tokens), d_model=32, n_layers=1, n_heads=2, ff_dim=64)


def test_determinize_keeps_composition_and_hides_order():
    env = _round_state()
    run = env.run
    c = determinize(run, "x")
    assert sorted(x.uid for x in c.round.draw_pile) == sorted(x.uid for x in run.round.draw_pile)
    assert [x.uid for x in c.round.draw_pile] != [x.uid for x in run.round.draw_pile]
    assert [x.uid for x in determinize(run, "x").round.draw_pile] == [
        x.uid for x in c.round.draw_pile
    ]
    assert c.rng is not run.rng and c.rng.seed != run.rng.seed


def test_choose_leaves_the_run_untouched_and_is_reproducible():
    env = _round_state()
    model = _model(env)
    mask = env.action_masks()
    with torch.inference_mode():
        obs = {k: torch.as_tensor(v)[None] for k, v in env._obs().items()}
        logits = model(obs)[0][0].masked_fill(~torch.as_tensor(mask), -1e9)
    before = _fingerprint(env.run)
    la = Lookahead(model, env.vocab, top_k=3, rollouts=3)
    a = la.choose(env.run, logits, mask, "t")
    assert _fingerprint(env.run) == before
    b = Lookahead(model, env.vocab, top_k=3, rollouts=3).choose(env.run, logits, mask, "t")
    assert (a.slot, a.clear_rates) == (b.slot, b.clear_rates)
    assert mask[a.slot] and CARD_SLOTS[a.slot]
    assert a.clear_rates and all(0.0 <= v <= 1.0 for v in a.clear_rates.values())
    env.step(a.slot)  # the chosen slot is a legal action in the real run


def test_non_card_choice_is_left_alone():
    env = _round_state()
    model = _model(env)
    mask = env.action_masks()
    logits = torch.full((L.ACTION_DIM,), -1e9)
    non_card = np.flatnonzero(mask & ~CARD_SLOTS)
    if not len(non_card):
        pytest.skip("no non-card action legal in this state")
    logits[int(non_card[0])] = 0.0
    choice = Lookahead(model, env.vocab).choose(env.run, logits, mask, "t")
    assert choice.slot == int(non_card[0]) and not choice.clear_rates
