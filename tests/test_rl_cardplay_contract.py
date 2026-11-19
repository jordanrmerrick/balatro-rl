"""The card-play contract shared by the async, card-play and imitation lanes."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from balatro import actions as A  # noqa: E402
from balatro.engine import legal_actions, new_run, step  # noqa: E402
from balatro.rl import layout as L  # noqa: E402
from balatro.rl.model import BalatroPolicy  # noqa: E402
from balatro.rl.obs import Vocab, encode  # noqa: E402


def test_subset_slots():
    assert len(L.SUBSETS) == 637 and L.SUBSETS[0] == (0,) and L.SUBSETS[-1] == (5, 6, 7, 8, 9)
    assert L.OFFSETS["play_subset"] + 637 == L.OFFSETS["discard_subset"]
    assert L.OFFSETS["swap_joker"] == L.OFFSETS["discard_subset"] + 637
    assert L.ACTION_DIM == L.OFFSETS["swap_joker"] + L.MAX_SHOP_CARDS * L.MAX_JOKERS
    for cards in [(0,), (2, 4), (0, 1, 2, 3, 4), (9,)]:
        k = L.SUBSET_INDEX[cards]
        assert L.slot_of(A.PlayHand(cards)) == L.OFFSETS["play_subset"] + k
        assert L.slot_of(A.Discard(cards)) == L.OFFSETS["discard_subset"] + k
    assert L.slot_of(A.PlayHand((4, 2))) == L.slot_of(A.PlayHand((2, 4)))
    assert L.slot_of(A.PlayHand((10,))) is None


def test_round_mask_and_obs():
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    mask, cands = L.build_mask(legal_actions(run))
    play = mask[L.OFFSETS["play_subset"]:L.OFFSETS["discard_subset"]]
    assert play.sum() == 218  # subsets of the 8 cards in hand
    vocab = Vocab.from_registries()
    obs = encode(run, vocab)
    assert obs["hand_card_mask"].sum() == 8 and obs["round"][0] == 1.0
    assert obs["draw_pile"][-1] == pytest.approx(44 / 52)
    # face-down cards hide their identity
    run.round.hand[0].face_down = True
    obs2 = encode(run, vocab)
    assert not obs2["hand_card_feats"][0, :17].any() and obs2["hand_card_feats"][0, -5] == 1.0


def test_model_card_logits_follow_mask():
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    vocab = Vocab.from_registries()
    obs = {k: torch.as_tensor(v)[None] for k, v in encode(run, vocab).items()}
    mask, _ = L.build_mask(legal_actions(run))
    model = BalatroPolicy(len(vocab), d_model=32, n_layers=1, n_heads=2, ff_dim=64)
    logits, value = model(obs)
    assert logits.shape == (1, L.ACTION_DIM) and torch.isfinite(logits).all()
    m = torch.as_tensor(mask)[None]
    for _ in range(20):
        a, *_ = model.get_action_and_value(obs, m)
        assert mask[int(a)]
