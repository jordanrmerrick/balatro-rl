"""Transformer policy/value network over entity tokens.

Tokens: a learned CLS token, one token per global vector (scalars, deck
summary, hand levels) and one token per entity (jokers, consumables, shop
items, ...). Each entity token is ``embed(id) + Linear(feats) + type_embed``;
jokers also get a position embedding (joker order matters for scoring). A
transformer encoder with key-padding masks mixes the tokens.

Policy head: global action slots (select/skip blind, reroll, leave shop, ...)
are read from the CLS output; entity action slots are read from the matching
entity token (e.g. ``buy_card[i]`` from shop-card token ``i``), so the logits
come out in :data:`balatro.rl.layout.SLOT_GROUPS` order. Value head: MLP on CLS.

Card play (``play_subset`` / ``discard_subset``): each hand-card token gets one
score per kind, and a subset's logit is the sum of its cards' scores plus a
learned bias per (kind, subset size) and a CLS-conditioned bias per kind. Card
tokens are contextual (they attend to each other, jokers, the round state), so
the sum can still express "these cards make a flush together".

Optional pairwise term (``card_pair_dim > 0``, off by default): every pair of
hand cards in a subset adds a symmetric bilinear score
``(q_i . k_j + q_j . k_i) / sqrt(card_pair_dim)`` per kind, so the head can
also score "these two cards belong together" directly (pairs, suits, ranks
next to each other). Its weights start near zero, so it starts as the
factorized head. It adds ``2 * 2 * d_model * card_pair_dim`` (+ biases)
parameters and two small matmuls.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.distributions import Categorical

from . import layout as L
from .obs import ENTITY_TYPES, GLOBAL_VECTORS

# Entity type -> slot groups predicted from its tokens, in head-output order.
ENTITY_HEADS: dict[str, tuple[str, ...]] = {
    "shop_card": ("buy_card", "buy_and_use"),
    "shop_voucher": ("buy_voucher",),
    "shop_pack": ("buy_pack",),
    "pack_choice": ("pick_pack_card",),
    "joker": ("sell_joker", "move_joker_right"),
    "consumable": ("sell_consumable", "use_consumable"),
}
_GROUP_SOURCE = {g: (etype, k) for etype, gs in ENTITY_HEADS.items() for k, g in enumerate(gs)}
assert set(_GROUP_SOURCE) | set(L.GLOBAL_GROUPS) | set(L.CARD_GROUPS) | set(L.PAIR_GROUPS) == {
    g for g, _ in L.SLOT_GROUPS}

MASK_VALUE = -1e8
# Hand-position pairs (i < j) in a fixed order, for the pairwise card term.
CARD_PAIRS: tuple[tuple[int, int], ...] = tuple(itertools.combinations(range(L.MAX_HAND), 2))


def pair_membership() -> torch.Tensor:
    """[len(SUBSETS), len(CARD_PAIRS)] 0/1: the hand-position pairs inside each subset."""
    index = {p: k for k, p in enumerate(CARD_PAIRS)}
    m = torch.zeros(len(L.SUBSETS), len(CARD_PAIRS))
    for s, subset in enumerate(L.SUBSETS):
        for p in itertools.combinations(subset, 2):
            m[s, index[p]] = 1.0
    return m


class BalatroPolicy(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 3, n_heads: int = 4,
                 ff_dim: int = 512, dropout: float = 0.0, card_pair_dim: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.key_embed = nn.Embedding(vocab_size, d_model)
        self.entity_names = list(ENTITY_TYPES)
        self.global_names = list(GLOBAL_VECTORS)
        self.feat_proj = nn.ModuleDict(
            {name: nn.Linear(f, d_model) for name, (_, f) in ENTITY_TYPES.items()})
        self.global_proj = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            for name, dim in GLOBAL_VECTORS.items()})
        n_types = 1 + len(self.global_names) + len(self.entity_names)
        self.type_embed = nn.Embedding(n_types, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.joker_pos = nn.Embedding(ENTITY_TYPES["joker"][0], d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.global_head = nn.Linear(d_model, len(L.GLOBAL_GROUPS))
        self.entity_heads = nn.ModuleDict(
            {etype: nn.Linear(d_model, len(gs)) for etype, gs in ENTITY_HEADS.items()})
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                        nn.Linear(d_model, 1))
        # Card-play head (see module docstring).
        self.card_head = nn.Linear(d_model, len(L.CARD_GROUPS))
        # Swap head: bilinear score of (shop card i, owned joker j) tokens.
        self.swap_q = nn.Linear(d_model, 32)
        self.swap_k = nn.Linear(d_model, 32)
        self.swap_bias = nn.Linear(d_model, 1)
        self.card_cls_bias = nn.Linear(d_model, len(L.CARD_GROUPS))
        self.subset_size_bias = nn.Parameter(torch.zeros(len(L.CARD_GROUPS), L.MAX_SELECT))
        member = torch.as_tensor(L.subset_membership())
        self.register_buffer("subset_member", member, persistent=False)
        self.register_buffer("subset_size", member.sum(1).long() - 1, persistent=False)
        self.card_pair_dim = card_pair_dim
        if card_pair_dim > 0:
            # q and k per kind: [.., kinds, 2, card_pair_dim]
            self.card_pair_proj = nn.Linear(d_model, len(L.CARD_GROUPS) * 2 * card_pair_dim)
            nn.init.normal_(self.card_pair_proj.weight, std=0.01)
            nn.init.zeros_(self.card_pair_proj.bias)
            self.register_buffer("pair_member", pair_membership(), persistent=False)
            ii, jj = zip(*CARD_PAIRS)
            self.register_buffer("pair_i", torch.tensor(ii), persistent=False)
            self.register_buffer("pair_j", torch.tensor(jj), persistent=False)
        # Swaps start rare (logit ~-3 vs ~0 for other actions); a checkpoint
        # without the swap head keeps this initialisation.
        nn.init.normal_(self.swap_q.weight, std=0.01)
        nn.init.zeros_(self.swap_bias.weight)
        nn.init.constant_(self.swap_bias.bias, -3.0)
        nn.init.normal_(self.cls, std=0.02)
        for head in [self.global_head, *self.entity_heads.values(), self.card_head,
                     self.card_cls_bias]:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------ encode
    def encode(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Returns the CLS output [B, d] and per-entity-type outputs [B, n, d]."""
        b = obs["scalars"].shape[0]
        dev = obs["scalars"].device
        tokens = [self.cls.expand(b, 1, -1) + self.type_embed.weight[0]]
        pads = [torch.zeros(b, 1, dtype=torch.bool, device=dev)]
        for t, name in enumerate(self.global_names, start=1):
            tok = self.global_proj[name](obs[name].float()) + self.type_embed.weight[t]
            tokens.append(tok.unsqueeze(1))
            pads.append(torch.zeros(b, 1, dtype=torch.bool, device=dev))
        spans: dict[str, tuple[int, int]] = {}
        pos = 1 + len(self.global_names)
        for t, name in enumerate(self.entity_names, start=1 + len(self.global_names)):
            ids = obs[f"{name}_ids"].long().clamp(0, self.vocab_size - 1)
            tok = (self.key_embed(ids) + self.feat_proj[name](obs[f"{name}_feats"].float())
                   + self.type_embed.weight[t])
            if name == "joker":
                tok = tok + self.joker_pos.weight.unsqueeze(0)
            tokens.append(tok)
            pads.append(obs[f"{name}_mask"] == 0)
            spans[name] = (pos, pos + tok.shape[1])
            pos += tok.shape[1]
        x = torch.cat(tokens, dim=1)
        pad = torch.cat(pads, dim=1)
        h = self.out_norm(self.encoder(x, src_key_padding_mask=pad))
        return h[:, 0], {name: h[:, s:e] for name, (s, e) in spans.items()}

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Unmasked logits [B, ACTION_DIM] (in layout order) and values [B]."""
        cls, ent = self.encode(obs)
        global_logits = self.global_head(cls)
        head_out = {etype: self.entity_heads[etype](ent[etype]) for etype in ENTITY_HEADS}
        card_scores = self.card_head(ent["hand_card"])  # [B, MAX_HAND, kinds]
        card_bias = self.card_cls_bias(cls)  # [B, kinds]
        pair_scores = self._pair_scores(ent["hand_card"]) if self.card_pair_dim else None
        parts = []
        for group, n in L.SLOT_GROUPS:
            if group in L.PAIR_GROUPS:
                q = self.swap_q(ent["shop_card"])  # [B, S, 32]
                kk = self.swap_k(ent["joker"])  # [B, J, 32]
                pair = q @ kk.transpose(1, 2) / 32 ** 0.5 + self.swap_bias(cls)[:, :, None]
                parts.append(pair.reshape(pair.shape[0], -1))
                continue
            if group in L.CARD_GROUPS:
                k = L.CARD_GROUPS.index(group)
                subset = card_scores[..., k] @ self.subset_member.T  # [B, n_subsets]
                if pair_scores is not None:
                    subset = subset + pair_scores[..., k] @ self.pair_member.T
                parts.append(subset + self.subset_size_bias[k][self.subset_size]
                             + card_bias[:, k:k + 1])
            elif group in L.GLOBAL_GROUPS:
                k = L.GLOBAL_GROUPS.index(group)
                parts.append(global_logits[:, k:k + 1])
            else:
                etype, k = _GROUP_SOURCE[group]
                parts.append(head_out[etype][:, :n, k])
        logits = torch.cat(parts, dim=1)
        value = self.value_head(cls).squeeze(-1)
        return logits, value

    def _pair_scores(self, cards: torch.Tensor) -> torch.Tensor:
        """[B, len(CARD_PAIRS), kinds] symmetric bilinear scores of card pairs."""
        b, n, _ = cards.shape
        qk = self.card_pair_proj(cards).view(b, n, len(L.CARD_GROUPS), 2, self.card_pair_dim)
        q, k = qk[..., 0, :], qk[..., 1, :]  # [B, n, kinds, p]
        qi, qj = q[:, self.pair_i], q[:, self.pair_j]
        ki, kj = k[:, self.pair_i], k[:, self.pair_j]
        return ((qi * kj).sum(-1) + (qj * ki).sum(-1)) / math.sqrt(self.card_pair_dim)

    def get_action_and_value(self, obs: dict[str, torch.Tensor], action_mask: torch.Tensor,
                             action: torch.Tensor | None = None):
        """Sample (or score) actions from the masked policy.

        Returns ``(action, log_prob, entropy, value)``. Entropy only counts
        legal actions."""
        logits, value = self(obs)
        mask = action_mask.bool()
        logits = torch.where(mask, logits, torch.full_like(logits, MASK_VALUE))
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        p_log_p = torch.where(mask, dist.probs * dist.logits, torch.zeros_like(logits))
        entropy = -p_log_p.sum(-1)
        return action, dist.log_prob(action), entropy, value


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
