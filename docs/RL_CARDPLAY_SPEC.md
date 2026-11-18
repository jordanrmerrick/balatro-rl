# RL card play: shared contract (Wave 3)

- The RL agent now plays the cards in rounds as well as making the strategic decisions.
- It learns card play by copying the searcher first, then improves with PPO while a penalty keeps it close to that copied policy.
- Three lanes build this in parallel, against the contract below; the contract is frozen during the wave.

## Already in place (frozen)

- **Action slots** (`rl/layout.py`):
  - The slot groups `play_subset` and `discard_subset` hold 637 slots each, one per subset of hand positions 0–9 of size 1–5. They are listed in `layout.SUBSETS` and come after every strategic slot, so old strategic slot indices are unchanged.
  - `layout.slot_of(PlayHand(cards))` and `slot_of(Discard(cards))` map to them; card order doesn't matter, and cards play in ascending hand position.
  - Hand positions 10 and above cannot be selected.
- **Observations** (`rl/obs.py`):
  - **`hand_card` entity** (10 slots): the hand in order, filled only in `Phase.ROUND`. A face-down card shows only its face-down flag.
  - **Global vector `round`**: target, score, progress, hands and discards left, and similar round state.
  - **Global vector `draw_pile`**: the composition, not the order, of the cards not yet seen: the draw pile plus face-down hand cards.
- **Model** (`rl/model.py`): a subset's logit is the sum of its cards' scores, plus a bias for its size and kind and a bias read from the CLS token. This is the baseline head; the card-play lane may improve it.
- **Unchanged:** `forward(obs) -> (logits[B, ACTION_DIM], value[B])` and `get_action_and_value(obs, mask, action=None)`.
- **Old checkpoints** are no longer compatible: the model has new parameters and new observation keys.

## Lanes

| Lane | Owns | Builds |
|---|---|---|
| rl_async | `rl/vec_env.py`, `rl/ppo.py`, `scripts/train_rl.py` | Async rollouts, reference-policy KL term, start from a checkpoint |
| rl_cardplay | `rl/env.py`, `rl/obs.py`, `rl/model.py`, `rl/layout.py`, `rl/policy_adapter.py` | Agent-plays-rounds env mode, per-hand rewards, model round player |
| rl_imitation | `rl/traces.py`, `rl/imitation.py`, `scripts/gen_teacher_traces.py`, `scripts/train_bc.py` | Teacher game traces, copy-the-teacher dataset and training, evaluation |

Each lane also owns `tests/test_<lane>_*.py` and its hand-off report `docs/lanes/<lane>.md`. It must not edit anything else, and it records any change it needs elsewhere in its report.

### Interfaces between lanes

- **Env construction** (rl_cardplay):
  - `BalatroMacroEnv(round_mode="policy" | "agent", ...)`. `"policy"` is today's behaviour and stays the default.
  - In `"agent"` mode the agent acts in `Phase.ROUND` too, using the card slots plus anytime actions.
  - `EnvSpec` gains the matching field, and `train_rl.py --round-mode` passes it through. rl_async adds the flag; it is the only lane that edits `train_rl.py`.
- **Rewards** (rl_cardplay, in `RewardConfig`):
  - `hand_progress`: the coefficient times the change in `min(score/target, 1)` after each played hand.
  - `ante_bonus`: paid when an ante is completed, and may scale with the ante.
  - Both default to 0, so existing behaviour doesn't change.
- **Episode info**: `info["episode"]` keeps `r`, `l`, `ante`, `blinds_cleared` and `won`. rl_cardplay adds `hands_played`, and rl_async logs an ante histogram from `ante`.
- **Model round player** (rl_cardplay): `rl.policy_adapter.ModelRoundPolicy(checkpoint_path, device="cpu", greedy=True)`. It implements `act(run)` in `Phase.ROUND`, so the search evaluation tools and the policy-mode env can use it. rl_cardplay owns this file.
- **Checkpoints**:
  - The format stays `ppo.save_checkpoint` / `ppo.load_policy`: a payload with `model` (state dict), `vocab` and `config`.
  - rl_imitation saves copy-trained models in the same format, so `--init-checkpoint` and `--ref-checkpoint` accept them.
- **Reference KL** (rl_async):
  - `--ref-checkpoint PATH`, `--ref-kl-coef C` and `--ref-kl-anneal-steps N`.
  - The loss adds `C(t) * KL(pi || pi_ref)` over legal actions, on round states only by default (`--ref-kl-scope round|all`).
  - `C(t)` decays linearly to 0 over N steps.
- **Teacher traces** (rl_imitation):
  - Saved as engine action sequences, not encoded observations: `{seed, deck, stake, actions: [repr-free action tuples], teacher_mask: [bool]}`.
  - Training replays them through the engine and the current encoder, so observation changes from rl_cardplay don't invalidate the data.
  - Strategic decisions in the traces come from a simple heuristic shop policy, also owned by rl_imitation. Round decisions come from `SearchRoundPolicy`.

## Done when

- **rl_async:** one run with 64 environments reaches at least 3 times today's throughput (about 270 steps/s for the same settings), and results are the same with the async path on and off when the seed is fixed. Reference-KL and init-checkpoint have tests.
- **rl_cardplay:**
  - **Masks:** in agent mode, random masked play shows that every unmasked slot is legal and every legal mapped action is unmasked. This includes rounds.
  - **Rewards:** the two reward terms have exact-value tests.
  - **Round player:** `ModelRoundPolicy` plays a full game.
- **rl_imitation:**
  - **Data:** generating traces in parallel (4 workers max during tests) works, and replay reproduces the same final states.
  - **Training:** copy-training on about 2,000 games shows the loss going down.
  - **Evaluation:** an evaluation command reports blinds cleared for the copied model playing rounds, next to the searcher's 3.38 on the no-shop 200-seed setup.
