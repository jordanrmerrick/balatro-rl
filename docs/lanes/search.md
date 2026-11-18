# Lane: search (handoff)

## Status

Done: 4/4 components. Those are the baselines (3 policies), `SearchRoundPolicy`, `estimate_clear_probability` and the evaluation CLI.

Tests: 49 in `tests/test_search_*.py`. The whole suite has 71 tests and all pass.

## Files changed

| File | Content |
|---|---|
| `src/balatro/search/__init__.py` | Public exports. |
| `src/balatro/search/sim.py` | Shared machinery for the other modules (details below). |
| `src/balatro/search/baselines.py` | `RandomRoundPolicy`, the `GreedyRoundPolicy` re-export (from `balatro.policy`) and `GreedyDiscardPolicy`. |
| `src/balatro/search/searcher.py` | `SearchRoundPolicy`. |
| `src/balatro/search/estimate.py` | `estimate_clear_probability(run, policy=None, samples=32, seed=0)`. |
| `src/balatro/search/evaluate.py` | The `python -m balatro.search.evaluate` CLI and the `play_run`, `play_round`, `evaluate` and `summarize` helpers. |
| `tests/test_search_sim.py`, `tests/test_search_baselines.py`, `tests/test_search_searcher.py`, `tests/test_search_estimate.py`, `tests/test_search_evaluate.py` | Tests. |
| `docs/lanes/search.md` | This handoff. |

`sim.py` holds:
- the belief state: the unseen-card pool in canonical uid order, with face-down cards determinized;
- structural candidate plays (high card, rank groups, two pair, full house, flush, straight and straight flush), which respect Four Fingers, Shortcut, Smeared, Splash and stone cards;
- flush and straight draw keeps;
- `Scorer`, which does exact `score_hand(dry_run=True)` scoring through a `SimRun` view;
- the fast rollout policy.

### Design notes

**Searcher (`SearchRoundPolicy(samples=32, seed=0, play_candidates=3, discard_candidates=8, prune=True)`)**
1. It scores all legal plays exactly. If one clears the blind, it plays the best one.
2. Otherwise it builds a pruned candidate set:
   - The top 3 play scores. Each is played with as much junk as possible to cycle cards, and the top score is also tried in its minimal form.
   - Up to 8 discards. These are built from keeps: the top made hands, flush and straight draws, and "keep nothing". Each discard takes up to 5 non-kept cards, lowest value first.
3. Each candidate is evaluated over `samples` random draw orders of the unseen pool. All candidates use the same orders (common random numbers). The remaining hands are then played by the fast rollout policy, which plays greedy structural hands and discards toward draws when behind pace.
4. Pruning is successive halving: the first chunk is `max(4, samples/4)` and chunks double after that.
5. The objective is P(clear). Ties go to fewer hands used (weight 1e-3), then fewer discards (5e-4), then more expected progress (1e-3). The weights total less than 1/128, so they only break ties.

**Hidden information**
- Unseen cards are sorted by uid and then shuffled with a local `RNG` seeded from visible state and the policy seed.
- Dry-run scoring uses `SimRun`, whose `rng` is local. `run.rng` is never read or advanced; a test checks that the stream states are unchanged.
- Face-down hand cards are treated as unknown.

**Policy simulation views.** Policy simulations score through a view in which `hands_left` and `hands_played` match the engine at scoring time. This means Dusk, Acrobat and first-hand jokers are scored correctly, including for hypothetical future hands.

**`estimate_clear_probability`**
- In ROUND it estimates from the current position.
- In BLIND_SELECT it clones the run, gives the clone a fresh local RNG, starts the upcoming blind on the clone (so target, boss setup and hand size apply), then deals a new opening hand for each sample.
- With `policy=None` it uses the fast rollout. Cost is about 0.2–0.6 ms per sample on a plain deck, so roughly 7–20 ms at 32 samples, plus about 1 ms for the clone at BLIND_SELECT. Each joker adds about 10 µs per scored candidate.
- With `policy=...` each sample is a full engine playthrough on a reshuffled clone, costing one clone plus every `act` call in the round.
- The result is deterministic for a given visible state and seed.

## Test command and result

```
uv run pytest tests/test_search_*.py   # 49 passed in ~7 s
uv run pytest                          # 71 passed in ~7.5 s
uv run ruff check src/balatro/search tests/test_search_*.py   # clean
```

The tests cover:
- **Legality:** every policy returns only legal actions over full runs.
- **Concrete scoring and decisions:** the searcher picks the 372-point full house when it clears; it discards exactly the four non-hearts to chase a flush on the last hand; the greedy-discard keep and discard choice; Cerulean Bell forced cards; scoring views for first and final hands.
- **Hidden information:** decisions and estimates are unchanged when the draw pile is reversed, and when a face-down card's identity is swapped with a pile card. `run.rng`, hand, pile and joker state are untouched by search and estimate.
- **Estimate:** 1.0 for target 1, 0.0 for target 1e9, an exact 372 vs 373 boundary on the last hand, and BLIND_SELECT purity.
- **Margin:** on seeds 0–9 at `samples=16`, blinds cleared are search 36, greedy_discard 24, greedy 14, random 1. The test asserts search ≥ greedy + 10 and search > greedy_discard.

## Results (`uv run python -m balatro.search.evaluate --policy all --seeds 200 --workers 4`)

Setup for these runs:
- No shop, so there are no jokers.
- The worktree has no deck, stake or boss content, so runs use a plain 52-card deck with 4 hands, 3 discards, hand size 8, and bosses with size 2.0 and no effects.

| policy | runs | ante reached (1 / 2 / 3) | blinds cleared (total, mean/run) | win rate | decisions | mean s/decision |
|---|---|---|---|---|---|---|
| random | 200 | 200 / 0 / 0 | 2 (0.01) | 0.000 | 1284 | 0.00008 |
| greedy | 200 | 186 / 14 / 0 | 199 (0.99) | 0.000 | 1356 | 0.0027 |
| greedy_discard | 200 | 133 / 67 / 0 | 416 (2.08) | 0.000 | 3292 | 0.0032 |
| search (samples=32, default) | 200 | 27 / 173 / 0 | 699 (3.50) | 0.000 | 4418 | 0.035 |
| search (`--samples 64`) | 200 | 25 / 174 / 1 | 727 (3.63) | 0.000 | 4610 | 0.071 |

Wall times with 4 workers: greedy 1.1 s, greedy_discard 2.8 s, search 40 s at 32 samples and 83 s at 64 samples.

Without jokers, the ante 2 Small Blind (800) is close to the limit of a plain deck. The search mostly dies there.

## RULE-UNSURE list

- `sim.py: canonical`: the player is assumed to know the remaining deck's composition (the in-game deck view) but not its order. The pool is used as a multiset.
- `sim.py: build_belief`: face-down hand cards are unknown. They join the unknown pool and are determinized once per decision, not per sample.

Modelling limits of the fast rollout and of search. These are approximations, not rule readings:
- Boss effects that fire at play time (`on_hand_played`, `after_hand`, e.g. The Hook, The Arm, The Tooth, The Serpent) are not simulated.
- Hand-type history (The Eye, The Mouth) is not updated inside rollouts.
- Glass shattering and joker state changes between simulated hands are not modelled.
- Hypothetical hands are scored with the run's current joker state.
- Lucky-card rolls in dry runs come from a local stream.

## Core requests

1. **Cheaper trace in `scoring._card_scored`.**
   - Why: `ctx.add_chips(card.base_chips(), repr(card))` builds `repr(card)` for every scored card. In profiling, that is about 11% of search time (1.4M `Card.__repr__` calls in 6 runs).
   - Suggested patch: skip trace strings in dry runs.
     ```python
     # scoring.py, _card_scored
     src = "" if ctx.dry_run else repr(card)
     ctx.add_chips(card.base_chips(), src)
     ...
     _edition(ctx, card.edition, src)
     ```
     Alternatively, add a `ScoreContext.trace_enabled` flag that `add_*` check.
   - Workaround: none needed; this is only a speed cost.
2. **A round with an empty hand and an empty draw pile gets stuck.**
   - Why: `legal_actions` then offers no `PlayHand`. With extra hands or discards from vouchers or jokers, a 52-card deck can run out.
   - Suggested patch: in `engine.play_hand` and `engine.discard`, after `draw_to_hand(run)`, end the run when the hand is empty and the round is not won.
     ```python
     if not r.hand and not r.draw_pile and r.score < r.target:
         run.phase = Phase.GAME_OVER
     ```
     The `prevents_death` check would apply here as well.
   - Workaround: `SearchRoundPolicy` raises a clear `RuntimeError` instead of failing inside `max()`.
3. **Optional: two fixes to `policy.GreedyRoundPolicy`.**
   - Why: it scores before `hands_left` is decremented, so `ctx.is_final_hand` is wrong on the last hand. Its dry runs also advance `run.rng`'s `_fork` stream.
   - Suggested patch: score through a view such as `search.sim.Scorer`.
   - Workaround: not needed. `GreedyDiscardPolicy` and the searcher already use `Scorer`, and `GreedyRoundPolicy` is re-exported unchanged as the spec requires.

## Cross-lane assumptions

- **RL lane:**
  - It calls `policy.act(run)` only in `Phase.ROUND`. Search policies return only `PlayHand` or `Discard`, never `UseConsumable`.
  - `estimate_clear_probability(run)` accepts `Phase.ROUND` and `Phase.BLIND_SELECT`. In BLIND_SELECT it estimates `run.current_blind`. Other phases raise `ValueError`.
- **Bosses (run_mods lane):**
  - Face-down cards are signalled by `Card.face_down`.
  - Cerulean Bell uses `round.forced_card_uid`. It is honoured in root actions and ignored in rollouts.
  - The refill limit is `run.hand_size + round.state["hand_size_mod"]`, the same as `engine.draw_to_hand`.
  - Blocked hands score 0 through `score_hand`.
- **Shop lane:** the evaluation driver sends `LeaveShop` in SHOP, and `SkipPack` (or else the first legal action) in PACK.
- **Decks and stakes:** results above use no deck content. The real `b_red` deck's +1 discard will raise every discard-using policy's numbers.
- **Jokers lanes:** scoring hooks are assumed to be pure in dry runs, as the spec requires. Search reads `ctx.run` through a view. Writes to the view never reach the run, but in-place mutation of shared containers (e.g. `run.flags[...]`) would.
