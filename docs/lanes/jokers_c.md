# Lane jokers_c handoff

## Status

Done: 50/50 jokers of the "Jokers 101–150" list are in `content/jokers/batch_c.py`. None of them are in `examples.py`, so the lane covers all 50.

- Copy jokers: Blueprint, Brainstorm.
- Legendaries (rarity LEGENDARY, cost 20): Canio, Triboulet, Yorick, Chicot, Perkeo.
- Rarity, base cost, blueprint/perishable/eternal compatibility come from the fan-wiki infoboxes (fetched through the MediaWiki API). `tests/test_jokers_c_scoring.py::test_batch_c_registry_metadata` checks all 50.

## Files

- `src/balatro/content/jokers/batch_c.py`: all 50 jokers.
- `tests/test_jokers_c_scoring.py`: metadata table, per-card, retrigger, held-card and whole-hand jokers.
- `tests/test_jokers_c_copy.py`: Blueprint and Brainstorm.
  - Copied hook kinds: `main` (Joker), `repetitions_scored` (Hack, Seltzer), `card_held` (Baron), `card_scored` (Greedy Joker), `repetitions_held` (test Mime), `before` (Ride the Bus, which does not double-scale).
  - Also checks that Wee Joker does not scale on a copy, and covers chains, loops, incompatible and debuffed targets, and dry-run purity.
  - Copied run events: Cartomancer, Perkeo, Matador, Burnt Joker. Castle's discard scaling is not copied.
- `tests/test_jokers_c_events.py`: run-event jokers, through `engine.step` or `run.emit`.
- `tests/test_jokers_c_rules.py`: flags and slot changes (Troubadour, Merry Andy, Smeared, Oops, Showman, Astronomer, Chicot).
- `docs/lanes/jokers_c.md`: this file.

## Tests

- `uv run pytest tests/test_jokers_c_*.py`: 77 passed in about 0.1s.
- `uv run pytest` (full suite): 112 passed.
- `uv run ruff check` passes on the lane's files.

## Implementation notes

**Blueprint / Brainstorm**
- `copy_target(jokers, inst)` follows chains of copy jokers. It returns None on a loop, at the end of the row, on a debuffed joker, or on a joker that is not blueprint-compatible. So Brainstorm → leftmost Blueprint → X copies X.
- Scoring hooks run the target's hook inside `ctx.copy_scope(copier)`. This covers before, both repetition hooks, card_scored, card_held, main, other_joker and after.
- Run events are forwarded only for the (event, target key) pairs in `COPYABLE_RUN_EVENTS`:

  | Event | Target keys |
  |---|---|
  | `blind_selected` | `j_cartomancer`, `j_marble_joker`, `j_riff_raff`, `j_burglar` |
  | `round_start` | `j_certificate` |
  | `discard` | `j_burnt_joker`, `j_faceless_joker`, `j_mail_in_rebate` |
  | `hand_played` | `j_matador` |
  | `pack_opened` | `j_hallucination` |
  | `shop_exit` | `j_perkeo` |

- The forwarded hook gets a detached twin of the target (shallow copy with deep-copied `state`). The target's state therefore never changes, but run effects (cards, money, consumables) still apply.
- The allowlist exists because run events have no `copying` signal. Forwarding blind_selected to Ceremonial Dagger or Madness would destroy extra jokers, which the game never does.
- Query hooks (hand size, end_of_round_money, prevents_death) and flags are never copied, matching the game.

**Other jokers**
- **Mr. Bones**: `prevents_death` removes itself and returns True when `round.score >= 0.25 * target`.
- **Per-round targets** re-roll in `round_end` and once in `added`:
  - Castle picks a suit from a random non-Stone deck card.
  - The Idol picks the rank and suit of a random non-Stone deck card.
- **Seltzer**: decrements in `after` (not when copying). At 0 it removes itself through `ctx.defer`.
- **Chicot**: has the `chicot` flag. Its `added` hook also disables a boss that is already active and refreshes debuffs.
- **Invisible Joker**: when sold after 2 rounds, it duplicates a random other joker.
  - The copy keeps state, edition (Negative removed), stickers and extra sell value.
  - A copied Invisible Joker gets fresh state.
  - The copy is allowed when `len(jokers) <= joker_slots`, since Invisible Joker is still in the row during `sold`.
- **Glass Joker** and **Golden Ticket**: `in_pool` requires a Glass or Gold card in the deck.

## RULE-UNSURE list

- **Copy run events**: the `COPYABLE_RUN_EVENTS` allowlist above is our reading of which run-event effects the game copies.
- **Seeing Double + Smeared Joker**: uses the game's per-suit tally. With Smeared, one Spade counts as both a Club and a Spade, so it triggers.
- **Matador**: pays $8 when the boss is active and any of these hold:
  - the hand is blocked;
  - a played card is debuffed;
  - `round.boss_triggered` is set.
- **Canio, Yorick**: `perishable_compatible = False`, following SPEC's scaling rule. The wiki says compatible. It does not matter in play because legendaries never get shop stickers.
- **Campfire, Hit the Road**: `perishable_compatible = True`, following the wiki infobox ("resets every boss/round"), even though they scale.
- **Throwback**: perishable-compatible (wiki); its value lives in run flags, not joker state.
- **Chicot obtained mid-boss**: effects already applied in the boss's `on_blind_start` (e.g. The Water's 0 discards) are not undone.
- **Hanging Chad**: 2 extra triggers. The wiki (1.0.1) says so explicitly, so this is listed only because older versions used 1.

## Core requests

1. **Reset `RoundState.boss_triggered` for each hand.**
   - Why: Matador reads it in `hand_played`. If a boss sets it and nothing clears it, Matador pays on every later hand of the round.
   - Patch, `engine.play_hand`, before `boss.on_hand_played`: `r.boss_triggered = False`.
   - Workaround: none in this lane. Matador relies on bosses setting it per hand. The Matador test sets it by hand.
2. **Emit `consumable_sold`.**
   - Why: Campfire counts every card sold, including Tarots and Planets.
   - Patch, `engine.step`, in `SellConsumable`: `run.emit("consumable_sold", cons=c)` after paying.
   - Workaround: Campfire already implements `consumable_sold(run, inst, cons)`; the test calls `run.emit`.
3. **Track unique consumable keys used this run.**
   - Why: Satellite counts unique Planets used this run, including before it was bought.
   - Patch, `engine.use_consumable`: `run.flags.setdefault("consumable_keys_used", set()).add(c.key)`.
   - Workaround: Satellite records planet keys in `run.flags["satellite_planets_used"]` only while it is owned. Once the patch lands, it should read the core key.
4. **Optional: a `copying` signal for run events.**
   - Example: `run.flags["copying_joker"]`, or a `copier` kwarg.
   - Why: other lanes could then guard their own run-event scaling or destruction, and copy jokers could forward every event instead of using an allowlist.
   - Workaround: the allowlist plus the detached twin.

## Cross-lane assumptions

- **Run-mods lane (bosses)**: sets `run.round.boss_triggered = True` when a boss ability triggers on the current hand (Flint, Arm, Ox, ...). Blocked hands and debuffed played cards are detected here.
- **Shop lane**:
  - reads the `showman` and `astronomer` flags (Astronomer: Planets and Celestial Packs are free);
  - calls `in_pool` (Glass Joker, Golden Ticket);
  - emits `shop_exit` through `engine.leave_shop` (Perkeo) and `pack_opened` (copied for `j_hallucination`).
- **Jokers lanes A/B**: Blueprint copies run events of `j_marble_joker`, `j_riff_raff`, `j_burglar`, `j_faceless_joker`, `j_mail_in_rebate` and `j_hallucination`.
  - The hooks must be named `blind_selected`, `discard` and `pack_opened`.
  - The copy receives a detached twin instance that is not in `run.jokers`, so those hooks must not look up their own position.
  - Other jokers' run events are not copied. Ask if one should be.
- **Consumables lane**: Cartomancer uses `pools.random_consumable_key(run, TAROT, "cartomancer")`. Perkeo adds `run.add_consumable(key, Edition.NEGATIVE)`.
- **Core flags read**: `blinds_skipped` (Throwback).
