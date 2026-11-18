# Lane jokers_a: handoff

## Status

**Done: 45/45 jokers implemented.** That is the 50 listed jokers minus the 5 already in `examples.py` (Joker, Greedy Joker, Jolly Joker, Hack, Ride the Bus).

Implemented keys:
`j_lusty_joker`, `j_wrathful_joker`, `j_gluttonous_joker`, `j_zany_joker`, `j_mad_joker`, `j_crazy_joker`, `j_droll_joker`, `j_sly_joker`, `j_wily_joker`, `j_clever_joker`, `j_devious_joker`, `j_crafty_joker`, `j_half_joker`, `j_joker_stencil`, `j_four_fingers`, `j_mime`, `j_credit_card`, `j_ceremonial_dagger`, `j_banner`, `j_mystic_summit`, `j_marble_joker`, `j_loyalty_card`, `j_8_ball`, `j_misprint`, `j_dusk`, `j_raised_fist`, `j_chaos_the_clown`, `j_fibonacci`, `j_steel_joker`, `j_scary_face`, `j_abstract_joker`, `j_delayed_gratification`, `j_pareidolia`, `j_gros_michel`, `j_even_steven`, `j_odd_todd`, `j_scholar`, `j_business_card`, `j_supernova`, `j_space_joker`, `j_egg`, `j_burglar`, `j_blackboard`, `j_runner`, `j_ice_cream`.

Rarity, cost and the blueprint/perishable/eternal flags come from the fandom wiki infobox for each joker (fetched via the MediaWiki API).
- Not blueprint compatible: Four Fingers, Credit Card, Chaos the Clown, Delayed Gratification, Pareidolia, Egg.
- Not perishable compatible: Ceremonial Dagger, Runner.
- Not eternal compatible: Gros Michel, Ice Cream.

## Files changed

- `src/balatro/content/jokers/batch_a.py` (new)
- `tests/test_jokers_a_scoring.py`: metadata table for all 45 jokers, plus flat, conditional, per-card, held-in-hand and rule-flag jokers.
- `tests/test_jokers_a_stateful.py`: scaling jokers, chance jokers, Loyalty Card, Supernova, Gros Michel.
- `tests/test_jokers_a_events.py`: Burglar, Marble Joker, Delayed Gratification, Egg, Chaos the Clown.
- `docs/lanes/jokers_a.md` (this file)

## Tests

- `uv run pytest tests/test_jokers_a_*.py`: 89 passed in 0.12s.
- `uv run pytest` (full suite): 124 passed.

## RULE-UNSURE list

- **Mime and end-of-round held effects.** Mime retriggers Gold card money ($3) and Blue seal planets at end of round, per the wiki Mime page. Core does not ask jokers for retriggers at cash-out, so `Mime.round_end` pays the extra trigger itself (see Core requests).
- **Loyalty Card counter.** Every 6th hand played since the joker was obtained gets X4. Boss-blocked hands count too, since the wiki says they still advance the counter. The count is `inst.state["hands"]`, bumped in `hand_played`; `main` checks `(hands + 1) % 6 == 0`.
- **Ice Cream on blocked hands.** Ice Cream loses 5 chips in `after`. Core skips `after` on boss-blocked hands, so Ice Cream does not melt on those hands. I believe the game still runs the after-context on debuffed hands. Ice Cream is destroyed when it reaches 0 chips, so the hand played at 5 chips is its last.
- **Raised Fist pick.** It picks the rightmost card of the lowest rank among held non-Stone cards, comparing by rank with Ace high. It adds 2 × that card's chip value (Ace 22, faces 20). If the picked card is debuffed it gives +0; it does not fall back to another card.
- **Marble Joker's Stone card.** The card gets a random rank and suit (stream `marble`) and goes to a random position in the draw pile. This copies the game, which shuffles the deck after blind-select effects. Without it, the new card would always be drawn first, because draws pop from the end.
- **Joker Stencil formula.** X = (joker slots − jokers owned) + number of Joker Stencils. Negative editions count through `run.joker_slots`, and debuffed jokers still take up a slot.
- **Gros Michel leaving the pool.** Once it goes extinct (`run.flags["gros_michel_extinct"]`), `in_pool` returns False, as with the game's `no_pool_flag`. Selling it or destroying it some other way does not set the flag.
- **Delayed Gratification.** Pays $2 × `discards_left` only when `round.discards_used == 0`.

## Core requests

1. **Mime at cash-out.** In `engine.win_round`, the held-card loop uses `reps = 1 + red seal` for Gold cards and Blue seals. Suggested patch: add `+ sum(j.defn.repetitions_held(None, j, c) for j in run.active_jokers())`, or add a dedicated `repetitions_end_of_round(run, inst, card)` query hook.
   - Workaround: `Mime.round_end` pays $3 per non-debuffed Gold card and adds one more Blue-seal planet. **If core adopts this patch, delete `Mime.round_end`**, or Mime will pay twice.
   - Side effect of the workaround: the extra money is not in `last_cashout["gold_cards"]`, and since `round_end` fires before cash-out, it counts toward interest.
2. **Burglar vs The Needle.** `start_round` emits `blind_selected` before `boss.on_blind_start`, so The Needle would undo Burglar's +3 hands. The wiki says Needle + Burglar gives 4 hands. Suggested patch: call `boss.on_blind_start(run)` before `run.emit("blind_selected", blind=b)`. No workaround; it only matters once bosses exist.
3. **Supernova count in dry runs.** `play_hand` bumps `run.hand_play_counts` before `score_hand`, but a dry-run preview scores a play that has not been counted yet.
   - Workaround: Supernova adds 1 when `ctx.dry_run`.
   - Suggested patch: a `ScoreContext.times_played` field set by `play_hand` (and by the dry-run path as count + 1), so jokers don't need to know where they are called from.
4. **`after` on blocked hands (optional).** Running jokers' `after` even when the boss blocks the hand would make Ice Cream (and Seltzer in jokers_c) match the game.

## Cross-lane assumptions

- **Shared flag:** `run.flags["gros_michel_extinct"] = True` is set when Gros Michel goes extinct. Cavendish (jokers_b) reads it.
- **Shop lane:** emits `shop_enter` after building `run.shop`, and spends `run.shop.free_rerolls` before charging. Chaos the Clown adds +1 in `shop_enter`. The core stub already emits `shop_enter`.
- **Tarots:** 8 Ball creates tarots through `pools.random_consumable_key(run, ConsumableKind.TAROT, "8_ball_tarot")` and `run.add_consumable`, so it does nothing until the consumables lane registers tarots.
- **Planets:** Mime's Blue-seal retrigger uses `pools.planet_for(run.last_hand_played)`, so it does nothing until planets exist.
- **Blueprint/Brainstorm (jokers_c):**
  - Copying should forward scoring hooks inside `ctx.copy_scope`. Runner and Ice Cream skip state changes while copying. Space Joker and 8 Ball still roll their chances when copied, which is correct.
  - **Do not forward these run events to the copied joker with the Blueprint's instance:**
    - Ceremonial Dagger's `blind_selected`: in the game its destroy effect is not copied, and it would destroy the joker right of the Blueprint.
    - Gros Michel's `round_end`: it would remove the copier.
    - Loyalty Card's `hand_played`: it would double-count the copied card's hands.
  - Copying Burglar's and Marble Joker's `blind_selected` is the game behaviour.
- **Space Joker:** levels up by mutating `ctx.hand_levels[ctx.hand]` in `before`. That dict is `run.hand_levels` on real plays and a copy in dry runs, so the level-up lands on real plays and dry runs stay pure.
