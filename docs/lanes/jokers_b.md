# Lane jokers_b handoff

## Status

Done: **49/49 jokers** (jokers 51–100 from SPEC; Baron is already in `examples.py` and was skipped).

DNA, Splash, Blue Joker, Sixth Sense, Constellation, Hiker, Faceless Joker, Green Joker,
Superposition, To Do List, Cavendish, Card Sharp, Red Card, Madness, Square Joker, Séance,
Riff-Raff, Vampire, Shortcut, Hologram, Vagabond, Cloud 9, Rocket, Obelisk, Midas Mask, Luchador,
Photograph, Gift Card, Turtle Bean, Erosion, Reserved Parking, Mail-In Rebate, To the Moon,
Hallucination, Fortune Teller, Juggler, Drunkard, Stone Joker, Golden Joker, Lucky Cat,
Baseball Card, Bull, Diet Cola, Trading Card, Flash Card, Popcorn, Spare Trousers, Ancient Joker,
Ramen.

Rarity, base cost, `blueprint_compatible`, `perishable_compatible` and `eternal_compatible`
come from the wiki's Joker info boxes (1.0.1f values, e.g. Cloud 9 $7, Sixth Sense / Séance
Uncommon, Vagabond Rare $8, Reserved Parking Common). `test_jokers_b_meta.py` pins all of them.

## Files changed

- `src/balatro/content/jokers/batch_b.py`: all 49 jokers.
- `tests/test_jokers_b_meta.py`: metadata for every joker, plus rule flags.
- `tests/test_jokers_b_scoring.py`: scoring hooks, with exact totals. Also checks that copy-scope does not change state for scaling jokers (uses a test-only Blueprint stand-in registered with `monkeypatch.setitem`).
- `tests/test_jokers_b_events.py`: run events, economy, hand size and discards, sell effects (Diet Cola, Luchador with a test boss), through the engine or `run.emit`.
- `tests/test_jokers_b_creation.py`: DNA, Sixth Sense, Superposition, Séance, Vagabond, using test tarot/spectral defs.
- `tests/test_jokers_b_smoke.py`: random seeded playthroughs holding 5 random lane jokers. Checks they run and are deterministic.
- `docs/lanes/jokers_b.md`: this file.

Test command: `uv run pytest`. Result: **158 passed in 0.22s**. The lane-only command is
`uv run pytest tests/test_jokers_b_*.py` (123 tests).

## Hook choices (for reviewers)

- `before`:
  - Scaling: Green Joker, Square Joker, Spare Trousers, Vampire, Obelisk. All skip when `ctx.copying`.
  - Card changes: Midas Mask. DNA (makes the copy here and defers adding it to the deck and hand).
  - Money: To Do List.
- `card_scored`: Hiker (`perma_bonus += 5`, also applied when copied), Photograph, Ancient Joker, Lucky Cat.
- `card_held`: Reserved Parking.
- `main`: flat effects and scaling payouts. Superposition, Séance and Vagabond defer consumable creation.
- `other_joker`: Baseball Card.
- `after`: Sixth Sense (`ctx.destroy` plus a deferred spectral). Blocked hands never reach `after`.
- Run events:
  - `discard`: Faceless, Green, Mail-In Rebate, Trading Card, Ramen.
  - `round_end`: To Do List, Mail-In Rebate, Ancient Joker (re-roll targets), Cavendish, Rocket, Gift Card, Turtle Bean, Popcorn.
  - `blind_selected`: Madness, Riff-Raff.
  - Other events:
    - `cards_added`: Hologram.
    - `consumable_used`: Constellation.
    - `pack_skipped`: Red Card.
    - `pack_opened`: Hallucination.
    - `shop_reroll`: Flash Card.
    - `sold`: Luchador, Diet Cola.
    - `added`: rolls the first target for To Do List, Mail-In Rebate and Ancient Joker.
- Query hooks:
  - `end_of_round_money`: Golden, Cloud 9, Rocket, To the Moon.
  - `hand_size_delta`: Juggler, Turtle Bean.
  - `discards_delta`: Drunkard.
  - `in_pool`: Cavendish (`gros_michel_extinct`), Stone Joker (any Stone card in the deck), Lucky Cat (any Lucky card in the deck).
- Every run-event hook accepts `**kw`, so extra keyword arguments from a copier do not break it.
- Obelisk counts the current hand as played: `hand_play_counts[hand] + 1` in dry runs. The engine increments it before real scoring, and dry runs skip that step.

## RULE-UNSURE list

- **Séance**: triggers when the hand *contains* a Straight Flush (game checks `poker_hands['Straight Flush']`), so a Royal Flush counts too.
- **Luchador**:
  - Selling it sets `round.boss_active = False` and clears debuffs and face-down cards.
  - A boss with a non-standard size falls back to the 2x boss target (The Wall, Violet Vessel, per wiki).
  - Undoing a boss's round setup (The Needle's hands, The Manacle's hand size, The Water's discards) needs a boss hook; Luchador calls `boss.on_disable(run)` if a boss defines one (see Core requests).
- **Erosion**: starting deck size is read from `run.flags["starting_deck_size"]`, defaulting to 52, because core does not record it (see Core requests).
- **To Do List**: target picked from visible hands (secret hands only once played this run), never the same as the current target. It is rolled on obtain and at every `round_end`.
- **Faceless Joker**: debuffed face cards do not count (game `is_face()` returns false for debuffed cards). Pareidolia is respected.
- **Lucky Cat**: a card hitting both Lucky rolls counts as one trigger (+X0.25), per wiki. It reads `ctx.lucky_triggered` as truthy, not as a count.
- **Mail-In Rebate**: rank is taken from a random non-Stone card in `run.deck` (weighted by frequency), falling back to Ace. Debuffed and Stone discards do not pay.

## Core requests

1. **Consumable sell value (Gift Card)**: `ConsumableInstance` has no `extra_sell_value`, and `engine.step` / `SellConsumable` ignores it.
   - Suggested patch:
     - `state.py`: add `extra_sell_value: int = 0` to `ConsumableInstance`.
     - `engine.py`, `SellConsumable`: `run.money += max(1, run.item_cost(c.defn.cost) // 2) + c.extra_sell_value`.
   - The shop lane's sell-price display should match.
   - Workaround: Gift Card already sets `c.extra_sell_value = getattr(c, "extra_sell_value", 0) + 1` on each consumable, so the patch works without changing this lane.
2. **Starting deck size (Erosion)**:
   - Suggested patch: in `engine.new_run`, after `d.apply(run)`, set `run.flags["starting_deck_size"] = len(run.deck)`.
   - Workaround: Erosion defaults to 52. This is wrong for Abandoned Deck (40) until the patch lands.
3. **Boss disable hook (Luchador; Chicot in jokers_c needs it too)**:
   - Suggested patch:
     - Add `def on_disable(self, run): """Undo on_blind_start effects when disabled mid-round."""` to `BossDef`.
     - Add an `engine.disable_boss(run)` helper that sets `round.boss_active = False`, calls `boss.on_disable(run)`, resets the target to the 2x size, and calls `refresh_debuffs` and un-flips cards.
   - Luchador could then just call `engine.disable_boss(run)`.
   - Workaround: Luchador does those steps inline and calls `on_disable` through `getattr`.

## Cross-lane assumptions

- **consumables / planets**:
  - Planets have `kind is ConsumableKind.PLANET` and are used through `engine.use_consumable` (or something that emits `consumable_used(cons=...)`). Constellation relies on this.
  - Tarot use is counted in `run.flags["consumables_used"]["tarot"]` (core does this in `use_consumable`). Fortune Teller relies on this. Tarots used directly from packs must update the same counter.
  - Spectral/tarot pools come from `pools.random_consumable_key(run, kind, stream)`. Sixth Sense and Séance never get hidden spectrals (The Soul, Black Hole).
- **shop**: emits `pack_skipped(pack=...)` (Red Card), `pack_opened(pack=...)` (Hallucination) and `shop_reroll()` for every reroll, free or paid (Flash Card). Bought jokers go through `run.add_joker` so the `added` hook rolls first targets for To Do List, Mail-In Rebate and Ancient Joker.
- **run_mods**:
  - `tag_double` key for Diet Cola (skipped if not registered).
  - Bosses that discard cards (The Hook) should emit `discard(cards=..., first=...)` if Ramen, Green Joker and others are meant to see it. Today the boss `on_hand_played` hook does not emit.
- **jokers_a**: Gros Michel sets `run.flags["gros_michel_extinct"] = True` (Cavendish `in_pool`).
- **jokers_c (Blueprint/Brainstorm)**:
  - Copiers call scoring hooks inside `ctx.copy_scope(...)`. All scaling jokers here skip state changes when `ctx.copying`.
  - Hiker still adds +5 per copy, because that changes the card, not joker state.
  - Run-event copying is not assumed. Every event hook takes `**kw`.
