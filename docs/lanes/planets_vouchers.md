# Lane handoff: planets_vouchers

## Status

Done: 12/12 planets and 32/32 vouchers (16 base + 16 upgrades).

## Files changed

- `src/balatro/content/consumables/planets.py`: `PlanetDef` base (kind PLANET, cost 3, `use()` levels `hand_type` by 1, secret-hand planets in pool only once `run.hand_play_counts[hand] > 0`), plus the 12 planets `c_pluto` … `c_eris`.
- `src/balatro/content/run/vouchers.py`: all 32 vouchers, each costing $10. Upgrades set `requires` to the base key.
- `tests/test_planets_vouchers_planets.py`: 20 tests.
- `tests/test_planets_vouchers_vouchers.py`: 49 tests.
- `docs/lanes/planets_vouchers.md`: this file.

## Tests

- `uv run pytest tests/test_planets_vouchers_*.py`: 69 passed in 0.04s.
- `uv run pytest`: 104 passed in 0.07s.

## What each test checks

- **Planets**: each planet is used through `step(UseConsumable)`. The test checks that its hand goes to level 2 and no other hand changes, and that `last_tarot_or_planet` and `consumables_used` are updated. It also checks the exact level-2 score of a sample hand (for example, Mercury on AS AD gives (25+22)*3).
- Further planet tests:
  - levels stack;
  - `planet_for` maps each hand to its planet;
  - the in-pool gating for secret planets works, both directly and through `pools.random_consumable_key`.
- **Vouchers**: each base voucher and each base+upgrade pair is redeemed. The test checks the exact set of `Run` attributes that changed, with before and after values. A further test checks that every voucher appears in that list.
- Derived checks:
  - prices: `item_cost`;
  - interest: `engine.interest`;
  - slots and hand size;
  - the next round's hands, discards and hand size;
  - Hieroglyph at ante 0 (target 100) and Petroglyph;
  - Director's Cut gives one reroll per ante and Retcon unlimited, both charging $10;
  - Reroll Surplus/Glut lower an open shop's `reroll_cost`.
- **Observatory**: applies x1.5 per matching planet, including Negative copies, and ignores other planets. It does nothing without the voucher. It is applied before jokers, per SPEC order. Dry runs leave the run unchanged.
- The voucher tests use an unregistered deck key (`b_pv_plain`), so the plain-deck numbers stay correct after Red Deck (+1 discard) is merged.

## Voucher effects

| Voucher | Effect |
|---|---|
| Overstock / Plus | `shop_slots += 1` each |
| Clearance Sale / Liquidation | `discount = max(discount, 0.25 / 0.5)` |
| Hone / Glow Up | `edition_rate = max(.., 2 / 4)` |
| Reroll Surplus / Glut | `reroll_discount += 2` each. If `run.shop` is open, also `shop.reroll_cost = max(0, cost - 2)` |
| Crystal Ball | `base_consumable_slots += 1` |
| Omen Globe | nothing (the shop checks `has_voucher`) |
| Telescope | nothing (the shop checks `has_voucher`) |
| Observatory | `score_main`: x1.5 mult per planet in `run.consumables` whose `hand_type` is `ctx.hand` |
| Grabber / Nacho Tong | `base_hands += 1` each |
| Wasteful / Recyclomancy | `base_discards += 1` each |
| Tarot Merchant / Tycoon | `tarot_rate = max(.., 9.6 / 32)` |
| Planet Merchant / Tycoon | `planet_rate = max(.., 9.6 / 32)` |
| Seed Money / Money Tree | `interest_cap = max(.., 50 / 100)` |
| Blank | nothing |
| Antimatter | `base_joker_slots += 1` |
| Magic Trick | `playing_card_rate = max(.., 4.0)` (the shop also checks `has_voucher`) |
| Illusion | `playing_card_editions = True` |
| Hieroglyph | `ante -= 1` (no floor, so ante 0 is reachable as in the game) and `base_hands = max(1, base_hands - 1)` |
| Petroglyph | `ante -= 1` and `base_discards = max(0, base_discards - 1)` |
| Director's Cut | `boss_rerolls = 1` (does not downgrade Retcon) |
| Retcon | `boss_rerolls = -1` (unlimited) |

## RULE-UNSURE list

- **Tarot/Planet Merchant and Tycoon**: the cards say "2X" and "4X". I used the game's actual shop weights, 4 → 9.6 (Merchant) and → 32 (Tycoon), not 8 and 16.
- **Observatory timing**: the wiki and the game apply it after the jokers, when the consumables are evaluated. The frozen SPEC (step 6) calls voucher `score_main` before jokers, and I followed the SPEC. With Joker, a Pair gives 32 × (2 × 1.5 + 4) = 224, while the game gives 32 × (2 + 4) × 1.5 = 288. See Core requests.
- **Hieroglyph hand floor**: the wiki says it cannot take hands per round below 1. I floor `base_hands` at 1 when redeemed rather than clamping the effective per-round count.
- **Hieroglyph ante floor**: there is no floor. Ante 0 is reachable, and so is ante -1 with both vouchers. Core `ante_base` treats ante < 1 as ante 0 (target 100).
- **Absolute-value vouchers** (discount, edition_rate, tarot/planet rates, interest_cap, playing_card_rate): the game assigns these values directly. I use `max(current, value)`, so a higher value set by a deck or stake is never lowered. This is the same as the game in all normal paths.

## Core requests

1. **Observatory after jokers** (optional, matches the game). In `scoring.score_hand`, move the `# 7. vouchers` loop after the `# 8. jokers` loop, and update the SPEC step list. Suggested patch:
   ```diff
   -    # 7. vouchers
   -    for v in run.vouchers:
   -        VOUCHERS[v].score_main(ctx)
   -
        # 8. jokers
        for j in jokers:
            ...
   +    # 8b. vouchers (Observatory: consumable-area planets act after jokers)
   +    for v in run.vouchers:
   +        VOUCHERS[v].score_main(ctx)
   ```
   - Workaround: none. The current SPEC order is implemented and tested in `test_observatory_needs_the_voucher_and_applies_before_jokers`. If the patch lands, change that test's expected value from `32 * 7` to `int(32 * 6 * 1.5)`.
2. **Discounted price formula** (`state.Run.item_cost`, informational).
   - The game computes `floor((cost + 0.5) * (100 - discount_percent) / 100)` (with a minimum of 1). Core computes `floor(cost * (1 - discount) + 0.5)`.
   - The two disagree for some prices. Under Clearance Sale a $10 item costs $7 in the game and $8 in core. Under Liquidation a $5 item costs $2 in the game and $3 in core.
   - Suggested patch: `return max(1, math.floor((base_cost + 0.5) * (1 - self.discount)))`.
   - This patch also changes prices when there is no discount (for example, $10 becomes 10.5 → 10, so that case is unaffected). The shop lane should confirm.
   - Workaround: my tests only assert prices where both formulas agree.

## Cross-lane assumptions

- **Shop lane**:
  - It reads `shop_slots`, `discount`, `edition_rate`, `reroll_discount` (reroll cost for a new shop = `reroll_base - reroll_discount`), `tarot_rate`, `planet_rate`, `playing_card_rate` and `playing_card_editions` when building a shop.
  - It checks `has_voucher` for `v_telescope`, `v_omen_globe` and `v_magic_trick`.
  - It only offers an upgrade voucher once its `requires` base is owned.
- **Effects inside an already-open shop**: redeeming in the shop calls `run.redeem_voucher` and so `apply`. Two cases are left to the shop lane:
  - Overstock's immediate restock of the new slot;
  - Clearance Sale/Liquidation re-pricing items already in the shop.
  
  My vouchers change only `Run` attributes, plus `run.shop.reroll_cost` for the reroll vouchers.
- **Engine**: it already handles `boss_rerolls` (`-1` = unlimited, with `flags["boss_rerolls_used"]` reset each ante), `interest_cap`, and the `base_*` values at round start.
- **Spectral lane**: Black Hole (`c_black_hole`) is a SPECTRAL and is not part of this lane. Its key is not used here.
