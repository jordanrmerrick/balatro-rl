# Lane run_mods: handoff

## Status

**Done.** Bosses 28/28 (23 regular, 5 showdown), tags 24/24, decks 15/15, stakes 8/8.

## Files changed

- `src/balatro/content/run/bosses.py`: every boss blind, plus `most_played_hand(run)` (The Ox's target).
- `src/balatro/content/run/tags.py`: every tag, plus `random_voucher_key(run, stream)` (used by Voucher Tag).
- `src/balatro/content/run/decks.py`: every deck.
- `src/balatro/content/run/stakes.py`: every stake.
- Tests: `tests/test_run_mods_bosses.py` (63 incl. parametrized), `tests/test_run_mods_tags.py` (28), `tests/test_run_mods_decks_stakes.py` (18).

Test command: `uv run pytest tests/test_run_mods_*.py` gives 109 passed in about 0.2s. The full suite (`uv run pytest`) gives 144 passed. `ruff check` is clean.

What the tests cover:
- Each boss is played through a real round with `step()`. The tests check exact scores, money, levels, hand and pile sizes, debuff and face-down flags, targets, the reward, and `boss_triggered`.
- A smoke test plays 3 random rounds against each of the 28 bosses.
- Each tag is checked through `add_tag`, `SkipBlind`, `run.emit("shop_enter" / "shop_reroll")` or a real round. Pack tags are tested with `shop.open_pack` monkeypatched.
- Each deck is checked through `new_run(deck=...)`, and each stake through `new_run(stake=...)`.

## Implementation notes

- **`boss_triggered`** (read by Matador) is reset at the start of every played hand. It is set only by bosses the wiki lists as Matador-compatible:
  - The Ox, The Arm, The Psychic, The Eye, The Mouth and The Flint, when their effect applies.
  - Club, Goad, Window, Head, Plant, Pillar and Verdant Leaf, when a scoring card is debuffed.
  - The Hook, Tooth, Water, Needle and the other non-compatible bosses never set it.
- **Dry runs.** Effects applied in `on_hand_played` are mirrored in `modify_base` when `ctx.dry_run` is set, touching only `ctx`, so search estimates match real play:
  - The Arm scores at level − 1.
  - The Tooth adds −$1 per card to `ctx.money`.
  - The Ox brings `ctx.current_money` to $0.
- **Suit bosses** test the Wild enhancement directly, because `Card.is_wild` is False for a card that is already debuffed and the debuff would flip on and off at each refresh. Wild cards are debuffed; with Smeared Joker, the same-colour suit is debuffed too; Stone cards are not.
- **Crimson Heart** stores the uid of the disabled joker in `run.flags["bl_crimson_heart_disabled_uid"]`.
  - It re-picks after every hand and never repeats the last pick unless there is only one joker. Perishable jokers that have already expired are never picked.
  - On defeat it clears only its own debuff; a perishable that expired at that cash-out stays debuffed.
- **Cerulean Bell and The Serpent:**
  - Cerulean Bell draws the hand itself inside `on_blind_start`, `after_hand` and `on_discard`, then picks the forced card. The engine's own draw then draws 0. After the winning hand it does not draw, so held-card cash-out effects are unchanged.
  - The Serpent sets `round.state["hand_size_mod"]` so that `draw_to_hand` draws exactly 3.
- **Hand size changes add to `hand_size_mod`** rather than overwriting it, so Juggle Tag (+3) and The Manacle (−1) stack.
- **Double Tag:** every tag's `on_acquire` first lets each held Double Tag make one copy. The Double Tags are used up, and copies are not copied again.
- **Uncommon and Rare Tags** replace main-row shop items in order. Replaced items are tracked by uid in `run.shop.state["run_mods_tag_items"]`. When every slot already holds a tag joker, the remaining tags wait for `shop_reroll`. If the row is shorter than `run.shop_slots`, they append instead.
- **Edition Tags** apply to the first joker item with no edition, on `shop_enter` or `shop_reroll`. If there is none, the tag is kept.
- **Pack tags** call `shop.open_pack(run, PackItem(kind, size, cost=0), return_phase=Phase.BLIND_SELECT)`. They open on acquisition, but only in BLIND_SELECT with no open pack and no round in progress. Otherwise they wait and retry at the next `blind_skipped`.
- **Decks** grant starting vouchers and consumables only if the key is registered (`VOUCHERS` / `CONSUMABLES`):
  - Magic: `v_crystal_ball`, plus `c_fool` ×2.
  - Nebula: `v_telescope`.
  - Ghost: `c_hex`.
  - Zodiac: `v_tarot_merchant`, `v_planet_merchant`, `v_overstock`.

## RULE-UNSURE

1. **The Hook:** it discards 2 random held cards before scoring. It fires the `discard` event (and purple seals) with `first=False`, so first-discard effects such as Burnt Joker do not trigger, which matches the wiki. One side effect: Trading Card will not trigger from Hook discards either.
2. **The Ox:** the game fixes the hand when the ante starts. Nothing in the engine runs at that point, so it is fixed when the boss blind starts and stored in `round.state["ox_hand"]`. Ties go to the stronger hand, and it is High Card if nothing has been played.
3. **Investment Tag:** the $25 is not counted toward the boss cash-out's interest. It is paid when the following shop opens (`shop_enter`), and Mr. Bones saves count.
4. **Orbital Tag:** the hand is picked when the tag is acquired, not when it is offered. Secret hands are eligible only once played.
5. **Double Tag with several Doubles held:** each one makes one copy (2 Doubles + X gives 3 X), and copies do not trigger further Doubles.
6. **Uncommon and Rare Tag jokers** get no stickers on Black Stake or higher. The shop lane may add them.
7. **Edition Tags and Uncommon/Rare:** they apply in the order the tags were acquired. In the game, joker-creating tags always resolve before edition tags.
8. **Amber Acorn:** jokers are shuffled, and "face down" is only recorded in `round.state["jokers_face_down"]`. With Chicot the shuffle does not happen (the game shuffles, then disables).
9. **Joker-disabling effects mid-round (Luchador):** leftovers stay until the round ends — the Crimson Heart debuff, the Cerulean forced card and the Serpent `hand_size_mod`. The Crimson debuff is cleared only by `on_defeat`.
10. **Wheel and Fish:** the Wheel's 1 in 7 uses `run.chance`, so Oops! All 6s applies. The Fish flips only cards drawn after a played hand; cards drawn after a discard are face up.
11. **The Pillar:** an enhancement change does not remove the debuff (the wiki says it does).

## Core requests

The first three were landed by the supervisor during this lane (commits 68dd137 and dcdbb2c) and are used directly:
- The `new_run(deck=None)` baseline.
- `run.flags["played_this_ante"]` (The Pillar).
- `run.flags["jokers_sold_total"]`, with debuffs refreshed after a sale (Verdant Leaf).
- `HandResult.played` (The Psychic).

Still open:

1. **A pack-closed event.** No event fires when a pack closes and play returns to BLIND_SELECT, so a second pack tag waits until the next skip. The shop lane could emit `pack_closed(pack)` from the close path, after the phase is restored. Pack tags would then retry in that hook (`def pack_closed(self, run, tag, **kw): return self._open(run)`).
2. **`pools.random_voucher_key(run, stream)`.** Voucher Tag uses a local helper in `tags.py`: vouchers not owned and not already in the shop, whose `requires` is owned. The shop lane may want to own a shared version.
3. **A boss-disable helper.** For Luchador and Chicot, a core `engine.disable_boss(run)` could set `round.boss_active = False`, call a new `BossDef.on_disable(run)` (Crimson Heart restores its joker, Cerulean Bell clears `forced_card_uid`, The Serpent and The Manacle reset `hand_size_mod`), then refresh debuffs.

## Cross-lane assumptions

- **Keys read from other lanes** (all guarded with `if key in ...`):
  - Vouchers: `v_crystal_ball`, `v_telescope`, `v_tarot_merchant`, `v_planet_merchant`, `v_overstock`.
  - Consumables: `c_fool`, `c_hex`.
- **The shop lane:**
  - emits `shop_enter` after building `run.shop`, and `shop_reroll` after regenerating the main row;
  - uses `ShopItem.kind == "joker"` for jokers;
  - honours `ShopItem.cost == 0`, `PackItem.cost == 0` and `shop.reroll_cost == 0`;
  - when `open_pack` is called, it sets `run.pack` and `Phase.PACK`;
  - pack kinds and sizes used here: `standard`, `arcana`, `celestial` and `buffoon` as `mega`, and `spectral` as `normal`.
- **The shop lane applies stickers** using `run.sticker_odds` (set by the stakes) and gives Ghost Deck spectrals from `run.spectral_rate = 2.0`.
- **Matador (jokers_c)** reads `run.round.boss_triggered`. It is set before scoring in `on_hand_played`, so it is valid during scoring hooks and in `hand_played`.
- **Diet Cola (jokers_b)** should call `engine.add_tag(run, "tag_double")`. Double Tag only copies tags obtained afterwards.
- **Shared flags:**
  - Read: `hands_played_total`, `unused_discards_total`, `blinds_skipped`, `played_this_ante`, `jokers_sold_total`.
  - Written: `bl_crimson_heart_disabled_uid` (run.flags) and `run_mods_tag_items` (run.shop.state).
