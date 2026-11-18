# Lane: shop

## Status

Done.

- Shop: done. `enter_shop` builds the main row, the ante voucher and the packs, then emits `shop_enter`. All 6 shop actions work: BuyCard, BuyAndUse, BuyVoucher, BuyPack, Reroll, LeaveShop.
- Packs: 15/15 kind×size combos (Arcana, Celestial, Spectral, Standard, Buffoon × normal/jumbo/mega) with the wiki card counts, picks and $4/$6/$8 costs.
  - Telescope, Omen Globe, The Soul and Black Hole are handled.
  - Arcana and Spectral packs deal a hand so cards that need targets can be used.
- Pools: done. `pools.py` follows the in-play duplicate rule with a Showman override, `in_pool`, legendary only on request, Gros Michel / Cavendish, enhancement gates, secret-hand planets, hidden cards, empty-pool fallbacks, and a voucher pool.
- Tests: 84 shop tests in `tests/test_shop_*.py`.

## Files changed

- `src/balatro/shop/__init__.py`: the public contract (`enter_shop`, `shop_actions`, `apply_shop_action`, `pack_actions`, `apply_pack_action`, `open_pack`) and the shop actions.
- `src/balatro/shop/items.py` (new): main-row generation, `poll_edition`, stickers, prices (edition surcharge, discount, rental, Astronomer), Magic Trick / Illusion cards, pack slots and weights, and the voucher of the ante.
- `src/balatro/shop/packs.py` (new): pack contents, the temporary pack hand, picks, skip/close and the pack queue.
- `src/balatro/pools.py`: refined pool rules. The existing signatures are kept. New helpers:
  - `in_play_keys`, `blocked_keys`
  - `joker_in_pool`, `joker_pool`, `pick_joker_key`
  - `consumable_in_pool`, `consumable_pool`, `pick_consumable_key`
  - `voucher_pool`, `random_voucher_key`
- `tests/test_shop_support.py`: throwaway content and helpers. It has no tests. `isolate_content` empties the JOKERS/CONSUMABLES/VOUCHERS/TAGS registries through monkeypatch, which restores them afterwards.
- `tests/test_shop_generation.py`, `tests/test_shop_actions.py`, `tests/test_shop_packs.py`, `tests/test_shop_pools.py`.
- `docs/lanes/shop.md`.

Test commands:
- `uv run pytest tests/test_shop_*.py`: 84 passed.
- `uv run pytest` (full suite): 119 passed, about 0.3s.

After the whole suite runs, the registries hold the same keys as before it ran.

## Behaviour summary

**Main row**
- Item type is weighted by `joker_rate` / `tarot_rate` / `planet_rate` / `playing_card_rate` / `spectral_rate`. If `playing_card_rate` is 0 and `v_magic_trick` is owned, the rate counts as 4.
- Joker rarity is 70/25/5.
- Joker editions use the game's `poll_edition`:
  - At base rates: negative 0.3%, polychrome 0.3%, holo 1.4%, foil 2%.
  - `edition_rate` scales every edition except negative.
- Stickers come from `run.sticker_odds`:
  - One roll decides eternal or perishable, so a joker never gets both. A joker that is incompatible with the rolled sticker gets nothing.
  - Rental is a separate roll.
  - Buffoon-pack jokers roll stickers too.

**Prices**
- Price = `run.item_cost(base + surcharge)`. The surcharge is foil +2, holo +3, polychrome +5, negative +5.
- Rental jokers cost $1.
- Astronomer is checked at buy time, so planets and Celestial packs already on display become free once you own it.
- When a discount voucher is redeemed, every displayed price that still equals its list price is re-priced. Prices a tag changed (e.g. Coupon Tag's $0) are kept.

**Vouchers**
- `voucher_slots` vouchers are rolled at the first shop of each ante and stored in `run.flags["shop_vouchers"]`.
- They stay on offer through that ante until bought, and are re-rolled at the next ante.
- `requires` is respected, and owned vouchers are never offered.

**Packs and rerolls**
- The first shop of a run puts a normal Buffoon Pack in pack slot 0 (`run.flags["shop_first_buffoon_given"]`).
- Pack weights are the game's summed per-variant weights, totalling 22.42.
- Reroll spends `free_rerolls` first. Otherwise it costs `reroll_cost`, then `reroll_cost += 1`, including after a $0 D6-style reroll.
- The base reroll cost is `reroll_base - reroll_discount`, reset every shop.
- A reroll replaces only the main row.

**Events**
- `card_bought(item)` fires for main-row buys and Buy-and-Use, not for vouchers or packs (matches the game).
- `pack_opened(pack)` fires after the pack is built. `pack_skipped(pack)` fires on SkipPack.

**Opening and using packs**
- Pack consumables are used immediately, as in 1.0.1. Pick actions list every valid target tuple.
- Using goes through `engine.use_consumable`, so `consumables_used`, `last_tarot_or_planet` and `consumable_used` work as usual. The card is appended to `run.consumables` (force) first, so `can_use` sees the same state as a normal use.
- Arcana and Spectral packs deal `run.hand_size` cards from a shuffled copy of `run.deck` (the real card objects) into a temporary `run.round`:
  - It is a `RoundState` with `blind.kind == "pack"`.
  - The previous `run.round` is restored when the pack closes.
- Telescope makes the first Celestial card the planet of the most-played hand. Ties go to the stronger hand, and if no hand has been played the card is random.
- Omen Globe gives each Arcana card a 20% chance to be a Spectral.
- The Soul (`c_soul`) and Black Hole (`c_black_hole`) each have a 0.3% chance per card:
  - The Soul can appear in Tarot and Spectral slots; Black Hole in Planet and Spectral slots. In a Spectral slot Black Hole's roll wins.
  - Neither ever appears in the shop.
- Standard pack cards: 40% enhanced; editions at double odds with no negative; 20% sealed, 5% for each seal.
- If a pack is opened while another is open (e.g. two pack tags), it is queued and opens when the first one closes.

## RULE-UNSURE list

- Shop playing cards (Magic Trick) cost $1 before the edition surcharge, enhanced or not.
- Rounding uses core's `item_cost` (`floor(x*(1-d)+0.5)`). The game uses `floor((x+0.5)*(1-d))`, which differs for a few odd base prices (e.g. $3 at 50% off gives $2 here and $1 in the game).
- If a consumable pool is empty (content not loaded) and no fallback card is registered, the main-row slot becomes a joker.
- With `voucher_slots > 1`, each slot rolls a distinct voucher for the ante.
- The Soul and Black Hole follow the in-play duplicate rule: one at a time unless Showman is owned. This is how I read the game's `used_jokers`.
- The pack hand is `run.hand_size` cards (joker deltas included) from a fresh shuffle of the whole deck.

## Core requests

1. **A first-class pack hand.**
   - Why: `engine.use_consumable` takes targets only from `run.round.hand`. Packs have no round, so the shop installs a temporary `RoundState(target=0, blind=BlindInfo("pack"), ...)` while an Arcana or Spectral pack is open and restores the old `run.round` on close.
   - Other code that reads `run.round` during Phase.PACK will see this pseudo-round. RL observations should key off `run.phase`.
   - Suggested patch: add `hand: list[Card]` to `PackState`, and in `use_consumable` use `hand = run.round.hand if run.round else (run.pack.hand if run.pack else [])`.
   - Workaround: the temporary round described above.
2. **Allow anytime actions during packs.**
   - Why: in the game you can sell jokers and use or sell consumables while a pack is open. `legal_actions` returns only `shop.pack_actions(run)` for Phase.PACK.
   - Suggested patch, in `engine.legal_actions`:
     - `return shop.pack_actions(run) + anytime_actions(run)`
     - in `anytime_actions`, use the hand when `run.phase in (Phase.ROUND, Phase.PACK) and run.round is not None`.
   - Workaround: none; the shop does not offer these actions during packs.
3. **Sell value includes the edition surcharge.**
   - Why: the game sells for half the buy price, which includes the edition. `Run.joker_sell_value` uses only `defn.cost`.
   - Suggested patch: `base = max(1, self.item_cost(inst.defn.cost + EDITION_SURCHARGE.get(inst.edition, 0)) // 2)`. The surcharge table is in `shop/items.py`.
   - Workaround: none; shop code uses core's value unchanged.
4. **Optional: match the game's discount rounding** in `Run.item_cost`: `max(1, floor((base + 0.5) * (1 - discount)))`.

## Cross-lane assumptions

**Keys and flags read**
- Voucher keys: `v_telescope`, `v_omen_globe`, `v_magic_trick`, `v_illusion`.
- Run attributes:
  - `playing_card_editions` (Illusion; `has_voucher("v_illusion")` also works)
  - `playing_card_rate` (Magic Trick)
  - `discount`, `edition_rate`, `reroll_discount`, `reroll_base`, `shop_slots`, `voucher_slots`, `booster_slots`
  - `spectral_rate` (Ghost Deck)
  - `sticker_odds` (stakes: e.g. `{"eternal": 0.3, "perishable": 0.3, "rental": 0.3}`)
- Rule flags: `astronomer`, `showman`.

**Content keys**
- Hidden consumables: `c_soul` and `c_black_hole` are spectrals with `hidden = True`.
- Empty-pool fallbacks: `j_joker`, `c_strength`, `c_pluto`, `c_incantation`.
- Pool gates by joker key: `j_gros_michel` and `j_cavendish` follow `run.flags["gros_michel_extinct"]` (on top of their own `in_pool`).
- Enhancement-gated jokers: `j_steel_joker`, `j_stone_joker`, `j_glass_joker`, `j_lucky_cat`, `j_golden_ticket`.
- Planets for secret hands (`hand_type` in `SECRET_HANDS`) appear only after that hand has been played.

**Tag interface**
- Tags edit `run.shop` in `shop_enter`: item and pack `.cost`, `free_rerolls`, `reroll_cost`, and appending to `shop.vouchers`.
- Pack tags call `shop.open_pack(run, PackItem(kind, size), return_phase=Phase.BLIND_SELECT)`.
- `pools.random_voucher_key(run, stream, exclude)` is available for Voucher Tag.

**Consumables lane**
- `can_use(run, targets)` is evaluated with the card already in `run.consumables` (forced append), the same state as `engine.use_consumable`.
- In packs, `targets` are cards from the temporary pack hand.
