# Lane handoff: consumables

## Status

Done. 22/22 tarots and 18/18 spectrals, including The Soul and Black Hole (both spectral with `hidden=True`).

- Tarots: `kind=TAROT`, `cost=3`. Spectrals: `kind=SPECTRAL`, `cost=4`.
- Keys follow SPEC naming, e.g. `c_fool`, `c_wheel_of_fortune`, `c_hanged_man`, `c_deja_vu`, `c_soul`, `c_black_hole`.
- Targets `(min, max)`:
  - Magician, Empress, Hierophant, Strength, Hanged Man: (1, 2)
  - Lovers, Chariot, Justice, Devil, Tower: (1, 1)
  - Star, Moon, Sun, World: (1, 3)
  - Death: (2, 2)
  - Talisman, Aura, Deja Vu, Trance, Medium, Cryptid: (1, 1)
  - Everything else: (0, 0)

## Files changed

- `src/balatro/content/consumables/tarots.py`: the tarots, plus shared helpers `hand_cards`, `refresh_hand_debuffs`, `in_hand_order`, `consumable_room`, `can_create_consumable`, `joker_room`, `poll_edition` and `create_joker`.
- `src/balatro/content/consumables/spectrals.py`: the spectrals.
- `tests/test_consumables_tarots.py`: 30 tests.
- `tests/test_consumables_spectrals.py`: 27 tests.
- `docs/lanes/consumables.md`: this file.

## Tests

- `uv run pytest tests/test_consumables_*.py`: 57 passed in under 1s.
- `uv run pytest` (full suite): 92 passed.
- `uv run ruff check src/balatro/content/consumables tests/test_consumables_*.py`: clean.

Every card is used through `step(UseConsumable)` (or `engine.use_consumable`) in a real round started with `new_run` and `step(SelectBlind)`. The tests check concrete deck and hand counts, money, hand levels, editions, seals, ranks and suits. Wheel of Fortune and Aura also have statistical checks of the 1-in-4 hit rate and the 50/35/15 edition weights.

## Behaviour notes

- **Death**: the left card in *hand order* becomes a copy of the right card, whatever order the targets were selected in. It copies rank, suit, enhancement, edition, seal and `perma_bonus`, and keeps its own uid.
- **Familiar, Grim, Incantation**: destroy 1 random hand card, then add 3 face cards, 2 Aces or 4 number cards (2–10). Each new card gets a random enhancement, never Stone. New cards go to the deck and the hand through `run.add_cards_to_deck(..., to_hand=True)`.
- **Cryptid**: adds 2 copies (new uids) to the deck and the hand.
- **Immolate**: destroys up to 5 random hand cards and pays $20.
- **Ouija**: `base_hand_size -= 1`.
- **Ectoplasm**: `base_hand_size -= n`, where n is 1, 2, 3, … for each Ectoplasm used this run. The counter is `run.flags["ectoplasm_hand_size_penalty"]`.
- **Ankh**: copies a random joker and destroys all other non-eternal jokers. The copy keeps state, edition (Negative is stripped), stickers and extra sell value. Not usable with no jokers or with full joker slots.
- **Hex**: gives Polychrome to a random joker without an edition and destroys all other non-eternal jokers. Not usable when no joker lacks an edition.
- **Wheel of Fortune**: rolls `run.chance("wheel_of_fortune", 1, 4)`, so Oops! All 6s applies. On a hit it adds Foil, Holographic or Polychrome (50/35/15) to a random joker without an edition. Not usable when every joker has an edition.
- **Wraith**: creates a Rare joker and sets money to $0, which also clears debt.
- **Judgement**: creates a random joker (rarity rolled 70/25/5).
- **The Soul**: creates a Legendary joker.
- **Wraith, Judgement, The Soul**: need a free joker slot. They never add stickers.
- **Hermit**: +min(money, 20), and nothing while in debt.
- **Temperance**: pays `sum(run.joker_sell_value(j))`, capped at $50.
- **Black Hole**: +1 level to all 12 hands.
- **Fool, Emperor, High Priestess**: need consumable room. The used card's own slot counts as free.
- **Boss debuffs**: cards that change mid-round are re-checked with `engine.refresh_debuffs`.

## RULE-UNSURE

1. Familiar, Grim, Incantation, Sigil, Ouija and Immolate need at least 2 cards in hand. The wiki says they can't be used with only 1 card in hand.
2. Familiar, Grim, Incantation and Immolate destroy cards through `run.destroy_cards`, which emits `cards_destroyed`. The wiki says the real game does not scale Glass Joker on these, which it calls a presumed bug. We do not reproduce that bug.
3. Ankh's copy keeps state, edition (minus Negative), stickers, `extra_sell_value` and the debuffed flag, and its `added` hook runs.
4. Jokers created by Judgement, Wraith and The Soul roll natural edition odds through `poll_edition`: Negative 0.3%, Polychrome 0.3%, Holographic 1.4%, Foil 2%. All but Negative scale with `run.edition_rate`.
5. A card counts as "used from the consumable area" when a consumable with its key is in `run.consumables`, because `can_use` is not told where the card comes from. It matters only for the room check on Fool, Emperor and High Priestess.

## Core requests

1. **Hand outside rounds (packs).**
   - Problem: targets and hand-wide effects (Sigil, Ouija, Familiar, Grim, Incantation, Immolate) read `run.round.hand`. In Arcana and Spectral packs opened from the shop, `run.round` is None, so hand-wide spectrals are unusable and target cards can't be picked.
   - Suggested patch: add `Run.current_hand() -> list[Card]` that returns `run.round.hand`, or the pack's drawn hand (e.g. `run.pack.state["hand"]`) while a pack is open. Use it in `engine.anytime_actions`, `engine.use_consumable` and the shop's pack-use path.
   - Workaround: `tarots.hand_cards(run)` is the single place to change.
2. **`can_use` doesn't know the source.**
   - Problem: the game allows The Fool, Emperor and High Priestess with a full area only when the card itself sits in the area.
   - Suggested patch: either `ConsumableDef.can_use(run, targets, *, in_area: bool = True)` with the shop passing `in_area=False` for pack and buy-and-use, or have `engine.use_consumable` pop the card before calling `can_use`.
   - Workaround: `can_create_consumable` matches on the key (RULE-UNSURE 5).
3. **Joker copy helper.**
   - Problem: Ankh builds the `JokerInstance` copy itself.
   - Suggested patch: add `Run.copy_joker(inst, *, strip_negative=False) -> JokerInstance` (deepcopy state, copy edition and stickers, append, call `added`), so Ankh and Invisible Joker share one implementation.
4. **Shared edition roll.**
   - Problem: `poll_edition` lives in `content/consumables/tarots.py`, and the shop lane probably has its own edition roll.
   - Suggested patch: move it into `pools.py` (shop lane owns that file) and import it here.

## Cross-lane assumptions

- Core sets `run.flags["last_tarot_or_planet"]` and never stores `c_fool` there. Core also counts `run.flags["consumables_used"]`. The Fool creates that key only if it is registered.
- **planets_vouchers**:
  - Planets register with `kind=PLANET` so High Priestess can find them through `pools.random_consumable_key(run, PLANET, "high_priestess")`.
  - Hone and Glow Up set `run.edition_rate`.
- **jokers_c**: legendaries use `Rarity.LEGENDARY` so The Soul finds them. With none registered, the pool falls back to `j_joker`.
- **shop**:
  - Decides when hidden cards (The Soul, Black Hole) appear, using `pools.random_consumable_key(..., allow_hidden=True)`.
  - Uses pack consumables by calling `defn.can_use` / `defn.use` and then recording `last_tarot_or_planet` and `consumables_used` the same way `engine.use_consumable` does.
- Jokers that react to these cards (Glass Joker, Canio, Hologram, Fortune Teller, Constellation, …) listen to `cards_destroyed`, `cards_added` and `consumable_used`, which these cards trigger through the core run helpers.
