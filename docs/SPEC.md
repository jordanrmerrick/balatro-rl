# Balatro simulator: core contract

- This file is the contract every Wave 1 lane builds against.
- The core (everything directly under `src/balatro/` plus `content/jokers/examples.py`) is frozen during Wave 1.
- Each lane owns only the files listed for it below and adds tests named `tests/test_<lane>_*.py`.
- If a lane needs a core change, it writes the request in its handoff file instead of editing core.

## Layout

- `cards.py` holds playing cards; `hands.py` detects poker hands and base values.
- `scoring.py` is the scoring pipeline and `ScoreContext`; `engine.py` is the run state machine.
- `state.py` holds `Run`, joker/consumable/tag instances and round state; `registry.py` holds the `*Def` base classes.
- `pools.py` picks random content; `shop/` is the shop; `policy.py` is the round-policy interface.
- `content/` holds jokers, consumables and run modifiers; `search/` and `rl/` hold agents.

Run tests with `uv run pytest`. Run one lane's tests with `uv run pytest tests/test_<lane>_*.py`.

## Rules source

- There is no access to the game's source. Use the Balatro fan wiki (balatrogame.fandom.com, balatrowiki.org) and well-known game behavior.
- When a detail is uncertain, pick the most common wiki reading, note it in a code comment starting `# RULE-UNSURE:`, and list it in your handoff.
- Target version: Balatro 1.0.1 (current release values).

## Naming keys

- Keys are the prefix plus the snake_case name with punctuation dropped and accents removed.
- Jokers `j_`: "Oops! All 6s" -> `j_oops_all_6s`, "8 Ball" -> `j_8_ball`, "Mr. Bones" -> `j_mr_bones`, "Séance" -> `j_seance`.
- Consumables `c_`, dropping "The": "The Fool" -> `c_fool`, "The Wheel of Fortune" -> `c_wheel_of_fortune`; planets `c_pluto`; "Black Hole" -> `c_black_hole`.
- Bosses `bl_`, dropping "The": "The Hook" -> `bl_hook`, "Amber Acorn" -> `bl_amber_acorn`.
- Tags `tag_`, dropping "Tag": "Double Tag" -> `tag_double`. Vouchers `v_`: `v_overstock`, `v_overstock_plus`. Decks `b_`: `b_red`. Stakes `stake_<color>`.

## Content hooks

- Define content by subclassing a `*Def` in `registry.py` and decorating it with `@register_*`. Read `content/jokers/examples.py` first.
- Scoring hooks get `(ctx, inst, ...)`. They may change only `ctx`, `inst.state` and the cards passed in.
- Anything that touches the run during scoring goes through `ctx.defer(lambda run: ...)` (create cards, jokers, consumables) or `ctx.destroy(card)`.
- Money during scoring goes through `ctx.add_money`. Read money with `ctx.current_money`.
- When `ctx.copying` is true (Blueprint, Brainstorm), do not change `inst.state`.
- Random rolls use `ctx.chance(stream, n, d)` in scoring or `run.chance(stream, n, d)` elsewhere, so Oops! All 6s applies. Other randomness uses `run.rng.<method>("<stream name>", ...)`; never the `random` module.
- Use a stream name unique to your effect, e.g. `"bloodstone"`.

### Scoring order (`scoring.score_hand`)

1. Detect the hand (rule flags from jokers apply). A boss may block it, giving a score of 0.
2. Jokers `before`.
3. Base chips and mult from the hand level, then the boss's `modify_base`.
4. Scoring cards left to right, each repeated `1 + red seal + sum(repetitions_scored)`: chips, enhancement, gold seal, edition, then every joker's `card_scored`.
5. Held cards left to right, repeated `1 + red seal + sum(repetitions_held)`: steel x1.5, then every joker's `card_held`.
6. Jokers left to right: foil/holo edition, `main`, every joker's `other_joker(other=this one)`, then polychrome.
7. Vouchers `score_main` (Observatory), after the jokers as in the game.
8. Deck `final_score`, then `total = floor(chips * mult)`, then jokers `after`, then glass cards roll 1 in 4 to shatter.
   A hand blocked by a boss scores 0 but still runs jokers `after` and the glass rolls.

Debuffed cards score nothing, and `ctx.is_face` is False for them. Dry runs keep each card's debuff and face-down state.

Useful `ctx` members:
- `hand`, `scoring`, `played`, `held`, `contains(HandType)`, `is_face(card)` (Pareidolia-aware), `is_suit(card, suit)` (Smeared-aware).
- `is_first_hand`, `is_final_hand`, `jokers`, `joker_right_of(inst)`, `leftmost_joker()`, `copy_scope(inst)`.
- `lucky_triggered`, `hand_levels`, `boss_active`, `dry_run`, `run`.

### Run events

- Run events are called by method name on jokers as `(run, inst, **kw)`, on tags as `(run, tag, **kw) -> consumed`, and on the deck as `(run, **kw)`.
- Core emits: `blind_selected(blind)`, `round_start()`, `discard(cards, first)`, `hand_played(ctx)`, `round_end(boss)`, `blind_skipped()`, `cards_added(cards)`, `cards_destroyed(cards)`, `consumable_used(cons)`, `joker_sold(other)`, `shop_exit()`.
- Core also calls the joker's own `added(run, inst)`, `removed(run, inst)` and `sold(run, inst)`.
- The shop lane must emit `shop_enter()`, `shop_reroll()`, `pack_opened(pack)`, `pack_skipped(pack)` and `card_bought(item)`.

### Query hooks (pure)

- `hand_size_delta`, `hands_delta`, `discards_delta`, `joker_slots_delta`, `consumable_slots_delta`.
- `end_of_round_money`, `sell_value_bonus`, `prevents_death`, `in_pool`.
- Rule flags are a class attribute `flags = frozenset({...})` drawn from `registry.RULE_FLAG_NAMES`.

### Run helpers

- `run.add_joker(key, edition)` respects slots. `run.remove_joker(inst)`. `run.add_consumable(key)` respects slots.
- `run.add_cards_to_deck(cards, to_hand=)`, `run.destroy_cards(cards)`, `run.level_up(hand, n)`, `run.earn(n)`, `run.can_afford(cost)`.
- `run.flag_set()`, `run.flags[...]` (shared scratch; namespace your keys), `run.has_voucher(key)`, `run.redeem_voucher(key)`.
- `engine.add_tag(run, key)`, `engine.draw_to_hand(run, n)`.
- `engine.disable_boss(run)` turns off the current boss mid-round. It calls the boss's `on_disable` hook, shrinks The Wall and Violet Vessel to a normal 2x boss, and clears debuffs.
- `pools.random_joker_key(run, rarity)`, `pools.random_consumable_key(run, kind)`, `pools.planet_for(hand)`.

Shop contract:
- Shop data types are `ShopItem`, `PackItem`, `ShopState` and `PackState` in `state.py`.
- Tags change the shop in their `shop_enter(run, tag)` hook, which the shop lane emits after building the shop. Example: Coupon Tag sets item costs to 0.
- After a paid reroll the shop sets `shop.reroll_cost += 1`. It never recomputes the cost from the base, so D6 Tag can set it to 0.
- Pack-granting tags call `shop.open_pack(run, PackItem(...), return_phase=Phase.BLIND_SELECT)`.
- Chaos the Clown adds `run.shop.free_rerolls += 1` in `shop_enter`; the shop spends free rerolls first.
- The shop checks vouchers with `run.has_voucher(key)` for Telescope, Omen Globe and Magic Trick, and reads the `Run` attributes the vouchers set.

Decks: `new_run(deck=None)` (the default) is a plain 52-card deck with no deck effects. Real decks, including Red Deck, are only used when passed explicitly, e.g. `new_run(deck="b_red")`.

Known shared flag keys:
- `gros_michel_extinct`: set by Gros Michel, read by Cavendish.
- `last_tarot_or_planet`: set by core, read by The Fool.
- `consumables_used`: a dict of counts by kind.
- `blinds_skipped`, `last_cashout`, `hands_played_total`, `unused_discards_total` (set by core).
- `played_this_ante`: `{"ante": n, "uids": set}` of card uids played this ante, updated after the boss's `on_hand_played` (The Pillar). `jokers_sold_total` (Verdant Leaf); core refreshes card debuffs after a joker is sold mid-round.
- `HandResult.played` lists every played card in order (The Psychic).
- `starting_deck_size` (Erosion), `consumable_keys_used`: a set of keys (Satellite), and `bosses_defeated`, which keys the shop voucher (set by core).
- Rental jokers sell for $1 plus extra value. Selling a consumable adds its `extra_sell_value` and emits `consumable_sold(cons)`.

Base-value attributes that vouchers, decks and stakes change are listed in `Run.__init__`.

## Wave 1 lanes

Each lane owns its listed files plus `tests/test_<lane>_*.py`, and writes its handoff to `docs/lanes/<lane>.md`. Do not edit anything else.

| Lane | Owns | Content |
|---|---|---|
| jokers_a | `content/jokers/batch_a.py` | Jokers 1–50 below |
| jokers_b | `content/jokers/batch_b.py` | Jokers 51–100 |
| jokers_c | `content/jokers/batch_c.py` | Jokers 101–150 (copy jokers, legendaries) |
| consumables | `content/consumables/tarots.py`, `spectrals.py` | 22 tarots, 18 spectrals |
| planets_vouchers | `content/consumables/planets.py`, `content/run/vouchers.py` | 12 planets, 32 vouchers |
| run_mods | `content/run/bosses.py`, `tags.py`, `decks.py`, `stakes.py` | 28 bosses, 24 tags, 15 decks, 8 stakes |
| shop | `shop/` (whole package), `pools.py` | Shop, rerolls, packs, editions/stickers, pricing |
| search | `search/` | Round searcher, baselines, evaluation harness |
| rl | `rl/`, `pyproject.toml`, `uv.lock` | Gymnasium env, transformer policy, PPO on MPS |

Jokers already done in `examples.py` (skip them): Joker, Greedy Joker, Jolly Joker, Hack, Baron, Ride the Bus.

**Jokers 1–50 (jokers_a):**
Joker, Greedy Joker, Lusty Joker, Wrathful Joker, Gluttonous Joker, Jolly Joker, Zany Joker, Mad Joker, Crazy Joker, Droll Joker, Sly Joker, Wily Joker, Clever Joker, Devious Joker, Crafty Joker, Half Joker, Joker Stencil, Four Fingers, Mime, Credit Card, Ceremonial Dagger, Banner, Mystic Summit, Marble Joker, Loyalty Card, 8 Ball, Misprint, Dusk, Raised Fist, Chaos the Clown, Fibonacci, Steel Joker, Scary Face, Abstract Joker, Delayed Gratification, Hack, Pareidolia, Gros Michel, Even Steven, Odd Todd, Scholar, Business Card, Supernova, Ride the Bus, Space Joker, Egg, Burglar, Blackboard, Runner, Ice Cream.

**Jokers 51–100 (jokers_b):**
DNA, Splash, Blue Joker, Sixth Sense, Constellation, Hiker, Faceless Joker, Green Joker, Superposition, To Do List, Cavendish, Card Sharp, Red Card, Madness, Square Joker, Séance, Riff-Raff, Vampire, Shortcut, Hologram, Vagabond, Baron, Cloud 9, Rocket, Obelisk, Midas Mask, Luchador, Photograph, Gift Card, Turtle Bean, Erosion, Reserved Parking, Mail-In Rebate, To the Moon, Hallucination, Fortune Teller, Juggler, Drunkard, Stone Joker, Golden Joker, Lucky Cat, Baseball Card, Bull, Diet Cola, Trading Card, Flash Card, Popcorn, Spare Trousers, Ancient Joker, Ramen.

**Jokers 101–150 (jokers_c):**
Walkie Talkie, Seltzer, Castle, Smiley Face, Campfire, Golden Ticket, Mr. Bones, Acrobat, Sock and Buskin, Swashbuckler, Troubadour, Certificate, Smeared Joker, Throwback, Hanging Chad, Rough Gem, Bloodstone, Arrowhead, Onyx Agate, Glass Joker, Showman, Flower Pot, Blueprint, Wee Joker, Merry Andy, Oops! All 6s, The Idol, Seeing Double, Matador, Hit the Road, The Duo, The Trio, The Family, The Order, The Tribe, Stuntman, Invisible Joker, Brainstorm, Satellite, Shoot the Moon, Driver's License, Cartomancer, Astronomer, Burnt Joker, Bootstraps, Canio, Triboulet, Yorick, Chicot, Perkeo.

Per-round targets that change each round (The Idol, Ancient Joker, Castle, Mail-In Rebate, To Do List) re-roll in `round_end` or `blind_selected` and store the target in `inst.state`.

## Handoff format (`docs/lanes/<lane>.md`)

- **Status**: done or partial, with counts such as "48/50 jokers".
- **Files changed**, and the test command with its result.
- **RULE-UNSURE list**: each uncertain rule and the reading chosen.
- **Core requests**: each change needed in core files, with why and a suggested patch. Say how you worked around it.
- **Cross-lane assumptions**: keys or flags you rely on from other lanes.
