"""The 24 skip tags.

Tags react to run events by method name with ``(run, tag, **kw)`` and return
True when used up (``run.emit`` then removes them). ``on_acquire`` runs when a
tag is obtained.

Double Tag: every tag's ``on_acquire`` first lets each held Double Tag copy it
(the Double Tags are used up; copies are not copied again).
"""

from __future__ import annotations

from ...cards import Edition
from ...hands import HAND_ORDER, SECRET_HANDS
from ...registry import VOUCHERS, Rarity, TagDef, register_tag
from ...state import PackItem, Phase, ShopItem

DOUBLE = "tag_double"
# run.shop.state key: uids of shop items placed by Uncommon/Rare Tags.
TAG_ITEMS = "run_mods_tag_items"


class _Tag(TagDef):
    def on_acquire(self, run, tag):
        if self.key != DOUBLE:
            # RULE-UNSURE: each held Double Tag makes one copy; copies are not
            # copied again.
            doubles = [t for t in run.tags if t.key == DOUBLE and t is not tag]
            if doubles:
                from ...engine import add_tag

                for d in doubles:
                    run.tags.remove(d)
                for _ in doubles:
                    add_tag(run, self.key)
        return self.acquired(run, tag)

    def acquired(self, run, tag) -> bool:
        """Effect when obtained; True if used up immediately."""
        return False


# ---------------------------------------------------------------------------
# Shop tags
# ---------------------------------------------------------------------------


class _JokerTag(_Tag):
    """Shop has a free joker of ``rarity``. Fills the main-row slots in order;
    if every slot is already a tag joker it waits for a reroll."""

    rarity: Rarity

    def _place(self, run) -> bool:
        from ... import pools

        shop = run.shop
        if shop is None:
            return False
        placed = shop.state.setdefault(TAG_ITEMS, set())
        slot = next((i for i, it in enumerate(shop.cards) if it.uid not in placed), None)
        if slot is None and len(shop.cards) >= max(run.shop_slots, 1):
            return False
        key = pools.random_joker_key(run, self.rarity, self.key)
        if key is None:
            return False
        # RULE-UNSURE: no stickers on tag jokers (the shop lane may add them).
        # Edition tags apply in acquisition order, not always after this tag.
        item = ShopItem(kind="joker", key=key, cost=0)
        if slot is None:
            shop.cards.append(item)
        else:
            shop.cards[slot] = item
        placed.add(item.uid)
        return True

    def shop_enter(self, run, tag, **kw):
        return self._place(run)

    def shop_reroll(self, run, tag, **kw):
        return self._place(run)


@register_tag
class UncommonTag(_JokerTag):
    key = "tag_uncommon"
    name = "Uncommon Tag"
    min_ante = 1
    rarity = Rarity.UNCOMMON


@register_tag
class RareTag(_JokerTag):
    key = "tag_rare"
    name = "Rare Tag"
    min_ante = 1
    rarity = Rarity.RARE


class _EditionTag(_Tag):
    """Next base-edition shop joker is free and gets ``edition``. Stays until a
    shop (or reroll) shows a base-edition joker."""

    edition: Edition

    def _apply(self, run) -> bool:
        if run.shop is None:
            return False
        for it in run.shop.cards:
            if it.kind == "joker" and it.edition is None:
                it.edition = self.edition
                it.cost = 0
                return True
        return False

    def shop_enter(self, run, tag, **kw):
        return self._apply(run)

    def shop_reroll(self, run, tag, **kw):
        return self._apply(run)


@register_tag
class NegativeTag(_EditionTag):
    key = "tag_negative"
    name = "Negative Tag"
    min_ante = 2
    edition = Edition.NEGATIVE


@register_tag
class FoilTag(_EditionTag):
    key = "tag_foil"
    name = "Foil Tag"
    min_ante = 1
    edition = Edition.FOIL


@register_tag
class HolographicTag(_EditionTag):
    key = "tag_holo"
    name = "Holographic Tag"
    min_ante = 1
    edition = Edition.HOLO


@register_tag
class PolychromeTag(_EditionTag):
    key = "tag_polychrome"
    name = "Polychrome Tag"
    min_ante = 1
    edition = Edition.POLYCHROME


def random_voucher_key(run, stream: str) -> str | None:
    """A voucher not owned and not already in the shop, whose base voucher (for
    tier-2 vouchers) is owned."""
    shown = set(run.shop.vouchers) if run.shop is not None else set()
    pool = sorted(
        k
        for k, v in VOUCHERS.items()
        if k not in run.vouchers
        and k not in shown
        and (v.requires is None or v.requires in run.vouchers)
    )
    return run.rng.choice(stream, pool) if pool else None


@register_tag
class VoucherTag(_Tag):
    key = "tag_voucher"
    name = "Voucher Tag"
    min_ante = 1

    def shop_enter(self, run, tag, **kw):
        if run.shop is None:
            return False
        key = random_voucher_key(run, "tag_voucher")
        if key is not None:
            run.shop.vouchers.append(key)
        return True


@register_tag
class CouponTag(_Tag):
    key = "tag_coupon"
    name = "Coupon Tag"
    min_ante = 1

    def shop_enter(self, run, tag, **kw):
        if run.shop is None:
            return False
        for it in run.shop.cards:
            it.cost = 0
        for p in run.shop.packs:
            p.cost = 0
        return True


@register_tag
class D6Tag(_Tag):
    key = "tag_d6"
    name = "D6 Tag"
    min_ante = 1

    def shop_enter(self, run, tag, **kw):
        if run.shop is None:
            return False
        run.shop.reroll_cost = 0
        return True


@register_tag
class InvestmentTag(_Tag):
    key = "tag_investment"
    name = "Investment Tag"
    min_ante = 1

    def round_end(self, run, tag, boss=False, **kw):
        if boss:
            tag.state["due"] = True
        return False

    def shop_enter(self, run, tag, **kw):
        # RULE-UNSURE: paid with the boss cash-out but not counted toward that
        # cash-out's interest, so it is paid when the following shop opens.
        if tag.state.get("due"):
            run.earn(25)
            return True
        return False


# ---------------------------------------------------------------------------
# Pack tags: open a free pack right away at the blind-select screen.
# ---------------------------------------------------------------------------


class _PackTag(_Tag):
    pack_kind: str
    pack_size: str = "mega"

    def _open(self, run) -> bool:
        # Only one pack can be open; a second pack tag waits for the next skip.
        if run.phase is not Phase.BLIND_SELECT or run.pack is not None or run.round is not None:
            return False
        from ... import shop

        shop.open_pack(
            run,
            PackItem(kind=self.pack_kind, size=self.pack_size, cost=0),
            return_phase=Phase.BLIND_SELECT,
        )
        return True

    def acquired(self, run, tag):
        return self._open(run)

    def blind_skipped(self, run, tag, **kw):
        return self._open(run)


@register_tag
class StandardTag(_PackTag):
    key = "tag_standard"
    name = "Standard Tag"
    min_ante = 2
    pack_kind = "standard"


@register_tag
class CharmTag(_PackTag):
    key = "tag_charm"
    name = "Charm Tag"
    min_ante = 1
    pack_kind = "arcana"


@register_tag
class MeteorTag(_PackTag):
    key = "tag_meteor"
    name = "Meteor Tag"
    min_ante = 2
    pack_kind = "celestial"


@register_tag
class BuffoonTag(_PackTag):
    key = "tag_buffoon"
    name = "Buffoon Tag"
    min_ante = 2
    pack_kind = "buffoon"


@register_tag
class EtherealTag(_PackTag):
    key = "tag_ethereal"
    name = "Ethereal Tag"
    min_ante = 2
    pack_kind = "spectral"
    pack_size = "normal"


# ---------------------------------------------------------------------------
# Immediate tags
# ---------------------------------------------------------------------------


@register_tag
class BossTag(_Tag):
    key = "tag_boss"
    name = "Boss Tag"
    min_ante = 1

    def acquired(self, run, tag):
        from ... import pools

        for b in run.blinds:
            if b.kind == "boss" and b.state == "upcoming":
                b.boss_key = pools.pick_boss(run, run.ante)
        return True


@register_tag
class HandyTag(_Tag):
    key = "tag_handy"
    name = "Handy Tag"
    min_ante = 2

    def acquired(self, run, tag):
        run.earn(run.flags.get("hands_played_total", 0))
        return True


@register_tag
class GarbageTag(_Tag):
    key = "tag_garbage"
    name = "Garbage Tag"
    min_ante = 2

    def acquired(self, run, tag):
        run.earn(run.flags.get("unused_discards_total", 0))
        return True


@register_tag
class SpeedTag(_Tag):
    key = "tag_speed"
    name = "Speed Tag"
    min_ante = 1

    def acquired(self, run, tag):
        # Core counts the current skip before handing out its tag.
        run.earn(5 * run.flags.get("blinds_skipped", 0))
        return True


@register_tag
class EconomyTag(_Tag):
    key = "tag_economy"
    name = "Economy Tag"
    min_ante = 1

    def acquired(self, run, tag):
        run.earn(min(40, max(0, run.money)))
        return True


@register_tag
class TopUpTag(_Tag):
    key = "tag_top_up"
    name = "Top-up Tag"
    min_ante = 2

    def acquired(self, run, tag):
        from ... import pools

        for _ in range(2):
            if len(run.jokers) >= run.joker_slots:
                break
            key = pools.random_joker_key(run, Rarity.COMMON, "tag_top_up")
            if key is None:
                break
            run.add_joker(key)
        return True


@register_tag
class OrbitalTag(_Tag):
    key = "tag_orbital"
    name = "Orbital Tag"
    min_ante = 2

    def acquired(self, run, tag):
        # RULE-UNSURE: the game picks the hand when the tag is offered; here it
        # is picked on acquisition, from hands that are visible (secret hands
        # only once played).
        pool = [
            h for h in HAND_ORDER if h not in SECRET_HANDS or run.hand_play_counts.get(h, 0) > 0
        ]
        hand = run.rng.choice("tag_orbital", pool)
        tag.state["hand"] = hand
        run.level_up(hand, 3)
        return True


@register_tag
class JuggleTag(_Tag):
    key = "tag_juggle"
    name = "Juggle Tag"
    min_ante = 1

    def blind_selected(self, run, tag, **kw):
        st = run.round.state
        st["hand_size_mod"] = st.get("hand_size_mod", 0) + 3
        return True


@register_tag
class DoubleTag(_Tag):
    key = DOUBLE
    name = "Double Tag"
    min_ante = 1
