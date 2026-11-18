"""The 8 stakes. ``new_run`` applies every stake whose level is at most the
chosen one, in level order, so each stake only adds its own rule."""

from __future__ import annotations

from ...registry import StakeDef, register_stake


@register_stake
class WhiteStake(StakeDef):
    key = "stake_white"
    name = "White Stake"
    level = 1


@register_stake
class RedStake(StakeDef):
    key = "stake_red"
    name = "Red Stake"
    level = 2

    def apply(self, run):
        run.small_blind_reward = 0


@register_stake
class GreenStake(StakeDef):
    key = "stake_green"
    name = "Green Stake"
    level = 3

    def apply(self, run):
        run.scaling = 2


@register_stake
class BlackStake(StakeDef):
    key = "stake_black"
    name = "Black Stake"
    level = 4

    def apply(self, run):
        run.sticker_odds["eternal"] = 0.3


@register_stake
class BlueStake(StakeDef):
    key = "stake_blue"
    name = "Blue Stake"
    level = 5

    def apply(self, run):
        run.base_discards -= 1


@register_stake
class PurpleStake(StakeDef):
    key = "stake_purple"
    name = "Purple Stake"
    level = 6

    def apply(self, run):
        run.scaling = 3


@register_stake
class OrangeStake(StakeDef):
    key = "stake_orange"
    name = "Orange Stake"
    level = 7

    def apply(self, run):
        run.sticker_odds["perishable"] = 0.3


@register_stake
class GoldStake(StakeDef):
    key = "stake_gold"
    name = "Gold Stake"
    level = 8

    def apply(self, run):
        run.sticker_odds["rental"] = 0.3
