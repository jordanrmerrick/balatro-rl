"""The 12 planet cards. Each levels up one poker hand by 1.

Planets for the secret hands (Five of a Kind, Flush House, Flush Five) only
enter the pool once that hand has been played this run.
"""

from __future__ import annotations

from typing import ClassVar

from ...hands import SECRET_HANDS, HandType
from ...registry import ConsumableDef, ConsumableKind, register_consumable


class PlanetDef(ConsumableDef):
    """Shared behavior: use() levels up ``hand_type`` by one."""

    kind = ConsumableKind.PLANET
    cost = 3
    hand_type: ClassVar[HandType]

    def in_pool(self, run) -> bool:
        if self.hand_type in SECRET_HANDS:
            return run.hand_play_counts[self.hand_type] > 0
        return True

    def use(self, run, targets) -> None:
        run.level_up(self.hand_type, 1)


@register_consumable
class Pluto(PlanetDef):
    key = "c_pluto"
    name = "Pluto"
    hand_type = HandType.HIGH_CARD


@register_consumable
class Mercury(PlanetDef):
    key = "c_mercury"
    name = "Mercury"
    hand_type = HandType.PAIR


@register_consumable
class Uranus(PlanetDef):
    key = "c_uranus"
    name = "Uranus"
    hand_type = HandType.TWO_PAIR


@register_consumable
class Venus(PlanetDef):
    key = "c_venus"
    name = "Venus"
    hand_type = HandType.THREE_OF_A_KIND


@register_consumable
class Saturn(PlanetDef):
    key = "c_saturn"
    name = "Saturn"
    hand_type = HandType.STRAIGHT


@register_consumable
class Jupiter(PlanetDef):
    key = "c_jupiter"
    name = "Jupiter"
    hand_type = HandType.FLUSH


@register_consumable
class Earth(PlanetDef):
    key = "c_earth"
    name = "Earth"
    hand_type = HandType.FULL_HOUSE


@register_consumable
class Mars(PlanetDef):
    key = "c_mars"
    name = "Mars"
    hand_type = HandType.FOUR_OF_A_KIND


@register_consumable
class Neptune(PlanetDef):
    key = "c_neptune"
    name = "Neptune"
    hand_type = HandType.STRAIGHT_FLUSH


@register_consumable
class PlanetX(PlanetDef):
    key = "c_planet_x"
    name = "Planet X"
    hand_type = HandType.FIVE_OF_A_KIND


@register_consumable
class Ceres(PlanetDef):
    key = "c_ceres"
    name = "Ceres"
    hand_type = HandType.FLUSH_HOUSE


@register_consumable
class Eris(PlanetDef):
    key = "c_eris"
    name = "Eris"
    hand_type = HandType.FLUSH_FIVE
