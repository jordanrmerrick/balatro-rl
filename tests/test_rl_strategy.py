from balatro.registry import JOKERS, load_all_content
from balatro.rl.strategy import CATEGORIES, check_table, joker_category


def test_table_keys_are_real_jokers_and_categories_valid():
    load_all_content()
    assert check_table() == []
    assert {joker_category(k) for k in JOKERS} <= set(CATEGORIES)
    assert joker_category("j_cavendish") == "xmult" and joker_category("j_golden_joker") == "economy"
    assert joker_category("j_four_fingers") == "utility"
