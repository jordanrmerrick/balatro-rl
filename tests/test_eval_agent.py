"""scripts/eval_agent.py: the summary of where lost games ended."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_eval_death_summary():
    spec = importlib.util.spec_from_file_location("eval_agent", ROOT / "scripts" / "eval_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    deaths = [
        {
            "ante": 6,
            "blind": "boss",
            "boss": "bl_wall",
            "short_frac": 0.05,
            "discards_left": 1,
            "money": 10,
        },
        {
            "ante": 6,
            "blind": "boss",
            "boss": "bl_wall",
            "short_frac": 0.4,
            "discards_left": 0,
            "money": 30,
        },
        {
            "ante": 7,
            "blind": "big",
            "boss": None,
            "short_frac": 0.7,
            "discards_left": 2,
            "money": 2,
        },
    ]
    s = mod.death_summary(deaths)
    assert s["games"] == 3 and s["by_blind"] == {"boss": 0.667, "big": 0.333}
    assert s["by_ante_blind"] == {"6/boss": 2, "7/big": 1}
    assert s["top_bosses"] == [("bl_wall", 2)]
    assert s["share_within_10pct"] == 0.333 and s["share_under_half"] == 0.333
    assert mod.death_summary([]) == {"games": 0}
