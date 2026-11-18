"""Random playthroughs holding lane jokers_b jokers: no crashes, deterministic per seed."""

import random

from balatro import actions as A
from balatro.engine import legal_actions, new_run, step
from balatro.state import Phase
from test_jokers_b_meta import META

KEYS = [k for k, *_ in META]


def playthrough(seed, max_steps=400):
    rnd = random.Random(seed)
    run = new_run(seed=seed, jokers=rnd.sample(KEYS, 5))
    for _ in range(max_steps):
        acts = legal_actions(run)
        if not acts:
            break
        core = [a for a in acts if isinstance(a, (A.SelectBlind, A.PlayHand, A.Discard, A.LeaveShop))]
        if rnd.random() < 0.02:
            core = [a for a in acts if isinstance(a, A.SellJoker)] or core
        step(run, rnd.choice(core or acts))
    return run


def test_random_runs_with_batch_b_jokers():
    for seed in range(12):
        a, b = playthrough(seed), playthrough(seed)
        assert (a.ante, a.money, a.round_num, len(a.deck)) == (b.ante, b.money, b.round_num, len(b.deck))
        assert a.phase in (Phase.GAME_OVER, Phase.WON, Phase.BLIND_SELECT, Phase.ROUND, Phase.SHOP)
