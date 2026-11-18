import random

from balatro import actions as A
from balatro.engine import legal_actions, new_run, step
from balatro.state import Phase


def random_playthrough(seed, max_steps=2000):
    run = new_run(seed=seed)
    rnd = random.Random(seed)
    for _ in range(max_steps):
        acts = legal_actions(run)
        if not acts:
            break
        # Prefer the core loop: select blinds, play/discard, leave shop.
        core = [a for a in acts if isinstance(a, (A.SelectBlind, A.PlayHand, A.Discard, A.LeaveShop))]
        step(run, rnd.choice(core or acts))
    return run


def test_first_round_setup():
    run = new_run(seed=3)
    assert run.phase is Phase.BLIND_SELECT
    step(run, A.SelectBlind())
    r = run.round
    assert run.phase is Phase.ROUND
    assert len(r.hand) == 8 and len(r.draw_pile) == 44
    assert r.target == 300 and r.hands_left == 4 and r.discards_left == 3
    # 218 subsets to play + 218 to discard
    assert sum(isinstance(a, A.PlayHand) for a in legal_actions(run)) == 218


def test_random_runs_terminate_and_are_deterministic():
    for seed in range(5):
        a = random_playthrough(seed)
        b = random_playthrough(seed)
        assert a.phase in (Phase.GAME_OVER, Phase.WON)
        assert (a.ante, a.money, a.round_num) == (b.ante, b.money, b.round_num)


def test_win_round_pays_and_opens_shop():
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    run.round.target = 1  # any hand wins
    info = step(run, A.PlayHand((0,)))
    assert info["round_won"]
    assert run.phase is Phase.SHOP
    # $4 start + $3 small blind + $3 for 3 unused hands + $0 interest... interest on $4 = 0
    assert run.money == 4 + 3 + 3
    step(run, A.LeaveShop())
    assert run.phase is Phase.BLIND_SELECT and run.current_blind.kind == "big"


def test_lose_when_out_of_hands():
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    run.round.target = 10**9
    for _ in range(4):
        info = step(run, A.PlayHand((0,)))
    assert info.get("game_over") and run.phase is Phase.GAME_OVER


def test_clone_is_independent():
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    c = run.clone()
    step(c, A.Discard((0, 1, 2)))
    assert run.round.discards_left == 3 and c.round.discards_left == 2


def test_beating_boss_advances_ante():
    run = new_run(seed=0)
    for _ in range(3):
        step(run, A.SelectBlind())
        run.round.target = 1
        step(run, A.PlayHand((0,)))
        step(run, A.LeaveShop())
    assert run.ante == 2 and run.current_blind.kind == "small"
