"""Teacher traces: serialisation, heuristic strategy, generation and replay."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from balatro import actions as A
from balatro.engine import legal_actions, new_run, step
from balatro.hands import HandType
from balatro.rl import traces as T
from balatro.search.searcher import SearchRoundPolicy
from balatro.state import Phase, ShopItem

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def game0():
    """Seed 0 played to game over with a cheap teacher."""
    return T.play_teacher_game(0, samples=4)


# ---------------------------------------------------------------- serialisation

def test_action_tuples_round_trip_through_json():
    assert T.action_to_tuple(A.PlayHand((0, 2, 3))) == ("PlayHand", (0, 2, 3))
    assert T.action_to_tuple(A.SelectBlind()) == ("SelectBlind",)
    assert T.action_to_tuple(A.UseConsumable(1, (4,))) == ("UseConsumable", 1, (4,))
    assert T.action_to_tuple(A.MoveJoker(0, 1)) == ("MoveJoker", 0, 1)
    every = [A.SelectBlind(), A.SkipBlind(), A.RerollBoss(), A.PlayHand((0, 2, 3)),
             A.Discard((7,)), A.UseConsumable(0), A.UseConsumable(1, (2, 5)),
             A.SellConsumable(1), A.SellJoker(2), A.MoveJoker(1, 2), A.BuyCard(0),
             A.BuyAndUse(1), A.BuyVoucher(0), A.BuyPack(1), A.Reroll(), A.LeaveShop(),
             A.PickPackCard(2, (0, 1)), A.SkipPack()]
    for a in every:
        back = T.action_from_tuple(json.loads(json.dumps(T.action_to_tuple(a))))
        assert back == a and type(back) is type(a)
    with pytest.raises(ValueError):
        T.action_from_tuple(["NotAnAction"])


# ---------------------------------------------------------------- heuristic

def _shop_run(money: int):
    """A run in the shop after the first blind, with a hand-built shop row."""
    run = new_run(seed=3)
    teacher = SearchRoundPolicy(samples=2, seed=3)
    step(run, A.SelectBlind())
    while run.phase is Phase.ROUND:
        step(run, teacher.act(run))
    assert run.phase is Phase.SHOP
    run.shop.cards = [
        ShopItem("joker", key="j_zany_joker", cost=4),  # common
        ShopItem("joker", key="j_dna", cost=8),  # rare
        ShopItem("joker", key="j_steel_joker", cost=7),  # uncommon
        ShopItem("consumable", key="c_mercury", cost=3),  # Pair planet
        ShopItem("consumable", key="c_pluto", cost=3),  # High Card planet
    ]
    run.shop.packs = []
    run.money = money
    run.hand_play_counts = {h: 0 for h in run.hand_play_counts}
    run.hand_play_counts[HandType.PAIR] = 3
    run.hand_play_counts[HandType.HIGH_CARD] = 2
    return run


def test_heuristic_buys_rarest_joker_then_planet_then_leaves():
    run = _shop_run(money=9)
    run.shop.vouchers = []
    h = T.HeuristicStrategyPolicy(seed=0, epsilon=0.0)
    assert h.act(run) == A.BuyCard(1)  # rare $8 over uncommon $7 and common $4
    run.money = 7
    assert h.act(run) == A.BuyCard(2)  # rare unaffordable -> uncommon
    run.jokers.clear()
    for _ in range(run.joker_slots):
        run.add_joker("j_zany_joker")
    assert T.most_played_hand(run) is HandType.PAIR
    assert h.act(run) == A.BuyAndUse(3)  # Mercury (Pair), not Pluto
    run.shop.cards = run.shop.cards[:3]
    assert h.act(run) == A.LeaveShop()


def test_heuristic_voucher_reserve_and_blind_select():
    run = _shop_run(money=19)
    run.shop.cards = []
    run.shop.vouchers = ["v_overstock"]
    h = T.HeuristicStrategyPolicy(seed=0, epsilon=0.0, voucher_reserve=10)
    assert h.act(run) == A.LeaveShop()  # 19 - 10 = 9 < reserve
    run.money = 20
    assert h.act(run) == A.BuyVoucher(0)
    fresh = new_run(seed=1)
    assert h.act(fresh) == A.SelectBlind()


def test_heuristic_epsilon_is_seeded_and_never_destructive():
    run = _shop_run(money=30)
    run.add_joker("j_zany_joker")
    picks = []
    for seed in (0, 0, 1):
        h = T.HeuristicStrategyPolicy(seed=seed, epsilon=1.0, max_shop_actions=1000)
        picks.append([h.act(run) for _ in range(30)])
    assert picks[0] == picks[1] and picks[0] != picks[2]
    legal = legal_actions(run)
    assert any(isinstance(a, A.SellJoker) for a in legal)
    for a in picks[0] + picks[2]:
        assert a in legal and not isinstance(a, (A.SellJoker, A.SellConsumable, A.MoveJoker))


def test_heuristic_leaves_after_max_shop_actions():
    run = _shop_run(money=30)
    h = T.HeuristicStrategyPolicy(seed=0, epsilon=1.0, max_shop_actions=3)
    acts = [h.act(run) for _ in range(4)]
    assert acts[3] == A.LeaveShop()


# ---------------------------------------------------------------- generation + replay

def test_teacher_game_is_deterministic_and_masks_round_actions(game0):
    assert game0["seed"] == 0 and game0["deck"] == "" and game0["stake"] == 1
    assert game0["final"]["phase"] == "game_over" and not game0["truncated"]
    assert len(game0["actions"]) == len(game0["teacher_mask"]) > 10
    again = T.play_teacher_game(0, samples=4)
    assert again["actions"] == game0["actions"] and again["final"] == game0["final"]
    trace = json.loads(json.dumps(game0))
    n_teacher = 0
    for run, a, is_teacher in T.replay(trace):
        assert is_teacher == (run.phase is Phase.ROUND)
        if is_teacher:
            n_teacher += 1
            assert isinstance(a, (A.PlayHand, A.Discard))
    assert n_teacher == sum(game0["teacher_mask"])


def test_replay_reproduces_finals_and_detects_tampering(game0):
    trace = json.loads(json.dumps(game0))
    assert T.replay_final(trace) == game0["final"]
    bad = json.loads(json.dumps(game0))
    bad["final"]["money"] += 1
    with pytest.raises(T.ReplayMismatch, match="money"):
        T.replay_final(bad)
    bad = json.loads(json.dumps(game0))
    bad["actions"][0] = ["LeaveShop"]  # illegal in BLIND_SELECT
    with pytest.raises(T.ReplayMismatch, match="illegal"):
        T.replay_final(bad)


def test_truncated_game_replays():
    t = T.play_teacher_game(5, samples=2, max_actions=12)
    assert t["truncated"] and len(t["actions"]) == 12
    assert T.replay_final(t) == t["final"]


def test_shard_write_load(tmp_path, game0):
    p = tmp_path / "a.jsonl.gz"
    assert T.write_traces(p, [game0, game0]) == 2
    (tmp_path / "b.jsonl.gz").write_bytes(gzip.compress(b""))
    got = list(T.load_traces(tmp_path))
    assert len(got) == 2 and got[0]["actions"] == json.loads(json.dumps(game0["actions"]))
    assert T.trace_files(tmp_path) == [tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"]


def test_gen_script_parallel_matches_serial(tmp_path):
    gen = _load_script("gen_teacher_traces")
    args = ["--games", "4", "--samples", "2", "--seed-offset", "500", "--progress-every", "0",
            "--max-actions", "25"]
    assert gen.main([*args, "--workers", "2", "--out", str(tmp_path / "par")]) == 0
    assert gen.main([*args, "--workers", "1", "--out", str(tmp_path / "ser")]) == 0
    shards = sorted(p.name for p in (tmp_path / "par").glob("*.jsonl.gz"))
    assert shards == ["traces_s500_w00.jsonl.gz", "traces_s500_w01.jsonl.gz"]
    manifest = json.loads((tmp_path / "par" / "manifest_s500.json").read_text())
    assert manifest["games"] == 4 and manifest["workers"] == 2
    assert manifest["games_per_hour_per_worker"] > 0
    assert manifest["teacher_states"] == sum(s["teacher_states"] for s in manifest["shards"])

    def by_seed(d):
        out = {}
        for t in T.load_traces(d):
            t.pop("seconds")
            out[t["seed"]] = t
        return out

    par, ser = by_seed(tmp_path / "par"), by_seed(tmp_path / "ser")
    assert sorted(par) == [500, 501, 502, 503] and par == ser
    for t in par.values():
        assert T.replay_final(t) == t["final"]
