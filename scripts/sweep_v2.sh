#!/usr/bin/env bash
# Sweep v2: five 1M-step PPO runs in parallel on the fixed simulator, plain deck.
# Each run: 32 envs packed into 4 worker processes (~20 workers total on 18 cores).
# Progress page: runs/compare_v2.html (regenerated every 60 s by the watcher).
set -u
cd "$(dirname "$0")/.."
COMMON=(--total-timesteps 1000000 --num-envs 32 --num-workers 4 --num-steps 64
        --deck "" --round-policy balatro.search.baselines:GreedyDiscardPolicy)
mkdir -p runs
launch() {  # name, extra args...
  local name=$1; shift
  uv run --extra rl python scripts/train_rl.py --name "$name" "${COMMON[@]}" "$@" \
    > "runs/$name.stdout" 2>&1 &
  echo "$!" > "runs/$name.pid"
}
launch v2_seed0 --seed 0
launch v2_seed1 --seed 1
launch v2_seed2 --seed 2
launch v2_clearprob --seed 0 --clear-prob-fn balatro.search.estimate:estimate_clear_probability
launch v2_ent003 --seed 0 --ent-coef 0.003
RUNS="v2_seed0 v2_seed1 v2_seed2 v2_clearprob v2_ent003"
sleep 45
uv run python scripts/plot_training.py $RUNS --out runs/compare_v2.html --watch 60 \
  > runs/compare_v2.stdout 2>&1 &
WATCH=$!
wait $(cat runs/v2_*.pid)
status=$?
kill "$WATCH" 2>/dev/null
uv run python scripts/plot_training.py $RUNS --out runs/compare_v2.html
for r in $RUNS; do echo "$r: $(tail -n 2 runs/$r.stdout | tr '\n' ' ' | cut -c1-200)"; done
exit $status
