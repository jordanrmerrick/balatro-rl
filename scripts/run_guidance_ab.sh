#!/usr/bin/env bash
# A/B from the v3 agent: A continues unchanged (control); B adds potential-based
# strategy shaping, strategy features and the joker swap action. Same seeds,
# budget and hyperparameters otherwise. Progress page: runs/compare_ab.html.
set -u
cd "$(dirname "$0")/.."
INIT=runs/v3_agent_bc/latest.pt
COMMON=(--round-mode agent --deck "" --num-envs 64 --num-workers 7 --vec-env async
        --overlap-update --num-steps 128 --update-epochs 2 --total-timesteps 4000000
        --lr 1e-4 --init-checkpoint "$INIT" --ent-coef 0.003
        --hand-progress-reward 0.2 --ante-bonus-reward 0.5 --ante-bonus-scale ante --seed 1)
uv run --extra rl python scripts/train_rl.py --name ab_A_control "${COMMON[@]}" \
  > runs/ab_A_control.stdout 2>&1 &
A=$!
uv run --extra rl python scripts/train_rl.py --name ab_B_guided "${COMMON[@]}" \
  --shaping 1.0 --allow-swap --strategy-features > runs/ab_B_guided.stdout 2>&1 &
B=$!
sleep 60
uv run python scripts/plot_training.py ab_A_control ab_B_guided --out runs/compare_ab.html \
  --watch 60 > runs/compare_ab.stdout 2>&1 &
W=$!
wait $A; sa=$?
wait $B; sb=$?
kill $W 2>/dev/null
uv run python scripts/plot_training.py ab_A_control ab_B_guided --out runs/compare_ab.html
for r in ab_A_control ab_B_guided; do
  uv run --extra rl python scripts/eval_agent.py runs/$r/latest.pt --seeds 1000 --deck "" \
    --workers 12 --out runs/$r/eval_shop_1000.json | tail -2
done
exit $(( sa || sb ))
