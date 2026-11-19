#!/usr/bin/env bash
# From the guided run B: B-long continues B unchanged; C adds stronger economy
# shaping (preset v2) and a higher entropy bonus on shop/strategic states only.
# 8M steps each, same seed and budget. Progress page: runs/compare_bc.html.
set -u
cd "$(dirname "$0")/.."
INIT=runs/ab_B_guided/latest.pt
COMMON=(--round-mode agent --deck "" --num-envs 64 --num-workers 7 --vec-env async
        --overlap-update --num-steps 128 --update-epochs 2 --total-timesteps 8000000
        --lr 1e-4 --init-checkpoint "$INIT" --ent-coef 0.003
        --hand-progress-reward 0.2 --ante-bonus-reward 0.5 --ante-bonus-scale ante --seed 2
        --shaping 1.0 --allow-swap --strategy-features)
uv run --extra rl python scripts/train_rl.py --name g_B_long "${COMMON[@]}" \
  > runs/g_B_long.stdout 2>&1 &
B=$!
uv run --extra rl python scripts/train_rl.py --name g_C_econ "${COMMON[@]}" \
  --shaping-preset v2 --ent-coef-strategic 0.01 > runs/g_C_econ.stdout 2>&1 &
C=$!
sleep 60
uv run python scripts/plot_training.py g_B_long g_C_econ ab_B_guided --out runs/compare_bc.html \
  --watch 60 > runs/compare_bc.stdout 2>&1 &
W=$!
wait $B; sb=$?
wait $C; sc=$?
kill $W 2>/dev/null
uv run python scripts/plot_training.py g_B_long g_C_econ ab_B_guided --out runs/compare_bc.html
for r in g_B_long g_C_econ; do
  uv run --extra rl python scripts/eval_agent.py runs/$r/latest.pt --seeds 1000 --deck "" \
    --workers 12 --out runs/$r/eval_shop_1000.json | tail -2
done
exit $(( sb || sc ))
