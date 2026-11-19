#!/usr/bin/env bash
# PPO v3: the agent plays cards itself, initialised from and KL-regularised to the
# behaviour-cloned searcher (bc_v4). Progress page: runs/compare_v3.html.
set -u
cd "$(dirname "$0")/.."
NAME=v3_agent_bc
uv run --extra rl python scripts/train_rl.py --name $NAME --round-mode agent --deck "" \
  --num-envs 64 --num-workers 12 --vec-env async --overlap-update \
  --num-steps 128 --update-epochs 2 --total-timesteps 8000000 \
  --init-checkpoint runs/bc_v4/best.pt --ref-checkpoint runs/bc_v4/best.pt \
  --ref-kl-coef 0.1 --ref-kl-anneal-steps 3000000 --ref-kl-scope round \
  --ent-coef 0.003 --hand-progress-reward 0.2 --ante-bonus-reward 0.5 --ante-bonus-scale ante \
  > runs/$NAME.stdout 2>&1 &
TRAIN=$!
sleep 60
uv run python scripts/plot_training.py $NAME v2_ent003 --out runs/compare_v3.html --watch 60 \
  > runs/compare_v3.stdout 2>&1 &
WATCH=$!
wait $TRAIN; status=$?
kill $WATCH 2>/dev/null
uv run python scripts/plot_training.py $NAME v2_ent003 --out runs/compare_v3.html
tail -n 3 runs/$NAME.stdout
exit $status
