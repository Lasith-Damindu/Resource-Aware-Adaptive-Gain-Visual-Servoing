#!/usr/bin/env bash
# Re-run the full study (CPU only). About 2 h on 2 cores, mostly the v1 CAQL evaluation.
#   ./reproduce.sh            everything
#   SKIP_RL=1 ./reproduce.sh  skip the v1 PyTorch baselines (no torch needed)
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/check_sim.py
python3 scripts/train.py --tag balanced --beta 0.3 --generations 200
python3 scripts/train.py --tag accuracy --beta 0.0 --generations 200
if [ -n "${SKIP_RL:-}" ]; then
  python3 scripts/train_baselines.py --skip-rl
  python3 scripts/evaluate.py --part batched
else
  python3 scripts/train_baselines.py
  python3 scripts/evaluate.py --part batched
  python3 scripts/evaluate.py --part rl
fi
python3 scripts/benchmark_compute.py
python3 scripts/benchmark_detector.py
python3 scripts/summarize.py
