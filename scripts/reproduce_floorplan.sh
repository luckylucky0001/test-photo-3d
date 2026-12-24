#!/bin/bash
# Every step behind docs/FLOORPLAN.md, results of the fourth held-out set. Takes hours (rendering). Runs in the foreground, installs only into this folder.
# Before: scripts/setup_floorplan.sh, and Swiss Dwellings v3.0.0 (https://doi.org/10.5281/zenodo.7788422) unpacked to data/swiss_dwellings/swiss-dwellings-v3.0.0/
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1

for e in "plan 3.12" "detect 3.12" "blender 3.13"; do set -- $e; [ -x envs/$1/bin/python ] || .tools/bin/uv venv --python "$2" "envs/$1"; .tools/bin/uv pip install --python "envs/$1/bin/python" -r "requirements/$1.lock.txt"; done
python3 scripts/sim_assets.py                                                # furniture and textures (CC0, about 100 MB)
envs/plan/bin/python -I scripts/sim_plans.py                                 # pick layouts: development homes and first held-out set
envs/plan/bin/python -I scripts/sim_plans.py --final                         # second held-out set
envs/plan/bin/python -I scripts/sim_plans.py --check                         # third held-out set
envs/plan/bin/python -I scripts/sim_plans.py --fresh                         # fourth held-out set
envs/blender/bin/python scripts/sim_render.py --small-upright 6              # render the photos (development homes and set 1 were rendered without --small-upright)
mkdir -p outputs/plan
envs/plan/bin/python scripts/sim_jobs.py outputs/plan/jobs_sim.json
envs/mapa/bin/python scripts/recon_batch.py --chunk 4 --jobs outputs/plan/jobs_sim.json   # reconstruct in groups of four, as the live program does
envs/detect/bin/python scripts/detect_local.py --split fresh                 # doors and windows, offline
envs/plan/bin/python scripts/eval_homeplan.py --split fresh --detector gdino_s416 --out results/floorplan/fresh_homes_offline.json   # score whole homes; replaces the committed result, compare with git diff
envs/plan/bin/python scripts/eval_rooms.py --split fresh --detector gdino_s416 --out results/floorplan/fresh_rooms_offline.json      # score single rooms
envs/plan/bin/python scripts/make_floorplan_figures.py                       # figures: the homes of the fourth set from this run, the others from the committed results/floorplan
