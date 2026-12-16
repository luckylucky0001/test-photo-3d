#!/bin/bash
# "Does it fit?" reliability: SpatialLM decoding variants on SpatialLM-Testset, scored against the human layouts.
#   sample  = official decoding (temperature 0.6, seed 0)  -> results/spatiallm/pred       (from run_spatiallm_eval.sh)
#   greedy  = deterministic decoding                        -> results/spatiallm/pred_greedy (all 107 scenes)
#   vote5   = majority vote of 5 sampled runs (seeds 0-4)   -> first 50 scenes
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
PY=envs/spatiallm/bin/python
T=data/spatiallm_testset
O=results/spatiallm
F="attention mask|pad_token_id|Warning|generation flags"
$PY -W ignore bench/spatiallm_mps.py --pcd $T/pcd --out $O/pred_greedy --greedy 2>&1 | grep -v -E "$F"
(cd third_party/SpatialLM && ../../$PY eval.py --metadata ../../$T/test.csv --gt_dir ../../$T/layout \
   --pred_dir ../../$O/pred_greedy --label_mapping ../../$T/benchmark_categories.tsv) > $O/eval_full_greedy.txt 2>&1
for s in 1 2 3 4; do
  $PY -W ignore bench/spatiallm_mps.py --pcd $T/pcd --out $O/pred_seed$s --seed $s --limit 50 2>&1 | grep -v -E "$F"
done
$PY -W ignore scripts/eval_fit.py --out results/fit_eval/full \
  --variant sample=$O/pred --variant greedy=$O/pred_greedy
$PY -W ignore scripts/eval_fit.py --out results/fit_eval/vote50 \
  --variant sample=$O/pred --variant greedy=$O/pred_greedy \
  --variant vote5=$O/pred+$O/pred_seed1+$O/pred_seed2+$O/pred_seed3+$O/pred_seed4
# point-cloud occupancy as a second opinion (parameters picked on scenes 0-29, scored on the other 77)
$PY -W ignore scripts/eval_fit_occupancy.py --pred $O/pred_greedy --out results/fit_eval/occupancy
echo done
