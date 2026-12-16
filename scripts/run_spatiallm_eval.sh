#!/bin/bash
# SpatialLM1.1 on the official SpatialLM-Testset (107 scenes), offline, on MPS; then the official eval.py.
# The sparse-conv kernel-orientation check is in scripts/run_spatiallm_flip.sh.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY
PY=envs/spatiallm/bin/python
T=data/spatiallm_testset
O=results/spatiallm
mkdir -p $O
$PY -W ignore bench/spatiallm_mps.py --pcd $T/pcd --out $O/pred 2>&1 | grep -v -E "attention mask|pad_token_id|Warning"
(cd third_party/SpatialLM && ../../$PY eval.py --metadata ../../$T/test.csv --gt_dir ../../$T/layout \
   --pred_dir ../../$O/pred --label_mapping ../../$T/benchmark_categories.tsv) > $O/eval_full.txt 2>&1
echo done
