#!/bin/bash
# Sanity check of the spconv shim's kernel orientation: re-run the first 30 SpatialLM-Testset scenes with a
# mirrored sparse-conv kernel. Both runs use greedy decoding, so the only difference is the kernel orientation:
# if the shim's orientation were wrong, the mirrored run would score clearly better than results/spatiallm/pred_greedy.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY
PY=envs/spatiallm/bin/python
T=data/spatiallm_testset
O=results/spatiallm
N=30
head -$((N + 1)) $T/test.csv > $O/test_subset$N.csv
SPCONV_SHIM_FLIP=1 $PY -W ignore bench/spatiallm_mps.py --pcd $T/pcd --out $O/pred_greedy_flip --limit $N --greedy 2>&1 \
  | grep -v -E "attention mask|pad_token_id|Warning"
for d in pred_greedy pred_greedy_flip; do
  (cd third_party/SpatialLM && ../../$PY eval.py --metadata ../../$O/test_subset$N.csv --gt_dir ../../$T/layout \
     --pred_dir ../../$O/$d --label_mapping ../../$T/benchmark_categories.tsv) > $O/eval_subset${N}_$d.txt 2>&1
done
echo done
