#!/bin/bash
# End-to-end showcase on ETH3D "office" (a real room, CC BY-NC-SA 4.0, may be shown with attribution):
# 12 of its 26 photos -> MapAnything-Apache point cloud -> SpatialLM layout -> desk fit check.  Used for the article.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
O=results/showcase_eth3d_office
envs/mapa/bin/python -W ignore deploy/recon.py --images data/mapa_bench/eth3d/office/images --out $O/recon \
  --model mapanything_apache --max-views 12 --precision fp32 || echo "FAILED recon"
for dec in greedy sample; do
  envs/spatiallm/bin/python -W ignore deploy/layout.py --points $O/recon/points.ply --cameras $O/recon/cameras.json \
    --out $O/layout_$dec --decode $dec --fit 1.2x0.6x0.75 || echo "FAILED layout $dec"
done
# smoke test of the optional local API: start in the foreground process group, call it, stop it
envs/mapa/bin/python -W ignore deploy/serve.py --port 8765 > $O/serve.log 2>&1 &
SRV=$!
for _ in $(seq 1 90); do curl -s --noproxy '*' http://127.0.0.1:8765/health > /dev/null && break; sleep 2; done
curl -s --noproxy '*' http://127.0.0.1:8765/health > $O/serve_health.json
IMGS=$(ls data/mapa_bench/eth3d/office/images | awk 'NR%5==1' | head -4)
ARGS=(); for f in $IMGS; do ARGS+=(-F "images=@data/mapa_bench/eth3d/office/images/$f"); done
curl -s --noproxy '*' -o $O/serve_reconstruction.zip -w "%{http_code} %{time_total}s\n" "${ARGS[@]}" \
  http://127.0.0.1:8765/reconstruct > $O/serve_call.txt
kill $SRV; wait $SRV 2>/dev/null
unzip -l $O/serve_reconstruction.zip >> $O/serve_call.txt 2>&1
echo done
