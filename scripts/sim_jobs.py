"""List the reconstruction jobs of all rendered homes for scripts/recon_batch.py: one job per room and input kind."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
tags = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ar"]
jobs = []
for h in sorted((R / "data/sim/homes").iterdir()):
    if not (h / "scene.json").exists():
        continue
    for r in sorted(p for p in h.iterdir() if p.is_dir()):
        for t in tags:
            cam = {"ar": h / "ar.json", "ar_true": h / "ar_true.json", "photos": None}[t]
            jobs.append(dict(images=str(r), out=str(R / "outputs/plan/sim" / h.name / r.name / t), views=32, cameras=str(cam) if cam else None))
Path(sys.argv[1]).write_text(json.dumps(jobs))
print(len(jobs), "jobs")
