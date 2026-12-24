"""Photos of a home, room by room -> floor plan (JSON + SVG). Foreground, exits when done; nothing is installed or left running.

    envs/mapa/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/my_home --recognize offline

Input folder
    ar.json        {"photo.jpg": {"K": 3x3 in pixels of that photo, "cam2world": 4x4 in meters, OpenCV camera axes}, ...}
                   one AR session for the whole home; --up y when the session's world has y up (ARKit and ARCore do)
                   the key may also be "room folder/photo.jpg", which is needed when two rooms use the same photo names
    floors.json    optional: {"room folder": floor height in the same world}, from the AR session's floor plane
    <room>/*.jpg   8-12 photos per room, more in large rooms; one folder per room, in the order they were taken

--recognize claude    doors, windows and tall furniture by Claude Haiku 5.5: needs `ant auth login` or ANTHROPIC_API_KEY, sends the
                      photos to the Claude API, about US$0.02 per home (spending cap: CLAUDE_CAP_USD)
            offline   Grounding DINO on this machine (Apache-2.0), nothing leaves the computer
            none      outline only

As a library: HomeScan.add() for every photo as it arrives, close() when the user taps "next room", plan() at the end (it closes
what is still open; close the last room yourself when its floor height is known). Photos are reconstructed in groups while the
user is still shooting, so little is left to wait for after the last one. A room that fails does not stop the others: plan()
lists it under "missing_rooms" with the reason under "problems".
"""

import argparse
import json
import multiprocessing as mp
import os
import queue
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the outline step works on small matrices; more threads only get in each other's way
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from deploy.homeplan import home_plan  # noqa: E402
from deploy.plan_svg import plan_svg  # noqa: E402
from deploy.roomplan import room_plan  # noqa: E402

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
DETECT_W = 768  # long side of the photos for recognition


def upright(img, K, c2w):
    """Phones deliver the sensor image; when the phone is held upright the room lies on its side. Turn photo, K and pose."""
    K, M = np.array(K, float), np.array(c2w, float)
    for _ in range(3):
        up = M[:3, :3].T @ [0, 0, 1.0]
        if -up[1] >= abs(up[0]) - 1e-9:
            break
        w = img.width
        img = img.transpose(Image.Transpose.ROTATE_90)  # counter-clockwise: x' = y, y' = w - x
        K = np.array([[K[1, 1], 0, K[1, 2]], [0, K[0, 0], w - K[0, 2]], [0, 0, 1]])
        M[:3, :3] = np.stack([M[:3, 1], -M[:3, 0], M[:3, 2]], 1)
    return img, K, M


def alike(a, b):
    """Photos that can be reconstructed together: same orientation, shape and lens (autofocus changes the focal length a
    little), and both with or both without a gray border (recon.pad_to_native). Stricter than the check in recon.reconstruct."""
    from deploy.recon import NATIVE_F  # not at the top: the worker processes would load torch

    (fa, wa, ha), (fb, wb, hb) = ((p["K"][0, 0], p["K"][0, 2], p["K"][1, 2]) for p in (a, b))
    border = [f / (2 * w) >= 1.05 * NATIVE_F for f, w in ((fa, wa), (fb, wb))]
    return (wa > ha) == (wb > hb) and border[0] == border[1] and max(abs(np.log(fa / wa * wb / fb)), abs(np.log(ha / wa * wb / hb))) < 0.03


def together(photos, group, more):
    """group + those of `more` that are alike to every photo in it."""
    group = list(group)
    for k in more:
        if all(alike(photos[k], photos[m]) for m in group):
            group.append(k)
    return group


class HomeScan:
    def __init__(self, recognize="claude", group=4, model="claude-haiku-5-5", detector="IDEA-Research/grounding-dino-base", log=lambda *_: None, device=None):
        import torch

        from deploy.recon import load_model

        if recognize == "claude":
            from deploy.claude_vision import CAP_USD, spent

            if spent() > CAP_USD:
                raise SystemExit(f"--recognize claude: the spending cap of US${CAP_USD:g} (CLAUDE_CAP_USD) is used up")
        self.dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
        self.recognize, self.group, self.claude, self.log = recognize, group, model, log
        self.precision = "fp32" if self.dev.type == "cpu" else "bf16"
        self.model, self.norm = load_model("mapanything_apache", self.dev)
        self.det = None
        if recognize == "offline":
            from deploy.detector import Detector

            self.det = Detector(detector, self.dev, short=416)
        self.rooms, self.problems, self.unread, self.tmp = {}, {}, 0, tempfile.TemporaryDirectory()
        self.jobs = queue.Queue()
        self.net = ThreadPoolExecutor(16)
        self.cpu = ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"))
        threading.Thread(target=self._gpu, daemon=True).start()

    def _gpu(self):
        while (j := self.jobs.get()) is not None:
            f, fn, args = j
            try:
                f.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001
                f.set_exception(e)

    def _on_gpu(self, fn, *args):
        f = Future()
        self.jobs.put((f, fn, args))
        return f

    # ---- while the user is shooting
    def add(self, room, name, image, K, cam2world):
        """cam2world with z up, meters, OpenCV camera axes; image: PIL image or path, K for its pixels."""
        r = self.rooms.setdefault(room, dict(id=len(self.rooms), photos=[], groups=[], boxes=[], wait=[]))
        img = Image.open(image) if not isinstance(image, Image.Image) else image
        img, K, M = upright(img.convert("RGB"), K, cam2world)
        path = Path(self.tmp.name) / f"{r['id']:02d}_{len(r['photos']):03d}_{Path(name).stem}.png"
        img.save(path, compress_level=1)
        i = len(r["photos"])
        r["photos"].append(dict(name=path.name, path=str(path), K=K, M=M))
        small = img.resize((round(img.width * DETECT_W / max(img.size)), round(img.height * DETECT_W / max(img.size))), Image.LANCZOS)
        if self.recognize == "claude":
            r["boxes"].append(self.net.submit(self._ask, small, i, img.width / small.width))
        elif self.recognize == "offline":
            r["boxes"].append(self._on_gpu(self._detect, small, i, img.width / small.width))
        same = together(r["photos"], [i], r["wait"])[1:]
        r["wait"].append(i)
        if len(same) + 1 >= self.group:
            r["wait"] = [k for k in r["wait"] if k not in same and k != i]
            r["groups"].append(self._on_gpu(self._recon, [r["photos"][k] for k in same + [i]], same + [i]))

    def close(self, room, floor_z=None):
        """The user has left the room: the rest of its photos and then its outline."""
        r = self.rooms[room]
        while r["wait"]:  # a short group is filled up with photos that were already reconstructed (recon.photo_groups)
            k = together(r["photos"], r["wait"][:1], r["wait"][1:])
            r["wait"] = [i for i in r["wait"] if i not in k]
            old = together(r["photos"], k, [i for i in range(len(r["photos"]) - 1, -1, -1) if i not in k])[len(k):]
            g = sorted(old[:max(self.group - len(k), 0)]) + k
            r["groups"].append(self._on_gpu(self._recon, [r["photos"][i] for i in g], g, set(k)))
        r["floor"], r["closed"] = floor_z, len(r["photos"])
        r["done"] = self.net.submit(self._outline, room, list(r["photos"]), list(r["groups"]), list(r["boxes"]), floor_z)

    def plan(self):
        """Waits for everything -> the whole home."""
        out, self.problems = [], {}
        for name, r in self.rooms.items():
            if r.get("closed") != len(r["photos"]):  # the last room, or photos added to a room later on
                self.close(name, r.get("floor"))
        for name, r in self.rooms.items():
            try:
                o = r["done"].result()
            except Exception as e:  # noqa: BLE001
                self.problems[name] = f"failed: {e!r}"[:300]
                self.log(f"{name}: {self.problems[name]}, room left out")
                continue
            if len(o["polygon"]) >= 3:
                out.append(dict(name=name, polygon=o["polygon"], openings=o["openings"], partitions=o["partitions"], ceiling_height_m=o["ceiling_height_m"], ceiling_seen=o["ceiling_seen"], cameras=np.array(o["cams"])[:, :2, 3].tolist()))
            else:
                self.problems[name] = o["problem"]
                self.log(f"{name}: {o['problem']}, room left out")
        if not out:
            raise RuntimeError(f"no room could be measured: {self.problems}")
        H = home_plan(out)
        H["missing_rooms"], H["problems"], H["photos_not_recognized"] = [n for n in self.rooms if n not in {o["name"] for o in out}], dict(self.problems), self.unread
        return H

    def shutdown(self):
        while not self.jobs.empty():  # after an error: nobody waits for these any more
            try:
                self.jobs.get_nowait()[0].cancel()
            except (queue.Empty, TypeError):
                break
        self.jobs.put(None), self.net.shutdown(), self.cpu.shutdown(), self.tmp.cleanup()

    # ---- steps
    def _recon(self, photos, index, new=None):
        from deploy.recon import reconstruct

        t = time.time()
        views, *_ = reconstruct(self.model, self.norm, [p["path"] for p in photos], "mapanything_apache", self.dev, self.precision, True, [(p["K"], p["M"]) for p in photos])
        self.log(f"reconstructed {len(photos)} photos in {time.time() - t:.1f} s")
        return [(i, v) for i, v in zip(index, views) if new is None or i in new]

    def _detect(self, small, i, k):
        from deploy.detector import clean

        b = clean(self.det([small])[0], *small.size, {"door": 0.35, "window": 0.35, "tall_furniture": 0.35})
        return [dict(photo=i, kind=x["kind"], box=[v * k for v in x["box"]], left=x["box"][0] > 4, right=x["box"][2] < small.width - 4) for x in b]

    def _ask(self, small, i, k):
        from deploy.openings import detect_claude

        try:
            b, info = detect_claude([small], self.claude, "low", purpose="photos_to_plan")
        except Exception as e:  # noqa: BLE001
            b, info = [], {"failed": 1}
            self.log(f"photo {i}: not recognized ({e!r})")
        self.unread += info["failed"]
        return [dict(x, photo=i, box=[v * k for v in x["box"]]) for x in b]

    def _outline(self, room, photos, groups, boxes, floor_z):
        from deploy.recon import save_views

        got, error = {}, None
        for g in groups:
            try:
                got.update(g.result())
            except Exception as e:  # noqa: BLE001
                error = e
                self.log(f"{room}: some photos could not be reconstructed ({e!r})")
        if not got:
            raise error or RuntimeError("no photos")
        order = sorted(got)
        views, photos = [got[i] for i in order], [photos[i] for i in order]
        H, W = (max(v["pts"].shape[a] for v in views) for a in (0, 1))
        for v in views:  # landscape and upright photos in one array
            p = ((0, H - v["pts"].shape[0]), (0, W - v["pts"].shape[1]))
            v["pts"], v["rgb"] = np.pad(v["pts"], (*p, (0, 0))), np.pad(v["rgb"], (*p, (0, 0)))
            v["conf"], v["mask"] = np.pad(v["conf"], p), np.pad(v["mask"], p)
        with tempfile.NamedTemporaryFile(dir=self.tmp.name, suffix=".npz", delete=False) as f:
            npz = Path(f.name)
        save_views(npz, [p["path"] for p in photos], views, 20)
        ar = {p["name"]: {"K": p["K"].tolist(), "cam2world": p["M"].tolist()} for p in photos}
        boxes = [{**b, "photo": order.index(b["photo"])} for f in boxes for b in f.result() if b["photo"] in got]
        o = self.cpu.submit(room_plan, npz, ar, boxes, 2 * photos[0]["K"][0, 2], None, True, True, floor_z).result()
        npz.unlink()
        self.log(f"{room}: {o['area_m2']:.1f} m2, {len(o['polygon'])} walls, {len(o['openings'])} openings, {o['total_s']:.1f} s")
        return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recognize", choices=("claude", "offline", "none"), default="offline")
    ap.add_argument("--up", choices=("z", "y"), default="z")
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"), help="default: the best one this machine has")
    ap.add_argument("--pace", type=float, default=0, help="seconds between photos, to rehearse a live capture")
    ap.add_argument("--walk", type=float, default=0, help="seconds between rooms, same purpose")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.1f} s] {s}", flush=True)  # noqa: E731
    cams = json.loads((a.home / "ar.json").read_text())
    floors = json.loads((a.home / "floors.json").read_text()) if (a.home / "floors.json").exists() else {}
    Z = np.eye(4) if a.up == "z" else np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    todo, unknown = {}, []  # everything is checked before the models are loaded
    for d in sorted(p for p in a.home.iterdir() if p.is_dir()):
        todo[d.name] = []
        for f in sorted(x for x in d.iterdir() if x.suffix.lower() in IMAGES):
            c = cams.get(f"{d.name}/{f.name}", cams.get(f.name))
            unknown.append(f"{d.name}/{f.name}") if c is None else todo[d.name].append((f, c))
    if unknown:
        log(f"{len(unknown)} photos have no entry in ar.json and are ignored: {', '.join(unknown[:5])}{' ...' if len(unknown) > 5 else ''}")
    names = [f.name for v in todo.values() for f, _ in v if f"{f.parent.name}/{f.name}" not in cams]
    if len(set(names)) < len(names):
        raise SystemExit('the same photo name is used in two rooms: use "room folder/photo.jpg" as key in ar.json')
    if not names and not any(todo.values()):
        raise SystemExit("no photo in the room folders matches an entry of ar.json")
    empty = [n for n, v in todo.items() if not v and any(u.startswith(n + "/") for u in unknown)]
    S = HomeScan(a.recognize, a.group, log=log, device=a.device)
    try:
        log("models loaded")
        t1 = time.time()
        for room, photos in todo.items():
            if not photos:
                continue
            time.sleep(a.walk if S.rooms else 0)
            for f, c in photos:
                time.sleep(a.pace)
                S.add(room, f.name, f, c["K"], Z @ np.array(c["cam2world"], float))
            S.close(room, floors.get(room))
        t2 = time.time()
        H = S.plan()
        H["missing_rooms"] += empty
        H["problems"].update({n: "none of its photos is in ar.json" for n in empty})
        a.out.mkdir(parents=True, exist_ok=True)
        H["timing"] = dict(device=S.dev.type, photos=sum(len(r["photos"]) for r in S.rooms.values()), capture_s=round(t2 - t1, 1), wait_after_last_photo_s=round(time.time() - t2, 1))
        (a.out / "plan.json").write_text(json.dumps(H, indent=1, default=float))
        labels = {n: re.sub(r"^\d+_", "", n).replace("_", " ").capitalize() for n in S.rooms}
        (a.out / "plan.svg").write_text(plan_svg(H, names=labels))
        log(f"{len(H['rooms'])} rooms, {H['net_area_m2']:.1f} m2; {time.time() - t1:.1f} s in all, {time.time() - t2:.1f} s after the last photo -> {a.out}")
        if any(r["check_size"] for r in H["rooms"]):
            log("size uncertain, the ceiling is in no photo (hold the phone upright, or check with a tape): " + ", ".join(r["name"] for r in H["rooms"] if r["check_size"]))
        if H["missing_rooms"]:
            log("not in the plan, enter their size by hand: " + "; ".join(f"{n} ({H['problems'].get(n, 'unknown')})" for n in H["missing_rooms"]))
    finally:
        S.shutdown()


if __name__ == "__main__":
    main()
