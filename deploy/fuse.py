"""Make the photos of a room agree, using the phone's own intrinsics and AR poses.

MapAnything-Apache estimates the viewing rays itself. On ordinary phone lenses (about 67 deg) its rays came out much too
wide even when the true intrinsics were given, which bends the room. So only the depth is taken from the model:

  1. every pixel is put on its true ray (AR intrinsics + AR pose) at the predicted z-depth
  2. one scale per photo (and a small pose correction) is solved so that overlapping photos agree: point-to-plane
     distances between neighbouring photos, linear least squares, robust weights, a few rounds

Works for the depth of any model. CPU, well under a second per room.
"""

import numpy as np
from scipy.spatial import cKDTree


def _grid(npz, ar, step):
    """Per photo: rays (camera frame, z = 1), depth, world normal data on a pixel grid."""
    d = np.load(npz)
    pts, keep, c2w = d["pts"], d["keep"], d["cam2world"]
    V, H, W = pts.shape[:3]
    out = []
    for v in range(V):
        A, K = np.asarray(ar[str(d["names"][v])]["cam2world"], float), d["K_true"][v]
        z = ((pts[v].astype(np.float64) - c2w[v][:3, 3]) @ c2w[v][:3, 2])
        yy, xx = np.mgrid[0:H, 0:W]
        r = np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0], (yy + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
        p = r * z[..., None]
        k = 3
        gx, gy = np.zeros_like(p), np.zeros_like(p)
        gx[:, k:-k] = p[:, 2 * k:] - p[:, :-2 * k]
        gy[k:-k] = p[2 * k:] - p[:-2 * k]
        n = np.cross(gy, gx)
        ln = np.linalg.norm(n, axis=-1)
        jump = np.maximum(np.linalg.norm(gx, axis=-1), np.linalg.norm(gy, axis=-1))
        ok = keep[v] & (ln > 1e-12) & (z > 0.05) & (jump < 0.12 * np.maximum(z, 0.3))
        n /= np.maximum(ln, 1e-12)[..., None]
        n *= -np.sign((n * r).sum(-1, keepdims=True))  # towards the camera
        m = np.zeros_like(ok)
        m[step // 2::step, step // 2::step] = True
        m &= ok
        out.append((r[m], z[m], n[m], A, d["rgb"][v][m]))
    return out


def _solve(P, NN, R, cams, pairs, s, sig_s, sig_t, sig_r, tau):
    """One Gauss-Newton step on per-photo log-scale, translation and rotation."""
    V = len(P)
    nv = 7
    H = np.zeros((V * nv, V * nv))
    g = np.zeros(V * nv)
    err = []
    for i, j, ia, jb in pairs:
        a, b, n = P[i][ia], P[j][jb], NN[j][jb]
        e = ((a - b) * n).sum(1)
        w = 1 / (1 + (e / tau) ** 2) ** 2 / max(len(e), 1) * min(len(e), 800)
        err.append(np.abs(e))
        ra, rb = a - cams[i], b - cams[j]
        Ja = np.c_[(ra * n).sum(1), n, np.cross(ra, n)]
        Jb = -np.c_[(rb * n).sum(1), n, np.cross(rb, n)]
        A, B = slice(i * nv, i * nv + nv), slice(j * nv, j * nv + nv)
        H[A, A] += (Ja * w[:, None]).T @ Ja
        H[B, B] += (Jb * w[:, None]).T @ Jb
        c = (Ja * w[:, None]).T @ Jb
        H[A, B] += c
        H[B, A] += c.T
        g[A] -= Ja.T @ (w * e)
        g[B] -= Jb.T @ (w * e)
    # priors: scales stay near their common value, poses near the AR poses
    sc = 0.02**2  # typical residual (2 cm) squared, turns the priors into the same units
    pr = np.tile(np.r_[0, [sc / sig_t**2] * 3, [sc / sig_r**2] * 3], V) * 200
    H[np.diag_indices_from(H)] += pr + 1e-9
    k = sc / sig_s**2 * 200
    idx = np.arange(V) * nv
    ls = np.log(s)
    H[np.ix_(idx, idx)] += k * (np.eye(V) - 1.0 / V)
    g[idx] -= k * (ls - ls.mean())
    return H, g, pr, float(np.median(np.concatenate(err))) if err else np.nan


def global_scale(npz, ar, G, lo=None, hi=None, n=500, seed=0, floor_z=None):
    """Common depth scale at which photos taken from different places agree: points of photo i, projected into photo j,
    must land on photo j's own depth. Pairs count in proportion to their parallax, because only parallax carries scale."""
    d = np.load(npz)
    pts, keep, c2w = d["pts"], d["keep"], d["cam2world"]
    V, H, W = pts.shape[:3]
    if lo is None:  # the model's depth is right to a few percent when it saw the photo at its native field of view
        native = abs(np.log(np.median(d["K"][:, 0, 0] / d["K_true"][:, 0, 0]))) < 0.06
        lo, hi = (0.90, 1.12) if native else (0.75, 2.0)
    rng = np.random.default_rng(seed)
    Z = np.stack([np.where(keep[v], (pts[v] - c2w[v][:3, 3]) @ c2w[v][:3, 2], np.nan) for v in range(V)]).astype(np.float32)
    grid = np.exp(np.arange(np.log(lo), np.log(hi), 0.015))
    score, weight = np.zeros(len(grid)), np.zeros(len(grid))
    for i in range(V):
        r, z, _, Ai, _ = G[i]
        q = rng.permutation(len(z))[:n]
        if not len(q):
            continue
        ray = r[q] @ Ai[:3, :3].T
        for j in range(V):
            Aj = G[j][3]
            base = np.linalg.norm(Ai[:3, 3] - Aj[:3, 3])
            if i == j or base < 0.25:
                continue
            K = d["K_true"][j]
            X = Ai[:3, 3] + ray[None] * (z[q][None] * grid[:, None])[..., None]
            Y = (X - Aj[:3, 3]) @ Aj[:3, :3]
            zz = Y[..., 2]
            with np.errstate(all="ignore"):
                u = Y[..., 0] / zz * K[0, 0] + K[0, 2]
                v = Y[..., 1] / zz * K[1, 1] + K[1, 2]
            ok = (zz > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            zj = np.full(zz.shape, np.nan)
            zj[ok] = Z[j][v[ok].astype(int), u[ok].astype(int)]
            zj *= grid[:, None]
            ok &= np.isfinite(zj)
            rel = np.where(ok, (zj - zz) / zz, 9.0)
            par = min(base / np.median(z[q]), 1.0)
            # agreement counts, seeing through (own depth clearly behind the point) and hidden points do not count much
            score += par * (np.exp(-0.5 * (rel / 0.03) ** 2) * ok).sum(1)
            weight += par * (ok & (np.abs(rel) < 0.35)).sum(1)
    f = score / np.maximum(weight, 0.15 * weight.max() + 1e-9)
    if floor_z is not None:  # upward-facing pixels that land on the known floor; table tops would need an absurd scale
        g = np.zeros(len(grid))
        for r, z, nn, A, _ in G:
            d = (r @ A[:3, :3].T)[:, 2] * z
            m = ((nn @ A[:3, :3].T)[:, 2] > 0.93) & (d < -0.3)
            if m.sum() > 100:
                q = d[m][rng.permutation(int(m.sum()))[:2000]]
                h = A[2, 3] - floor_z
                e = (grid[:, None] * -q[None] - h) / h
                g += np.exp(-0.5 * (e / 0.015) ** 2).mean(1) - 0.5 * (e > 0.06).mean(1)
        near = np.abs(np.log(grid) - np.log(grid[int(np.argmax(f))])) < 0.12
        if g[near].max() > 0.4:
            f = np.where(near, g, -1.0)
    if f.max() < 1e-6:  # all photos from one spot and no floor in sight: nothing to compare, keep the model's own scale
        return 1.0, grid, f
    return float(grid[int(np.argmax(f))]), grid, f


def fuse(npz, ar, step=2, rounds=8, sig_s=0.08, sig_t=0.01, sig_r=0.004, seed=0, info=False, floor_z=None):
    """floor_z: height of the floor in the AR frame (ARKit and ARCore detect the floor plane), fixes the scale of every
    photo that shows some floor.
    -> points, normals (towards the camera), camera centres, photo index, colours, poses; with info also the per-photo depth scales
    and {"error": median distance between photos per round, "drop": how far the common scale moved from its start}. Photos taken
    from nearly one spot without floor in view hold no scale: they shrink together and "drop" falls below about 0.6."""
    G = _grid(npz, ar, step)
    V = len(G)
    A = [g[3].copy() for g in G]
    g0 = global_scale(npz, ar, G, floor_z=floor_z)[0]
    s = np.full(V, g0)
    rng = np.random.default_rng(seed)
    sub = [rng.permutation(len(g[1]))[:1500] for g in G]
    dt = np.zeros((V, 3))
    log = []
    for it in range(rounds):
        P, NN, C = [], [], []
        for v, (r, z, n, _, _) in enumerate(G):
            q = sub[v]
            P.append((r[q] * (z[q] * s[v])[:, None]) @ A[v][:3, :3].T + A[v][:3, 3])
            NN.append(n[q] @ A[v][:3, :3].T)
            C.append(A[v][:3, 3])
        reach = max(0.5 * 0.65**it, 0.10)
        T = [cKDTree(p) if len(p) else None for p in P]
        pairs = []
        for i in range(V):
            for j in range(V):
                if i == j or not len(P[i]) or not len(P[j]):
                    continue
                dd, nn = T[j].query(P[i], distance_upper_bound=reach)
                ok = np.isfinite(dd)
                ok[ok] &= (NN[i][ok] * NN[j][nn[ok]]).sum(1) > 0.85
                if ok.sum() > 40:
                    pairs.append((i, j, np.flatnonzero(ok), nn[ok]))
        if not pairs:
            break
        H, g, pr, e = _solve(P, NN, None, C, pairs, s, sig_s, sig_t, sig_r, max(reach / 3, 0.03))
        if floor_z is not None:
            for v in range(V):
                m = (NN[v][:, 2] > 0.93) & (np.abs(P[v][:, 2] - floor_z) < max(0.25 * 0.7**it, 0.06))
                if m.sum() < 30:
                    continue
                ra = P[v][m] - C[v]
                nz = np.tile([0, 0, 1.0], (len(ra), 1))
                J, r0 = np.c_[ra[:, 2], nz, np.cross(ra, nz)], P[v][m][:, 2] - floor_z
                w = 1 / (1 + (r0 / 0.05) ** 2) ** 2 / len(ra) * min(len(ra), 800) * 2
                q = slice(7 * v, 7 * v + 7)
                H[q, q] += (J * w[:, None]).T @ J
                g[q] -= J.T @ (w * r0)
        # shifts are held near the AR pose in total, turns only per round (holding them in total changed nothing on 25 homes)
        g -= pr * np.concatenate([np.r_[0, dt[v], 0, 0, 0] for v in range(V)])
        x = np.linalg.solve(H, g).reshape(V, 7)
        s *= np.exp(np.clip(x[:, 0], -0.3, 0.3))
        for v in range(V):
            t, w = x[v, 1:4], x[v, 4:7]
            A[v][:3, 3] += t
            dt[v] += t
            W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
            U, _, Vt = np.linalg.svd((np.eye(3) + W) @ A[v][:3, :3])
            A[v][:3, :3] = U @ Vt
        log.append(e)
    X, N, I, col = [], [], [], []
    for v, (r, z, n, _, rgb) in enumerate(G):
        X.append((r * (z * s[v])[:, None]) @ A[v][:3, :3].T + A[v][:3, 3])
        N.append(n @ A[v][:3, :3].T)
        I.append(np.full(len(z), v))
        col.append(rgb)
    res = (np.concatenate(X), np.concatenate(N), np.stack([a[:3, 3] for a in A]), np.concatenate(I), np.concatenate(col), np.stack(A))
    return (*res, s, {"error": log, "drop": float(np.exp(np.log(s).mean()) / g0)}) if info else res
