#!/usr/bin/env python3
"""Put shuffled video frames back in order.

Idea: consecutive frames look alike, so the original order is (close to) the
shortest path through the frames when "distance" is how different two frames
look. We
  1. decode every frame and shrink it to a small multi-scale signature,
  2. build the full frame-to-frame distance matrix,
  3. solve an open travelling-salesman path (greedy edges + 2-opt + Or-opt),
  4. pick which end of the path is the start from weak "arrow of time" cues.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

FINE = 32      # fine signature: FINE x FINE pixels, RGB
COARSE = 8     # coarse signature: COARSE x COARSE pixels, RGB
TIME_LIMIT = 60.0


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def _signature(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    # cheap integer pre-reduction for big frames, then a proper box filter
    f = max(1, min(w, h) // (FINE * 2))
    if f > 1:
        im = im.reduce(f)
    fine = np.asarray(im.resize((FINE, FINE), Image.BOX), dtype=np.float32)
    coarse = np.asarray(im.resize((COARSE, COARSE), Image.BOX), dtype=np.float32)
    return fine.ravel(), coarse.ravel()


def load(paths):
    workers = max(1, min(os.cpu_count() or 1, 8))
    if len(paths) < 8 or workers == 1:
        out = [_signature(p) for p in paths]
    else:
        with Pool(workers) as pool:
            out = pool.map(_signature, paths, chunksize=8)
    fine = np.stack([o[0] for o in out])
    coarse = np.stack([o[1] for o in out])
    return fine, coarse


def sqdist(x):
    # float64 while it is cheap; float32 for big videos to keep memory sane
    x = x.astype(np.float64 if x.shape[0] <= 2500 else np.float32)
    n2 = (x * x).sum(1)
    d = x @ x.T
    d *= -2.0
    d += n2[:, None]
    d += n2[None, :]
    np.maximum(d, 0, out=d)
    np.fill_diagonal(d, 0)
    return d


def distance_matrix(fine, coarse):
    # mix of fine detail (tells apart near-identical frames) and coarse layout
    # (robust to noise / small shifts). sqrt of the squared distances.
    d = sqdist(fine)
    d /= fine.shape[1]
    np.sqrt(d, out=d)
    dc = sqdist(coarse)
    dc /= coarse.shape[1]
    np.sqrt(dc, out=dc)
    d += dc
    return d


# --------------------------------------------------------------------------
# Open-path TSP
# --------------------------------------------------------------------------
def greedy_path(D, k=12):
    n = len(D)
    if n <= 2:
        return list(range(n))
    k = min(k, n - 1)
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    nn = np.argpartition(Dm, k, axis=1)[:, :k]
    del Dm
    ii = np.repeat(np.arange(n), k)
    jj = nn.ravel()
    m = ii < jj
    a = np.minimum(ii, jj)
    b = np.maximum(ii, jj)
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    order = np.argsort(D[pairs[:, 0], pairs[:, 1]], kind="stable")
    deg = np.zeros(n, dtype=np.int8)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj = [[] for _ in range(n)]
    for e in order:
        u, v = int(pairs[e, 0]), int(pairs[e, 1])
        if deg[u] >= 2 or deg[v] >= 2:
            continue
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        parent[ru] = rv
        deg[u] += 1
        deg[v] += 1
        adj[u].append(v)
        adj[v].append(u)

    # collect fragments as ordered lists
    seen = np.zeros(n, dtype=bool)
    frags = []
    for s in range(n):
        if seen[s] or deg[s] == 2:
            continue
        frag, prev, cur = [], -1, s
        while True:
            seen[cur] = True
            frag.append(cur)
            nxt = [x for x in adj[cur] if x != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
        frags.append(frag)

    # chain fragments: from the current tail jump to the nearest free fragment end
    ends = np.array([[f[0], f[-1]] for f in frags])
    used = np.zeros(len(frags), dtype=bool)
    # start from the fragment end that is farthest from everything else (a likely extremity)
    first = int(np.argmax([D[f[0]].mean() for f in frags]))
    path = list(frags[first])
    used[first] = True
    while not used.all():
        tail = path[-1]
        cand = np.where(~used)[0]
        dd = np.minimum(D[tail, ends[cand, 0]], D[tail, ends[cand, 1]])
        c = cand[int(np.argmin(dd))]
        f = frags[c]
        if D[tail, f[0]] <= D[tail, f[-1]]:
            path.extend(f)
        else:
            path.extend(reversed(f))
        used[c] = True
    return path


def tour_len(D, t):
    return D[t, np.roll(t, -1)].sum()


def two_opt_pass(D, t):
    """One best-improvement sweep of 2-opt. Returns True if anything changed."""
    N = len(t)
    improved = False
    for i in range(N - 2):
        a, b = t[i], t[i + 1]
        js = np.arange(i + 2, N if i > 0 else N - 1)
        if len(js) == 0:
            continue
        c = t[js]
        d = t[(js + 1) % N]
        delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
        k = int(np.argmin(delta))
        if delta[k] < -1e-9:
            j = js[k]
            t[i + 1:j + 1] = t[i + 1:j + 1][::-1].copy()
            improved = True
    return improved


def or_opt_pass(D, t, maxlen=3):
    """Move short segments (optionally reversed) to their best position."""
    N = len(t)
    improved = False
    for L in range(1, maxlen + 1):
        i = 0
        while i < N:
            if N < L + 3:
                break
            idx = (np.arange(i, i + L)) % N
            seg = t[idx]
            p = t[(i - 1) % N]
            q = t[(i + L) % N]
            rem = D[p, seg[0]] + D[seg[-1], q] - D[p, q]
            # remaining tour as array, positions j -> edge (r[j], r[j+1])
            mask = np.ones(N, dtype=bool)
            mask[idx] = False
            r = t[mask]
            r2 = np.roll(r, -1)
            base = D[r, r2]
            fwd = D[r, seg[0]] + D[seg[-1], r2] - base
            rev = D[r, seg[-1]] + D[seg[0], r2] - base
            kf, kr = int(np.argmin(fwd)), int(np.argmin(rev))
            best, rv, k = (fwd[kf], False, kf) if fwd[kf] <= rev[kr] else (rev[kr], True, kr)
            if best - rem < -1e-9:
                s = seg[::-1] if rv else seg
                t[:] = np.concatenate([r[:k + 1], s, r[k + 1:]])
                improved = True
            i += 1
    return improved


def solve_path(D, deadline):
    n = len(D)
    if n <= 3:
        return list(range(n))
    # open path -> closed tour by adding a dummy node at distance 0 from all
    N = n + 1
    DD = np.zeros((N, N), dtype=D.dtype)
    DD[:n, :n] = D
    g = greedy_path(D)
    t = np.array(g + [n], dtype=np.int64)
    best = tour_len(DD, t)
    while time.time() < deadline:
        c1 = two_opt_pass(DD, t)
        c2 = or_opt_pass(DD, t)
        if not (c1 or c2):
            break
    # rotate so the dummy is last, drop it
    pos = int(np.where(t == n)[0][0])
    t = np.roll(t, -pos - 1)
    return [int(x) for x in t[:n]]


# --------------------------------------------------------------------------
# Direction
# --------------------------------------------------------------------------
def orientation_score(order, fine):
    """>0 means the given order looks like forward time. Weak cues only."""
    n = len(order)
    if n < 6:
        return 0.0
    score = 0.0
    lum = fine.reshape(len(fine), -1).mean(1)
    k = max(1, n // 20)
    # fade-in from black is more common at the start than fade-out is... only
    # use it when the contrast between the ends is large
    a, b = lum[order[:k]].mean(), lum[order[-k:]].mean()
    if abs(a - b) > 25:
        score += 1.0 if a < b else -1.0
    return score


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "/frames"
    names = sorted(x for x in os.listdir(d) if x.lower().endswith(".png"))
    if not names:
        return
    start = time.time()
    if len(names) == 1:
        print(names[0])
        return
    fine, coarse = load([os.path.join(d, x) for x in names])
    D = distance_matrix(fine, coarse)
    order = solve_path(D, start + TIME_LIMIT)
    if orientation_score(order, fine) < 0:
        order.reverse()
    sys.stdout.write("".join(names[i] + "\n" for i in order))


if __name__ == "__main__":
    main()
