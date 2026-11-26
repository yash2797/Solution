#!/usr/bin/env python3
"""Make shuffled test videos with an answer key.

usage: make_test.py OUTDIR KIND N
kinds: balls (noisy bouncing blobs on texture), static (almost-still scene, tiny
motion + noise), cuts (3 different scenes back to back), mandel (zoom), fade
"""
import json, os, random, sys
import numpy as np
from PIL import Image

def scene_balls(n, w=160, h=120, seed=0, noise=2.0):
    r = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = (90 + 40 * np.sin(xx / 17.0 + yy / 23.0))[..., None] * np.array([1, .9, .8])
    pos = r.rand(4, 2) * [w, h]; vel = (r.rand(4, 2) - .5) * 6
    cols = r.rand(4, 3) * 200 + 40
    for _ in range(n):
        img = bg.copy()
        for p, c in zip(pos, cols):
            m = ((xx - p[0]) ** 2 + (yy - p[1]) ** 2) < 12 ** 2
            img[m] = c
        pos += vel
        for k in range(4):
            for a, lim in ((0, w), (1, h)):
                if pos[k, a] < 0 or pos[k, a] > lim: vel[k, a] *= -1
        yield np.clip(img + r.randn(*img.shape) * noise, 0, 255).astype(np.uint8)

def scene_static(n, w=160, h=120, seed=1, noise=2.0):
    r = np.random.RandomState(seed)
    base = r.rand(h, w, 3) * 120 + 60
    for i in range(n):
        img = base.copy()
        x = int(5 + 0.45 * i)
        y = int(10 + 0.33 * i)
        img[y:y + 12, x:x + 12] = (255, 40, 40)
        yield np.clip(img + r.randn(*img.shape) * noise, 0, 255).astype(np.uint8)

def scene_mandel(n, w=160, h=120, seed=2, noise=0.0):
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        s = 3.0 * (0.985 ** i)
        c = (-0.745 + (xx - w / 2) / w * s) + 1j * (0.113 + (yy - h / 2) / w * s)
        z = np.zeros_like(c); it = np.zeros(c.shape)
        for k in range(60):
            z = z * z + c; m = (abs(z) < 2) & (it == k); it[m] = 0
            it[abs(z) < 2] += 1
        v = (it / 60.0)
        yield np.stack([v * 255, (v ** .5) * 200, 255 * (1 - v)], -1).astype(np.uint8)

def scene_fade(n, w=160, h=120, seed=3, noise=1.0):
    r = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([128 + 100 * np.sin(xx / 20.), 128 + 100 * np.cos(yy / 15.), 128 + 0 * xx], -1)
    for i in range(n):
        g = min(1, i / (n * .25)) * min(1, (n - i) / (n * .25))
        shift = i * 0.7
        img = np.roll(base, int(shift), axis=1) * g
        yield np.clip(img + r.randn(*img.shape) * noise, 0, 255).astype(np.uint8)

def main():
    out, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    if kind == "cuts":
        frames = []
        for g, s in ((scene_balls, 5), (scene_static, 6), (scene_balls, 7)):
            frames += list(g(n // 3, seed=s))
    else:
        g = dict(balls=scene_balls, static=scene_static, mandel=scene_mandel, fade=scene_fade)[kind]
        frames = list(g(n))
    names = ["%08x.png" % random.getrandbits(32) for _ in frames]
    order = list(range(len(frames))); random.shuffle(order)
    key = [None] * len(frames)
    for rank, idx in enumerate(order):
        Image.fromarray(frames[idx]).save(os.path.join(out, names[rank] ))
        key[idx] = names[rank]
    json.dump(key, open(out + ".key.json", "w"))

main()
