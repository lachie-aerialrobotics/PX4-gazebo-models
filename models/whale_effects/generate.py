#!/usr/bin/env python3
"""Regenerates this model's white-water and blow assets (needs px4-mpc's whale_mesh.py and the
blue_whale mesh):
- meshes/foam.obj: a flat quad around a whale_length = 9 m whale (origin = whale origin, x forward);
- materials/textures/foam_<level>_<phase>.png: foam at levels 1..FOAM_LEVELS, each in FOAM_PHASES
  "boil" phases;
- meshes/puff.obj + materials/textures/puff_<level>.png: one spray puff of a blow (crossed quads,
  radius 1 m) at levels 0..PUFF_LEVELS-1 (denser to sparser as it ages; px4-mpc's gz_whales
  scales it up per level).

Gazebo uses texture alpha as a cutout, not a blend, and can't change a visual's transparency at
runtime, so fades are swaps between nested dither levels: a noise field thresholded against a
density, so each level up only adds speckles (foam builds up / dissolves instead of popping). The
boil phases use noise fields that rotate into each other (consecutive phases share most speckles).
The foam density is high where the back breaks the surface (the exposed back of a whale at
cruising depth) and falls off outwards, plus a wake (the slick of the "fluke print" and faint
Kelvin arms) behind the tail.
Usage: generate.py [path/to/blue_whale.glb]
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, zoom
from scipy.special import betainc
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
GLB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'blue_whale', 'meshes', 'blue_whale.glb')
sys.path.insert(0, os.path.expanduser('~/px4_ws/src/px4-mpc/px4_mpc'))
from px4_mpc.whale_mesh import WhaleMesh  # noqa: E402

L = 9.0
FOAM_LEVELS, FOAM_PHASES = 7, 3   # keep in step with px4-mpc's whale_effects.py
PUFF_LEVELS = 4
X0, X1, Y0, Y1 = -0.5 * L - 7.5, 0.5 * L + 1.5, -4.5, 4.5  # quad: wake behind, a little ahead
RES = (X1 - X0) / 1024
W, H = 1024, int(round((Y1 - Y0) / RES))

mesh = WhaleMesh(GLB, L, 17)
# where the back breaks the surface at cruising depth (whale_sim cruise_depth 0.65 m at scale 1)
x0, y0, grid = mesh.footprint(mesh.level(0.0), 0, 0, -0.65, 0, 0, 1.0, RES)
full = mesh.footprint(mesh.level(0.0), 0, 0, 0, 0, 0, 1.0, RES, depth=50.0)
sil = np.zeros((H, W), bool)  # image rows: y from Y1 (top) down to Y0
ii, jj = np.nonzero(grid)
cx = x0 + (jj + 0.5) * RES
cy = y0 + (ii + 0.5) * RES
col = np.clip(((cx - X0) / RES).astype(int), 0, W - 1)
row = np.clip(((Y1 - cy) / RES).astype(int), 0, H - 1)
sil[row, col] = True
dist = distance_transform_edt(~sil) * RES  # m outside the exposed back
tail_x = full[0]  # tail tip (x of the full outline's back end)

X, Y = np.meshgrid(X0 + (np.arange(W) + 0.5) * RES, Y1 - (np.arange(H) + 0.5) * RES)
behind = np.maximum(tail_x - X, 0.0)

rng = np.random.default_rng(11)


def noise(cells):
    n = rng.random((max(2, H * cells // W), cells))
    return np.clip(zoom(n, (H / n.shape[0], W / n.shape[1]), order=3), 0, 1)




def uniform(field):
    """Rank-normalise to uniform 0..1, so a density means the same coverage in every phase."""
    return (rankdata(field.ravel()) / field.size).reshape(field.shape)


def clump_field():
    return 0.5 * noise(256) + 0.3 * noise(96) + 0.2 * noise(32)  # foam clumps, ~5-30 cm


# boil phases: c(theta) = a cos(theta) + b sin(theta) stays the same kind of field while
# consecutive phases share most of their speckles (correlation cos(0.7) = 0.76)
fa, fb = clump_field() - 0.5, clump_field() - 0.5
phases = [uniform(fa * np.cos(0.7 * p) + fb * np.sin(0.7 * p)) for p in range(FOAM_PHASES)]


def foam_density(ring, ring_m, wake):
    d = ring * np.exp(-dist / ring_m) * (0.6 + 0.4 * noise(12))
    ramp = 1.0 / (1.0 + np.exp(-(tail_x + 0.5 - X) / 0.4))  # fades in around the tail
    # the fluke print is mostly glassy water: only a little foam in it
    slick = 0.45 * wake * np.exp(-behind / 4.0) * np.exp(-(Y / (0.6 + 0.12 * behind)) ** 2) * ramp
    arm = np.abs(np.abs(Y) - (0.4 + 0.36 * behind))  # Kelvin arms, ~20 deg
    arms = 0.6 * wake * np.exp(-(arm / 0.25) ** 2) * np.exp(-behind / 5.0) * ramp
    return np.clip(d + slick + arms, 0, 0.85)


TEX = os.path.join(HERE, 'materials', 'textures')
os.makedirs(TEX, exist_ok=True)
for old in os.listdir(TEX):
    if old.startswith(('foam_', 'puff_', 'blow')):
        os.remove(os.path.join(TEX, old))
full_density = foam_density(0.9, 1.1, 0.65)  # level FOAM_LEVELS: a whale breathing / diving
shade = (232 + 21 * rng.random((H, W))).astype(np.uint8)
for k in range(1, FOAM_LEVELS + 1):
    g = (k / FOAM_LEVELS) ** 0.8
    for p, c in enumerate(phases):
        # contrast curve: a solid core and sparse edges (as summed noise thresholded directly)
        alpha = ((c < betainc(2.5, 2.5, full_density * g)) * 255).astype(np.uint8)
        Image.fromarray(np.dstack([shade, shade, shade + 2, alpha]), 'RGBA').save(
            os.path.join(TEX, f'foam_{k}_{p}.png'))

# blow puffs: a round clump of spray, dense in the middle, ragged at the edge
N = 256
u, v = np.meshgrid((np.arange(N) + 0.5) / N * 2 - 1, (np.arange(N) + 0.5) / N * 2 - 1)
r = np.hypot(u, v)
prng = np.random.default_rng(5)


def pnoise(cells):
    n = prng.random((cells, cells))
    return np.clip(zoom(n, N / cells, order=3), 0, 1)


ragged = r * (0.85 + 0.3 * pnoise(6))
body = np.clip(1 - ragged ** 2, 0, 1) ** 1.3
speck = uniform(0.6 * pnoise(128) + 0.4 * pnoise(40))
pshade = (238 + 17 * prng.random((N, N))).astype(np.uint8)
for k, g in enumerate((0.9, 0.58, 0.33, 0.15)[:PUFF_LEVELS]):
    alpha = ((speck < body * g) * 255).astype(np.uint8)
    Image.fromarray(np.dstack([pshade, pshade, pshade, alpha]), 'RGBA').save(
        os.path.join(TEX, f'puff_{k}.png'))

os.makedirs(os.path.join(HERE, 'meshes'), exist_ok=True)
with open(os.path.join(HERE, 'meshes', 'foam.obj'), 'w') as f:
    f.write(f'# white water around a {L:g} m whale (origin = whale origin, x forward), z = 0\n')
    for x, y in ((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)):
        f.write(f'v {x:.3f} {y:.3f} 0\n')
    f.write('vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n')
for old in ('blow.obj', 'blow.mtl'):
    if os.path.exists(os.path.join(HERE, 'meshes', old)):
        os.remove(os.path.join(HERE, 'meshes', old))
with open(os.path.join(HERE, 'meshes', 'puff.obj'), 'w') as f:
    # three vertical quads at 60 deg (seen from the side) and a horizontal one (seen from above)
    f.write('# one spray puff of a blow, radius 1 m, centred on the origin\n')
    quads = []
    for a in (0.0, np.pi / 3, 2 * np.pi / 3):
        c, s_ = np.cos(a), np.sin(a)
        quads.append([(-c, -s_, -1), (c, s_, -1), (c, s_, 1), (-c, -s_, 1)])
    quads.append([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    for q in quads:
        for x, y, z in q:
            f.write(f'v {x:.4f} {y:.4f} {z:.4f}\n')
    f.write('vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n')
    for n in range(len(quads)):
        b = 4 * n
        f.write(f'f {b + 1}/1/1 {b + 2}/2/1 {b + 3}/3/1\nf {b + 1}/1/1 {b + 3}/3/1 {b + 4}/4/1\n')
print(f'foam {W}x{H}, {RES * 100:.1f} cm/px; tail at x = {tail_x:.2f} m')
