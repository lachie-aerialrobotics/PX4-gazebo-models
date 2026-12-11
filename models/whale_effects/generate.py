#!/usr/bin/env python3
"""Regenerates this model's white-water assets from the blue_whale mesh (needs px4-mpc's
whale_mesh.py on the Python path): meshes/foam.obj (a flat quad around a whale_length = 9 m
whale, origin at the whale's origin, x forward) and materials/textures/foam_{light,heavy}.png.

Gazebo uses texture alpha as a cutout, not a blend, so the foam is drawn as clumps: a noise field
thresholded against a foam density that is high where the back breaks the surface (the exposed
back of a whale at cruising depth) and falls off outwards, plus a wake (the slick of the "fluke
print" and faint Kelvin arms) behind the tail.
Usage: generate.py [path/to/blue_whale.glb]
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, zoom

HERE = os.path.dirname(os.path.abspath(__file__))
GLB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'blue_whale', 'meshes', 'blue_whale.glb')
sys.path.insert(0, os.path.expanduser('~/px4_ws/src/px4-mpc/px4_mpc'))
from px4_mpc.whale_mesh import WhaleMesh  # noqa: E402

L = 9.0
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


clumps = 0.5 * noise(256) + 0.3 * noise(96) + 0.2 * noise(32)  # foam clumps, ~5-30 cm
clumps = (clumps - clumps.min()) / (clumps.max() - clumps.min())


def foam(ring, ring_m, wake, path):
    d = ring * np.exp(-dist / ring_m) * (0.6 + 0.4 * noise(12))
    ramp = 1.0 / (1.0 + np.exp(-(tail_x + 0.5 - X) / 0.4))  # fades in around the tail
    # the fluke print is mostly glassy water: only a little foam in it
    slick = 0.45 * wake * np.exp(-behind / 4.0) * np.exp(-(Y / (0.6 + 0.12 * behind)) ** 2) * ramp
    arm = np.abs(np.abs(Y) - (0.4 + 0.36 * behind))  # Kelvin arms, ~20 deg
    arms = 0.6 * wake * np.exp(-(arm / 0.25) ** 2) * np.exp(-behind / 5.0) * ramp
    density = np.clip(d + slick + arms, 0, 0.85)
    alpha = (clumps < density) * 255
    shade = 232 + 23 * rng.random((H, W))
    Image.fromarray(np.dstack([shade, shade, shade + 2, alpha]).clip(0, 255).astype(np.uint8),
                    'RGBA').save(path)


os.makedirs(os.path.join(HERE, 'materials', 'textures'), exist_ok=True)
foam(0.6, 0.45, 0.35, os.path.join(HERE, 'materials', 'textures', 'foam_light.png'))
foam(0.85, 1.1, 0.65, os.path.join(HERE, 'materials', 'textures', 'foam_heavy.png'))

os.makedirs(os.path.join(HERE, 'meshes'), exist_ok=True)
with open(os.path.join(HERE, 'meshes', 'foam.obj'), 'w') as f:
    f.write(f'# white water around a {L:g} m whale (origin = whale origin, x forward), z = 0\n')
    for x, y in ((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)):
        f.write(f'v {x:.3f} {y:.3f} 0\n')
    f.write('vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n')
print(f'foam {W}x{H}, {RES * 100:.1f} cm/px; tail at x = {tail_x:.2f} m')
