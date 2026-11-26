"""Figure of the four artificial gap types (uses the same gap generator as training),
plus the loss equation rendered for the poster.

python src/gap_types_figure.py  ->  figures/gap_types.png, figures/loss_eq.png
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import Cube, T, gap_mask, window

plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 26})
os.makedirs("figures", exist_ok=True)
cube = Cube()
# a pre-monsoon clear day (Mar-May, 2018-2020 test years) with strong spatial contrast
cand = [t for t in cube.targets((2018, 2020)) if 3 <= (cube.dates[t].astype("datetime64[M]").astype(int) % 12) + 1 <= 5]
t = max(cand, key=lambda i: np.nanstd(cube.lst[i]))
win = window(cube, t)
frame = win[T - 1]
rng = np.random.default_rng(7)
panels = [("(a) Random pixel", gap_mask("random", 0.25, win.shape, rng)[T - 1]),
          ("(b) Spatial block", gap_mask("block", 0.25, win.shape, rng)[T - 1]),
          ("(c) Temporal streak", gap_mask("streak", 0.25, win.shape, rng)[T - 1]),
          ("(d) Full scene", gap_mask("full", 0.24, win.shape, rng)[T - 1])]
vmin, vmax = np.percentile(frame, [1, 99])
cmap = plt.get_cmap("RdYlBu_r").copy(); cmap.set_bad("black")
fig, axes = plt.subplots(1, 5, figsize=(15.0, 4.25), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.07], wspace=0.08))
for ax, (title, m) in zip(axes[:4], panels):
    im = ax.imshow(np.where(m, np.nan, frame), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(title, fontsize=26, labelpad=8)
cb = fig.colorbar(im, cax=axes[4]); cb.set_label("LST (°C)", fontsize=24); cb.ax.tick_params(labelsize=20)
fig.savefig("figures/gap_types.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
print("gap_types day:", cube.dates[t], [round(float(m.mean()), 3) for _, m in panels])

fig = plt.figure(figsize=(8, 1.2))
fig.text(0.5, 0.5, r"$\mathcal{L} \;=\; \dfrac{1}{|\mathcal{M}|}\sum_{(i,j)\in\mathcal{M}}\left(\hat{y}_{ij}-y_{ij}\right)^{2} \;+\; \lambda\,\left(1-\mathrm{SSIM}(\hat{y},y)\right)$",
         ha="center", va="center", fontsize=36)
fig.savefig("figures/loss_eq.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
with open("results/gap_types_day.txt", "w") as f:
    f.write(str(cube.dates[t]))
