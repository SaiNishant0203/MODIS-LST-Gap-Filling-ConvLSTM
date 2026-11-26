"""Make every figure used in the README and the poster.

python src/make_figures.py   (after prep_data.py, train.py runs and evaluate.py)
Writes PNG files to figures/.
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.dirname(__file__))
from common import Cube, T, TRAIN_YEARS

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight",
                     "mathtext.fontset": "stix"})
OUT = "figures"; os.makedirs(OUT, exist_ok=True)
TEAL, GREY, DARK = "#0E8FAE", "#A5ADBA", "#2E4A66"
METHOD_COL = {"temporal_mean": "#C9CED6", "spatial_mean": "#B4BCC8", "linear_interp": "#8E99A8",
              "ridge": "#5F6B7A", "noaux_k3": "#7FC4D6", "aux_k3": TEAL, "aux5_k5": "#0A5F75",
              "cloud_k3": "#D9822B"}
LABEL = {"temporal_mean": "Temporal mean", "spatial_mean": "Spatial mean", "linear_interp": "Linear interp.",
         "ridge": "Ridge regression", "noaux_k3": "ConvLSTM, LST + mask only",
         "aux_k3": "ConvLSTM + NDVI/NDBI/DEM/DOY", "aux5_k5": "ConvLSTM + aux, 5×5 kernels",
         "cloud_k3": "ConvLSTM + aux, also trained on cloudy days (follow-up)"}
cmap_lst = plt.get_cmap("RdYlBu_r").copy(); cmap_lst.set_bad("black")

cube = Cube()
M = json.load(open("results/metrics.json"))
R = M["results"]
HAS_CLOUD = "cloud_k3_mean" in R["random_25"]

def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)

# ------------------------------------------------------------------ city boundary
def ghmc_outline():
    try:
        import shapefile
        from rasterio.warp import transform
        import rasterio
        r = shapefile.Reader("data/raw/GHMC/GHMC.shp")
        with rasterio.open("data/raw/LST_2001_2020.tif") as s:
            inv = ~s.transform; crs = s.crs
        prj = open("data/raw/GHMC/GHMC.prj").read()
        lines = []
        for shp in r.shapes():
            pts = np.array(shp.points)
            parts = list(shp.parts) + [len(pts)]
            for i in range(len(parts) - 1):
                p = pts[parts[i]:parts[i + 1]]
                if "GEOGCS" in prj and "PROJCS" not in prj:
                    xs, ys = transform("EPSG:4326", crs, p[:, 0].tolist(), p[:, 1].tolist())
                    p = np.c_[xs, ys]
                cols, rows = inv * (p[:, 0], p[:, 1])
                lines.append((np.asarray(cols) - 0.5, np.asarray(rows) - 0.5))
        return lines
    except Exception as e:
        print("no GHMC outline:", e); return []
GHMC = ghmc_outline()
def outline(ax, color="k", lw=1.2):
    for c, r in GHMC:
        ax.plot(c, r, color=color, lw=lw)

def mapax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.8)

# ------------------------------------------------------------------ 1. missing data
def fig_missing():
    s = cube.year <= 2020
    miss = cube.miss[s] * 100; yrs = cube.year[s]; doy = cube.doy[s]
    grid = np.full((20, 366), np.nan)
    grid[yrs - 2001, doy - 1] = miss
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 7.2), gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.35))
    im = ax.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
    ax.set_yticks(range(0, 20, 2)); ax.set_yticklabels(range(2001, 2021, 2))
    mstart = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    ax.set_xticks(mstart); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Share of missing pixels on each day, 2001–2020", loc="left", fontsize=14)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("missing (%)")
    mon = cube.dates[s].astype("datetime64[M]").astype(int) % 12
    mm = [miss[mon == m].mean() for m in range(12)]
    cols = [DARK if 5 <= m <= 8 else "#9FB3C8" for m in range(12)]
    bx.bar(range(12), mm, color=cols, width=0.7)
    for i, v in enumerate(mm):
        bx.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=11)
    bx.set_xticks(range(12)); bx.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    bx.set_ylim(0, 110); bx.set_ylabel("missing (%)")
    bx.set_title(f"Monthly mean: {miss.mean():.1f}% missing overall, monsoon (Jun–Sep) in dark", loc="left", fontsize=14)
    save(fig, "missing_data.png")

# ------------------------------------------------------------------ 2. inputs
def fig_inputs():
    s = (cube.year <= 2020) & cube.clear
    lst_mean = np.nanmean(cube.lst[s], 0)
    mi = np.arange(0, 240)                          # 2001-2020 months
    ndvi = cube.ndvi[mi].mean(0); ndbi = cube.ndbi[mi].mean(0)
    panels = [(lst_mean, "RdYlBu_r", "(a) Mean LST, clear days (°C)"),
              (ndvi, "YlGn", "(b) Mean NDVI"), (ndbi, "PuOr_r", "(c) Mean NDBI"), (cube.dem, "terrain", "(d) Elevation, SRTM (m)")]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (arr, cm, ttl) in zip(axs, panels):
        im = ax.imshow(arr, cmap=cm); mapax(ax); outline(ax)
        ax.set_title(ttl, fontsize=13)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("Study area (1° × 1° around Hyderabad, 109 × 114 pixels of 1 km); black line = GHMC city limit",
                 y=1.02, fontsize=13)
    save(fig, "inputs.png")

# ------------------------------------------------------------------ 3. training curves
def fig_training():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for g in ("noaux_k3", "aux_k3", "aux5_k5"):
        runs = sorted(glob.glob(f"runs/{g}_s*/train_log.json"))
        for j, r in enumerate(runs):
            h = json.load(open(r))["history"]
            ax.plot([x["epoch"] for x in h], [x["val_rmse"] for x in h], color=METHOD_COL[g], lw=1.6,
                    alpha=0.9, label=LABEL[g] if j == 0 else None)
    top = ax.get_ylim()[1]
    for e, txt, f in ((8.5, "25% gaps", 0.97), (9.5, "+ block, full scene", 0.90), (16.5, "30–50% gaps", 0.97)):
        ax.axvline(e, color="#999", lw=0.8, ls="--")
        ax.text(e + 0.2, top * f, txt, fontsize=10, va="top", color="#555")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation RMSE (°C)")
    ax.set_title("Training: validation error on 2016 clear days (25% gaps of all four types)", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=10)
    save(fig, "training_curves.png")

# ------------------------------------------------------------------ 4. results
METHODS = ["temporal_mean", "spatial_mean", "linear_interp", "ridge", "noaux_k3", "aux_k3", "aux5_k5"]
def val(key, m, metric="rmse"):
    r = R[key]
    if m in r:
        return r[m][metric], 0.0
    return r[f"{m}_mean"][metric], r[f"{m}_std"][metric]

def fig_rmse_by_rate():
    kinds = [("random", (10, 25, 50), "Random pixels"), ("block", (10, 25, 50), "Spatial blocks"),
             ("streak", (10, 25, 50), "Temporal streaks"), ("full", (10, 24, 50), "Full scenes")]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.3), sharey=True)
    for ax, (k, rates, ttl) in zip(axs, kinds):
        for m in METHODS:
            ys = [val(f"{k}_{r}", m) for r in rates]
            ax.errorbar(rates, [y for y, _ in ys], yerr=[e for _, e in ys], marker="o", color=METHOD_COL[m],
                        lw=2.4 if "k" in m and "_k" in m else 1.4, ms=5, label=LABEL[m], capsize=3)
        ax.set_title(ttl, fontsize=14); ax.set_xticks(rates); ax.set_xticklabels([f"{r}%" for r in rates])
        ax.set_xlabel("gap rate"); ax.grid(axis="y", color="#e3e3e3")
    axs[0].set_ylabel("RMSE (°C), lower is better")
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("Error on hidden pixels of 2018–2020 clear days (3 training seeds; bars = ±1 s.d.)", y=1.02, fontsize=13)
    save(fig, "rmse_by_gap_rate.png")

def fig_rmse_summary():
    keys = [("random_25", "Random 25%"), ("block_25", "Block 25%"), ("streak_25", "Streak 25%"),
            ("full_24", "Full scene 24%"), ("ext20", "2021–25 set (20%)"),
            ("real2017_clear", "2017 clear days"), ("real2017_cloudy", "2017 cloudy days")]
    ms = ["linear_interp", "spatial_mean", "ridge", "noaux_k3", "aux_k3"] + (["cloud_k3"] if HAS_CLOUD else [])
    fig, ax = plt.subplots(figsize=(15, 5))
    w = 0.8 / len(ms)
    for j, m in enumerate(ms):
        ys = [val(k, m) for k, _ in keys]
        x = np.arange(len(keys)) + (j - (len(ms) - 1) / 2) * w
        ax.bar(x, [y for y, _ in ys], w * 0.95, yerr=[e for _, e in ys], color=METHOD_COL[m], label=LABEL[m], capsize=2)
        for xi, (y, _) in zip(x, ys):
            ax.text(xi, y + 0.06, f"{y:.2f}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel("RMSE (°C)"); ax.legend(frameon=False, ncol=3, fontsize=10, loc="upper left")
    ax.grid(axis="y", color="#e3e3e3"); ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    save(fig, "rmse_summary.png")

# ------------------------------------------------------------------ 5. reconstruction maps
def fig_examples():
    E = np.load("results/examples.npz")
    best = sorted([k.split("__pred_")[1] for k in E.files if k.startswith("real2017_clear__pred_aux_k3")])[0]
    for key, title in (("real2017_clear", "real cloud mask, 2017"), ("block_25", "25% block gaps"),
                       ("full_24", "full scene missing")):
        if f"{key}__truth" not in E.files:
            continue
        t = int(E[f"{key}__t"]); truth = E[f"{key}__truth"]; obs = E[f"{key}__obs"]; m = E[f"{key}__mask"]
        pc = E[f"{key}__pred_{best}"]; pr = E[f"{key}__pred_ridge"]
        comp_c = np.where(m, pc, truth); comp_r = np.where(m, pr, truth)
        lo, hi = np.percentile(truth, [1, 99])
        err_c = np.where(m, np.abs(pc - truth), np.nan); err_r = np.where(m, np.abs(pr - truth), np.nan)
        emax = np.nanpercentile(np.r_[err_c[m], err_r[m]], 98)
        fig, axs = plt.subplots(1, 6, figsize=(19, 3.9))
        rm = lambda p: np.sqrt(((p - truth)[m] ** 2).mean())
        items = [(truth, "(a) True LST", cmap_lst, lo, hi), (np.where(m, np.nan, obs), "(b) Input (black = hidden)", cmap_lst, lo, hi),
                 (comp_c, f"(c) ConvLSTM  RMSE {rm(pc):.2f} °C", cmap_lst, lo, hi),
                 (comp_r, f"(d) Ridge  RMSE {rm(pr):.2f} °C", cmap_lst, lo, hi),
                 (err_c, "(e) |error| ConvLSTM (°C)", "magma_r", 0, emax), (err_r, "(f) |error| Ridge (°C)", "magma_r", 0, emax)]
        for ax, (arr, ttl, cm, a_, b_) in zip(axs, items):
            cmo = plt.get_cmap(cm).copy() if isinstance(cm, str) else cm
            if isinstance(cm, str):
                cmo.set_bad("#e9e9e9")
            im = ax.imshow(arr, cmap=cmo, vmin=a_, vmax=b_); mapax(ax); outline(ax, "k", 0.9)
            ax.set_title(ttl, fontsize=12)
            if ttl.startswith("(d)") or ttl.startswith("(f)"):
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        d = str(cube.dates[t])
        fig.suptitle(f"{d}: {title}", y=1.03, fontsize=14)
        save(fig, f"example_{key}.png")

def fig_natural_2017():
    Z = np.load("results/fill_2017.npz")
    keys = sorted([k for k in Z.files if k.startswith("pred_aux_k3")])
    ck = sorted([k for k in Z.files if k.startswith("pred_cloud_k3")])
    P = Z[keys[0]]; obs = Z["obs"]; ts = Z["t"]
    miss = np.isnan(obs).reshape(len(obs), -1).mean(1)
    cand = [i for i in range(len(ts)) if 0.3 <= miss[i] <= 0.8]
    pick = [cand[int(j)] for j in np.linspace(0, len(cand) - 1, 4)]
    rows = 3 if ck else 2
    fig, axs = plt.subplots(rows, 4, figsize=(15, 3.8 * rows))
    for c, i in enumerate(pick):
        o = obs[i]
        fills = [np.where(np.isnan(o), P[i], o)] + ([np.where(np.isnan(o), Z[ck[0]][i], o)] if ck else [])
        lo, hi = np.nanpercentile(np.r_[o[np.isfinite(o)], fills[0].ravel()], [1, 99])
        axs[0, c].imshow(o, cmap=cmap_lst, vmin=lo, vmax=hi)
        axs[0, c].set_title(f"{cube.dates[ts[i]]}: {miss[i]*100:.0f}% missing", fontsize=12)
        for r, f in enumerate(fills, start=1):
            im = axs[r, c].imshow(f, cmap=cmap_lst, vmin=lo, vmax=hi)
        for r in range(rows):
            mapax(axs[r, c]); outline(axs[r, c], "k", 0.9)
        fig.colorbar(im, ax=axs[:, c], fraction=0.03, pad=0.02, label="LST (°C)")
    axs[0, 0].set_ylabel("MODIS (black = cloud)", fontsize=12)
    axs[1, 0].set_ylabel("ConvLSTM (paper setup)", fontsize=12)
    if ck:
        axs[2, 0].set_ylabel("ConvLSTM, also trained\non cloudy days", fontsize=12)
    save(fig, "natural_gaps_2017.png")

def fig_scatter():
    S = np.load("results/scatter_2017.npz")
    best = sorted([k for k in S.files if k.startswith("aux_k3")])[0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    lo, hi = np.percentile(S["true"], [0.5, 99.5])
    for ax, (k, ttl, col) in zip(axs, ((best, "ConvLSTM", TEAL), ("ridge", "Ridge regression", "#5F6B7A"))):
        ax.hexbin(S["true"], S[k], gridsize=60, extent=(lo, hi, lo, hi), cmap="Blues" if k == "ridge" else "GnBu", mincnt=1, bins="log")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        e = S[k] - S["true"]
        ax.set_title(f"{ttl}: RMSE {np.sqrt((e**2).mean()):.2f} °C, r = {np.corrcoef(S[k], S['true'])[0,1]:.3f}", fontsize=12)
        ax.set_xlabel("true LST (°C)")
    axs[0].set_ylabel("filled LST (°C)")
    fig.suptitle("2017, pixels hidden with real cloud masks", y=1.01)
    save(fig, "scatter_2017.png")

def fig_timeseries():
    Z = np.load("results/fill_2017.npz")
    keys = sorted([k for k in Z.files if k.startswith("pred_aux_k3")])
    P = Z[keys[0]]; obs = Z["obs"]; ts = Z["t"]
    clim = np.load("results/clim.npy")
    # a pixel near the city centre (Hyderabad ~78.47E, 17.38N) -> grid position
    r0, c0 = 57, 54
    o = obs[:, r0, c0]; p = P[:, r0, c0]
    d = cube.dates[ts]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(d, clim[cube.doy[ts], r0, c0], color="#bbb", lw=1.5, label="Climatology (2001–2015)")
    ax.plot(d, np.where(np.isnan(o), p, np.nan), "o", color=TEAL, ms=3.5, label="Filled by ConvLSTM (pixel was cloudy)")
    ck = sorted([k for k in Z.files if k.startswith("pred_cloud_k3")])
    if ck:
        pc2 = Z[ck[0]][:, r0, c0]
        ax.plot(d, np.where(np.isnan(o), pc2, np.nan), "s", color="#D9822B", ms=3.2,
                label="Filled, model also trained on cloudy days (follow-up)")
    ax.plot(d, o, "o", color="#333", ms=3, label="MODIS observation")
    ax.set_ylabel("LST (°C)"); ax.legend(frameon=False, ncol=2, fontsize=10, loc="lower center")
    ax.set_title("One pixel in central Hyderabad through 2017", loc="left", fontsize=13)
    save(fig, "timeseries_2017.png")

def fig_aux_effect():
    keys = ["random_25", "block_25", "streak_25", "full_24", "real2017_clear", "real2017_cloudy", "ext20"]
    labs = ["Random 25%", "Block 25%", "Streak 25%", "Full 24%", "2017 clear", "2017 cloudy", "2021–25 (20%)"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(keys)); w = 0.36
    for j, m in enumerate(["noaux_k3", "aux_k3"]):
        ys = [val(k, m) for k in keys]
        ax.bar(x + (j - 0.5) * w, [y for y, _ in ys], w * 0.95, yerr=[e for _, e in ys], color=METHOD_COL[m], label=LABEL[m], capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("RMSE (°C)")
    ax.legend(frameon=False); ax.grid(axis="y", color="#e3e3e3")
    ax.set_title("Does adding NDVI, NDBI, elevation and day of year help?", loc="left", fontsize=13)
    save(fig, "aux_effect.png")

def fig_poster_example(key="real2017_clear"):
    """Same as example_*.png but drawn at poster scale (15 in wide = one poster column,
    so 24 pt here prints as 24 pt on the A0 poster)."""
    E = np.load("results/examples.npz")
    best = sorted([k.split("__pred_")[1] for k in E.files if k.startswith(f"{key}__pred_aux_k3")])[0]
    t = int(E[f"{key}__t"]); truth = E[f"{key}__truth"]; obs = E[f"{key}__obs"]; m = E[f"{key}__mask"]
    pc = E[f"{key}__pred_{best}"]; pr = E[f"{key}__pred_ridge"]
    lo, hi = np.percentile(truth, [1, 99])
    err_c = np.where(m, np.abs(pc - truth), np.nan); err_r = np.where(m, np.abs(pr - truth), np.nan)
    emax = float(np.ceil(np.nanpercentile(np.r_[err_c[m], err_r[m]], 98)))
    rm = lambda p: np.sqrt(((p - truth)[m] ** 2).mean())
    plt.rcParams.update({"font.size": 20})
    fig = plt.figure(figsize=(15, 3.35))
    gs = fig.add_gridspec(1, 9, width_ratios=[1, 1, 1, 1, 0.07, 0.42, 1, 1, 0.07], wspace=0.07)
    cmg = plt.get_cmap("magma_r").copy(); cmg.set_bad("#f2f2f2")
    panels = [(truth, "(a) True", lo, hi), (np.where(m, np.nan, obs), "(b) Input", lo, hi),
              (np.where(m, pc, truth), "(c) ConvLSTM", lo, hi), (np.where(m, pr, truth), "(d) Ridge", lo, hi)]
    for i, (arr, ttl, x0, x1) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        im1 = ax.imshow(arr, cmap=cmap_lst, vmin=x0, vmax=x1); mapax(ax); outline(ax, "k", 1.0)
        ax.set_title(ttl, fontsize=20, pad=6)
    cb = fig.colorbar(im1, cax=fig.add_subplot(gs[0, 4])); cb.ax.tick_params(labelsize=17); cb.set_label("LST (°C)", fontsize=19)
    for i, (arr, ttl) in zip((6, 7), ((err_c, "(e) ConvLSTM"), (err_r, "(f) Ridge"))):
        ax = fig.add_subplot(gs[0, i])
        im2 = ax.imshow(arr, cmap=cmg, vmin=0, vmax=emax); mapax(ax); outline(ax, "k", 1.0)
        ax.set_title(ttl, fontsize=20, pad=6)
    cb = fig.colorbar(im2, cax=fig.add_subplot(gs[0, 8])); cb.ax.tick_params(labelsize=17); cb.set_label("|error| (°C)", fontsize=19)
    fig.savefig(os.path.join(OUT, "poster_example.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    json.dump(dict(date=str(cube.dates[t]), hidden=int(m.sum()), rmse_convlstm=float(rm(pc)), rmse_ridge=float(rm(pr)),
                   run=best), open("results/poster_example.json", "w"))
    plt.close(fig); plt.rcParams.update({"font.size": 13}); print("wrote poster_example.png")

def fig_poster_natural():
    """Poster-scale strip: three real 2017 days with clouds, before and after filling."""
    Z = np.load("results/fill_2017.npz")
    keys = sorted([k for k in Z.files if k.startswith("pred_aux_k3")])
    P = Z[keys[0]]; obs = Z["obs"]; ts = Z["t"]
    miss = np.isnan(obs).reshape(len(obs), -1).mean(1)
    cand = [i for i in range(len(ts)) if 0.35 <= miss[i] <= 0.75]
    pick = [cand[int(j)] for j in np.linspace(0, len(cand) - 1, 3)]
    plt.rcParams.update({"font.size": 24})
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.4), gridspec_kw=dict(wspace=0.05, hspace=0.12))
    for c, i in enumerate(pick):
        o = obs[i]; f = np.where(np.isnan(o), P[i], o)
        lo, hi = np.nanpercentile(f, [1, 99])
        axs[0, c].imshow(o, cmap=cmap_lst, vmin=lo, vmax=hi)
        axs[0, c].set_title(f"{cube.dates[ts[i]]}  ({miss[i]*100:.0f}% cloud)", fontsize=24)
        axs[1, c].imshow(f, cmap=cmap_lst, vmin=lo, vmax=hi)
        for r in (0, 1):
            mapax(axs[r, c]); outline(axs[r, c], "k", 1.0)
    axs[0, 0].set_ylabel("MODIS", fontsize=24); axs[1, 0].set_ylabel("Filled", fontsize=24)
    fig.savefig(os.path.join(OUT, "poster_natural.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig); plt.rcParams.update({"font.size": 13}); print("wrote poster_natural.png")

ALL = (fig_missing, fig_inputs, fig_training, fig_rmse_by_rate, fig_rmse_summary, fig_examples,
          fig_natural_2017, fig_scatter, fig_timeseries, fig_aux_effect, fig_poster_example, fig_poster_natural)
for f in ALL:
    if len(sys.argv) > 1 and f.__name__ not in sys.argv[1:]:
        continue
    try:
        f()
    except Exception as e:
        import traceback; traceback.print_exc()
