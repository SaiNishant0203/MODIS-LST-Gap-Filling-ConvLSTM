"""Score every method on exactly the same gaps.

python src/evaluate.py --runs runs/aux_k3_s0 runs/... --out results/metrics.json

Scenarios
  synthetic : fully clear days 2018-2020; random / block / streak / full-scene
              gaps at 10, 25 and 50 % (full scene: 10, 24, 50 % of days removed)
  real2017  : every 2017 day with >= 20 % clear pixels; observed pixels are hidden
              with the real cloud mask of another 2017 day and then scored
  ext10/20/30 : the team's 2021-2025 artificial-gap set (positions + true values)
Methods
  temporal_mean  per-pixel multi-year mean for the same day of year (+-7 days)
  spatial_mean   mean of the visible pixels of the same day
  linear_interp  per-pixel linear interpolation in time (uses past and future days)
  ridge          ridge regression on 8 spatial + 2 temporal neighbours
  convlstm runs  each trained checkpoint (past days only)
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.dirname(__file__))
from common import (Cube, T, F, TRAIN_YEARS, TEST_YEARS, REAL_YEAR, gap_mask, window,
                    model_input, scores, ssim_frame)
from model import GapConvLSTM

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=sorted(glob.glob("runs/*_s*")))
ap.add_argument("--out", default="results/metrics.json")
ap.add_argument("--ext", default="../data/final_testing")
a = ap.parse_args()
dev = "cuda"
cube = Cube()
clim = cube.clim
H, W = cube.H, cube.W

# --------------------------------------------------------------------- baselines
def b_temporal(obs, t):
    return clim[cube.doy[t]].copy()

def b_spatial(obs, t):
    for k in range(T - 1, -1, -1):              # same day first, then the most recent day with data
        if np.isfinite(obs[k]).any():
            return np.full((H, W), np.nanmean(obs[k]), np.float32)
    return np.full((H, W), clim[cube.doy[t]].mean(), np.float32)

def b_linear(obs, t):
    vp = np.full((H, W), np.nan); dp = np.full((H, W), np.nan)
    for k in range(1, T):                       # nearest past observation
        v = obs[T - 1 - k]; m = np.isnan(vp) & np.isfinite(v)
        vp[m] = v[m]; dp[m] = k
    vf = np.full((H, W), np.nan); df = np.full((H, W), np.nan)
    for k in range(1, F + 1):                   # nearest future observation
        v = obs[T - 1 + k]; m = np.isnan(vf) & np.isfinite(v)
        vf[m] = v[m]; df[m] = k
    out = np.where(np.isfinite(vp) & np.isfinite(vf), vp + (vf - vp) * dp / (dp + df),
                   np.where(np.isfinite(vp), vp, vf))
    out = np.where(np.isfinite(out), out, clim[cube.doy[t]])
    return out.astype(np.float32)

def ridge_features(obs, t):
    c0, cm, cp = clim[cube.doy[t]], clim[cube.doy[t - 1]], clim[cube.doy[t + 1]]
    cur = np.where(np.isfinite(obs[T - 1]), obs[T - 1], c0)
    pad = np.pad(cur, 1, mode="edge")
    feats = [pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    feats.append(np.where(np.isfinite(obs[T - 2]), obs[T - 2], cm))
    feats.append(np.where(np.isfinite(obs[T]), obs[T], cp))
    return np.stack(feats, -1).reshape(-1, 10)

_RIDGES = {}
_tr_all = np.where((cube.year >= TRAIN_YEARS[0]) & (cube.year <= TRAIN_YEARS[1]))[0]
_tr_donors = _tr_all[(cube.miss[_tr_all] >= 0.2) & (cube.miss[_tr_all] <= 0.8)]
def fit_ridge(kind, rate, seed=7):
    """Ridge fitted on training days with the SAME gap type and rate as the test
    scenario, so the baseline is not handicapped by a mismatched training mix."""
    key = (kind, rate)
    if key not in _RIDGES:
        rng = np.random.default_rng(seed)
        tr = cube.targets(TRAIN_YEARS)
        X, Y = [], []
        for t in rng.choice(tr, 400, replace=False):
            win = window(cube, int(t))
            donor = np.isnan(cube.lst[int(rng.choice(_tr_donors))]) if kind == "cloud" else None
            hide = gap_mask(kind, rate, win.shape, rng, donor=donor)
            obs = np.where(hide, np.nan, win)
            f = ridge_features(obs, int(t)); m = hide[T - 1].ravel()
            X.append(f[m]); Y.append(win[T - 1].ravel()[m])
        _RIDGES[key] = Ridge(alpha=1.0).fit(np.concatenate(X), np.concatenate(Y))
    return _RIDGES[key]

RIDGE = None
def b_ridge(obs, t):
    return RIDGE.predict(ridge_features(obs, t)).reshape(H, W).astype(np.float32)

BASELINES = dict(temporal_mean=b_temporal, spatial_mean=b_spatial, linear_interp=b_linear, ridge=b_ridge)

# --------------------------------------------------------------------- networks
NETS = {}
for r in a.runs:
    base = os.path.basename(r)                    # e.g. aux_k3_s0, noaux_k3_s1, aux5_k5_s2
    aux = not base.startswith("noaux"); k = int(base.split("_k")[1].split("_")[0])
    net = GapConvLSTM(cin=6 if aux else 2, k=k).to(dev)
    net.load_state_dict(torch.load(os.path.join(r, "best.pt"), map_location=dev)); net.eval()
    NETS[os.path.basename(r)] = (net, aux)

def run_nets(items):
    """items: list of (t, obs window). Returns {name: (n, H, W) predictions in deg C}."""
    out = {}
    for name, (net, aux) in NETS.items():
        preds = []
        with torch.no_grad():
            for i in range(0, len(items), 24):
                x = np.stack([model_input(cube, t, obs, aux=aux) for t, obs in items[i:i + 24]])
                preds.append(net(torch.from_numpy(x).to(dev)).cpu().numpy())
        out[name] = np.concatenate(preds) * cube.sd + cube.mu
    return out

# --------------------------------------------------------------------- scoring
def evaluate(items, truths, masks, ssim_ok=None):
    """items: (t, obs) ; truths: target-day truth frames ; masks: pixels to score."""
    res = {}
    preds = {n: np.stack([f(obs, t) for t, obs in items]) for n, f in BASELINES.items()}
    preds.update(run_nets(items))
    for name, P in preds.items():
        pv = np.concatenate([p[m] for p, m in zip(P, masks)])
        tv = np.concatenate([tr[m] for tr, m in zip(truths, masks)])
        s = scores(pv, tv)
        if ssim_ok is not None:
            ss = []
            for (t, obs), p, tr, m, ok in zip(items, P, truths, masks, ssim_ok):
                if ok:
                    comp = np.where(np.isfinite(obs[T - 1]), obs[T - 1], p)
                    ss.append(ssim_frame(comp, tr))
            s["ssim"] = float(np.mean(ss)) if ss else float("nan")
        res[name] = s
    return res, preds

results, examples = {}, {}
t0 = time.time()
# ---- synthetic gaps on clear test days
test_t = cube.targets(TEST_YEARS)
SCEN = [("random", r) for r in (0.10, 0.25, 0.50)] + [("block", r) for r in (0.10, 0.25, 0.50)] + \
       [("streak", r) for r in (0.10, 0.25, 0.50)] + [("full", r) for r in (0.10, 0.24, 0.50)]
for kind, rate in SCEN:
    RIDGE = fit_ridge(kind, rate)
    rng = np.random.default_rng(int(rate * 1000) + sum(map(ord, kind)))
    items, truths, masks = [], [], []
    for t in test_t:
        win = window(cube, int(t))
        hide = gap_mask(kind, rate, win.shape, rng)
        items.append((int(t), np.where(hide, np.nan, win))); truths.append(win[T - 1]); masks.append(hide[T - 1])
    key = f"{kind}_{int(round(rate * 100))}"
    results[key], preds = evaluate(items, truths, masks, ssim_ok=[True] * len(items))
    if key in ("block_25", "streak_25", "full_24", "random_25"):
        i = len(items) // 2
        examples[key] = dict(t=items[i][0], obs=items[i][1][T - 1], truth=truths[i], mask=masks[i],
                             **{f"pred_{n}": p[i] for n, p in preds.items()})
    print(key, f"{time.time() - t0:.0f}s", {k: round(v["rmse"], 3) for k, v in results[key].items()}, flush=True)

# ---- real 2017 cloud masks
RIDGE = fit_ridge("cloud", 0)
rng = np.random.default_rng(2017)
idx17 = np.where(cube.year == REAL_YEAR)[0]
donors = idx17[(cube.miss[idx17] >= 0.2) & (cube.miss[idx17] <= 0.8)]
items, truths, masks, ok = [], [], [], []
for t in idx17:
    if cube.miss[t] > 0.8 or t < T - 1 or t >= cube.N - F:
        continue
    d = int(rng.choice(donors[donors != t]))
    donor = np.isnan(cube.lst[d])
    win = window(cube, int(t))
    hide = gap_mask("cloud", 0, win.shape, rng, donor=donor)
    obs = np.where(hide, np.nan, win)
    m = hide[T - 1] & np.isfinite(win[T - 1])
    if m.sum() < 50:
        continue
    items.append((int(t), obs)); truths.append(np.nan_to_num(win[T - 1])); masks.append(m)
    ok.append(bool(cube.clear[t]))
results["real2017"], preds = evaluate(items, truths, masks, ssim_ok=ok)
results["real2017"]["_days"] = len(items)
# split by how cloudy the target day really was: clear days vs. days that already had clouds
def subset_scores(sel, ssim=False):
    out = {}
    for name, P in preds.items():
        pv = np.concatenate([P[i][masks[i]] for i in sel]); tv = np.concatenate([truths[i][masks[i]] for i in sel])
        s = scores(pv, tv)
        if ssim:
            s["ssim"] = float(np.mean([ssim_frame(np.where(np.isfinite(items[i][1][T - 1]), items[i][1][T - 1], P[i]), truths[i]) for i in sel]))
        out[name] = s
    return out
clear_sel = [i for i, (t, _) in enumerate(items) if cube.clear[t]]
cloudy_sel = [i for i, (t, _) in enumerate(items) if not cube.clear[t]]
results["real2017_clear"] = subset_scores(clear_sel, ssim=True); results["real2017_clear"]["_days"] = len(clear_sel)
results["real2017_cloudy"] = subset_scores(cloudy_sel); results["real2017_cloudy"]["_days"] = len(cloudy_sel)
for lab, lo, hi in (("real2017_cloud_lt20", 1e-9, 0.2), ("real2017_cloud_20_50", 0.2, 0.5), ("real2017_cloud_50_80", 0.5, 0.81)):
    sel = [i for i, (t, _) in enumerate(items) if lo <= cube.miss[t] < hi]
    results[lab] = subset_scores(sel); results[lab]["_days"] = len(sel)
# pooled predicted / true values for scatter plots, plus the day of each point
sc = {}
tv = np.concatenate([tr[m] for tr, m in zip(truths, masks)])
dd = np.concatenate([np.full(m.sum(), t) for (t, _), m in zip(items, masks)])
sel = np.random.default_rng(0).choice(len(tv), min(40000, len(tv)), replace=False)
sc["true"] = tv[sel]; sc["t"] = dd[sel]
for n, P in preds.items():
    sc[n] = np.concatenate([p[m] for p, m in zip(P, masks)])[sel]
np.savez_compressed("results/scatter_2017.npz", **sc)
# per-day RMSE for the 2017 test (for a seasonal plot)
perday = {n: [float(np.sqrt(((p[m] - tr[m]) ** 2).mean())) for p, tr, m in zip(P, truths, masks)] for n, P in preds.items()}
json.dump(dict(t=[int(t) for t, _ in items], miss=[float(cube.miss[t]) for t, _ in items], **perday),
          open("results/perday_2017.json", "w"))
results["real2017"]["_clear_days_for_ssim"] = int(sum(ok))
# keep one clear 2017 example and one natural-gap example for figures
ci = [i for i, o in enumerate(ok) if o]
if ci:
    i = ci[len(ci) // 2]
    examples["real2017_clear"] = dict(t=items[i][0], obs=items[i][1][T - 1], truth=truths[i], mask=masks[i],
                                      **{f"pred_{n}": p[i] for n, p in preds.items()})
print("real2017", f"{time.time() - t0:.0f}s", {k: round(v["rmse"], 3) for k, v in results["real2017"].items() if not k.startswith("_")}, flush=True)

# ---- 2017, scattered random re-masking: a share of the pixels that were
#      actually observed in 2017 is hidden at random and scored
for rate in (0.10, 0.25):
    RIDGE = fit_ridge("random", rate)
    rng = np.random.default_rng(1700 + int(rate * 100))
    items, truths, masks, ok = [], [], [], []
    for t in idx17:
        if t < T - 1 or t >= cube.N - F:
            continue
        win = window(cube, int(t))
        seen = np.isfinite(win[T - 1])
        hide = np.zeros(win.shape, bool)
        hide[T - 1] = seen & (rng.random(seen.shape) < rate)
        if hide[T - 1].sum() < 20:
            continue
        items.append((int(t), np.where(hide, np.nan, win))); truths.append(np.nan_to_num(win[T - 1]))
        masks.append(hide[T - 1]); ok.append(bool(cube.clear[t]))
    key = f"real2017_rand{int(rate * 100)}"
    results[key], preds = evaluate(items, truths, masks, ssim_ok=ok)
    results[key]["_days"] = len(items)
    results[key + "_clear"] = subset_scores([i for i, (t, _) in enumerate(items) if cube.clear[t]], ssim=True)
    results[key + "_cloudy"] = subset_scores([i for i, (t, _) in enumerate(items) if not cube.clear[t]])
    print(key, f"{time.time() - t0:.0f}s", {k: round(v["rmse"], 3) for k, v in results[key].items() if not k.startswith("_")}, flush=True)

# natural 2017 gaps: fill whole year with each network (no scoring, for maps / time series)
nat_items = [(int(t), window(cube, int(t))) for t in idx17 if T - 1 <= t < cube.N - F]
nat = run_nets(nat_items)
best_net = sorted(NETS)[0]
np.savez_compressed("results/fill_2017.npz", t=np.array([t for t, _ in nat_items]),
                    obs=np.stack([o[T - 1] for _, o in nat_items]),
                    **{f"pred_{n}": p for n, p in nat.items()},
                    ridge=np.stack([b_ridge(o, t) for t, o in nat_items]))

# ---- external 2021-2025 set
off = int(np.where(cube.dates == np.datetime64("2021-01-01"))[0][0])
for lvl in (10, 20, 30):
    d = os.path.join(a.ext, f"{lvl}_")
    if not os.path.exists(d):
        continue
    RIDGE = fit_ridge("random", lvl / 100)
    gap = np.load(os.path.join(d, f"LST_gap_{lvl}.npy")).astype(np.float32)
    pos = np.load(os.path.join(d, f"positions_{lvl}.npy"), allow_pickle=True)
    tv = np.load(os.path.join(d, f"true_values_{lvl}.npy"), allow_pickle=True)
    ext = np.concatenate([cube.lst[:off], gap, np.full((F, H, W), np.nan, np.float32)])
    items, truths, masks = [], [], []
    for p, v in zip(pos, tv):
        t = off + int(p["band"])
        obs = ext[t - T + 1: t + F + 1]
        m = np.zeros((H, W), bool); m[p["indices"][:, 0], p["indices"][:, 1]] = True
        tr = np.zeros((H, W), np.float32); tr[p["indices"][:, 0], p["indices"][:, 1]] = v
        items.append((t, obs)); truths.append(tr); masks.append(m)
    saved = cube.lst; cube.lst = ext                   # aux lookups only use cube.month_idx etc.
    results[f"ext{lvl}"], _ = evaluate(items, truths, masks)
    cube.lst = saved
    results[f"ext{lvl}"]["_days"] = len(items)
    print(f"ext{lvl}", f"{time.time() - t0:.0f}s", {k: round(v["rmse"], 3) for k, v in results[f"ext{lvl}"].items() if not k.startswith("_")}, flush=True)

# ---- summaries over seeds
def group(name):
    return name.rsplit("_s", 1)[0]
for key, res in results.items():
    groups = {}
    for n, s in res.items():
        if n in NETS:
            groups.setdefault(group(n), []).append(s)
    for g, lst in groups.items():
        res[f"{g}_mean"] = {m: float(np.mean([x[m] for x in lst])) for m in lst[0] if isinstance(lst[0][m], float)}
        res[f"{g}_std"] = {m: float(np.std([x[m] for x in lst])) for m in lst[0] if isinstance(lst[0][m], float)}

os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(dict(results=results, runs=list(NETS), test_days=len(test_t),
               ridge_coef={f"{k[0]}_{k[1]}": r.coef_.round(4).tolist() for k, r in _RIDGES.items()}),
          open(a.out, "w"), indent=1)
np.savez_compressed("results/examples.npz", **{f"{k}__{kk}": vv for k, v in examples.items() for kk, vv in v.items()})
np.save("results/clim.npy", clim)
print("saved", a.out, f"{time.time() - t0:.0f}s")
