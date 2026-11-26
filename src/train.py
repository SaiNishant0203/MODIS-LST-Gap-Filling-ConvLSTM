"""Train the ConvLSTM with artificial gaps and a curriculum (paper Sec. III-C).

python src/train.py --aux 1 --seed 0 --out runs/aux_s0
  --aux 1 : 6 input channels (LST, mask, NDVI, NDBI, DEM, DOY)
  --aux 0 : 2 input channels (LST, mask)

Curriculum (paper): epochs 1-8 10% gaps (random + streak); epochs 9-16 25%;
block and full-scene gaps from epoch 10; epochs 17-25 30-50% gaps.
Loss: masked MSE on hidden pixels + 0.2 * (1 - SSIM). Adam 1e-3,
ReduceLROnPlateau(0.5, patience 3), early stopping (patience 5) on validation RMSE.
Training samples are 32x32 patches; validation and testing use full frames.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import Cube, T, F, TRAIN_YEARS, VAL_YEARS, gap_mask, window, model_input
from model import GapConvLSTM, n_params, ssim_loss

ap = argparse.ArgumentParser()
ap.add_argument("--aux", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--kernel", type=int, default=3)
ap.add_argument("--min_epochs", type=int, default=17)
ap.add_argument("--cloudy", type=float, default=0.0,
                help="follow-up experiment (not in the paper): share of each batch drawn from partly cloudy "
                     "days, hidden with real cloud masks of other days")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = "cuda"

cube = Cube()
train_t = cube.targets(TRAIN_YEARS)
val_t = cube.targets(VAL_YEARS)
print(f"train targets {len(train_t)}, val targets {len(val_t)}, mu {cube.mu:.2f} sd {cube.sd:.2f}", flush=True)
tr_all = np.where((cube.year >= TRAIN_YEARS[0]) & (cube.year <= TRAIN_YEARS[1]))[0]
tr_all = tr_all[(tr_all >= T - 1) & (tr_all < cube.N - F)]
cloudy_t = tr_all[(cube.miss[tr_all] > 0) & (cube.miss[tr_all] <= 0.8)]
donors = tr_all[(cube.miss[tr_all] >= 0.2) & (cube.miss[tr_all] <= 0.8)]
if a.cloudy:
    print(f"cloudy targets {len(cloudy_t)}, donor masks {len(donors)}", flush=True)

def curriculum(ep):
    if ep <= 8:
        return ["random", "streak"], (0.10, 0.10)
    if ep <= 16:
        kinds = ["random", "streak"] + (["block", "full"] if ep >= 10 else [])
        return kinds, (0.25, 0.25)
    return ["random", "streak", "block", "full"], (0.30, 0.50)

P = 32
def make_batch(ep):
    kinds, (lo, hi) = curriculum(ep)
    X, Y, M, C = [], [], [], []
    for _ in range(a.batch):
        cloudy = a.cloudy > 0 and rng.random() < a.cloudy
        t = int(rng.choice(cloudy_t if cloudy else train_t))
        y0 = int(rng.integers(0, cube.H - P + 1)); x0 = int(rng.integers(0, cube.W - P + 1))
        win = window(cube, t, y0, x0, P, P)
        if cloudy:      # real cloud mask of another day; score only pixels that were really observed
            donor = np.isnan(cube.lst[int(rng.choice(donors)), y0:y0 + P, x0:x0 + P])
            hide = gap_mask("cloud", 0, win.shape, rng, donor=donor)
            hide[T - 1] &= np.isfinite(win[T - 1])
        else:
            kind = kinds[rng.integers(len(kinds))]
            hide = gap_mask(kind, rng.uniform(lo, hi), win.shape, rng)
        obs = np.where(hide, np.nan, win)
        x = model_input(cube, t, obs, y0, x0, aux=bool(a.aux))
        truth = np.nan_to_num((win[T - 1] - cube.mu) / cube.sd)
        if rng.random() < 0.5:                       # flips
            x = x[..., ::-1]; truth = truth[:, ::-1]; hide = hide[..., ::-1]
        if rng.random() < 0.5:
            x = x[..., ::-1, :]; truth = truth[::-1, :]; hide = hide[..., ::-1, :]
        x = x.copy(); x[:, 0] += (rng.normal(0, 0.02, x[:, 0].shape) * x[:, 1]).astype(np.float32)  # mild noise
        X.append(x); Y.append(truth.copy()); M.append(hide[T - 1].copy()); C.append(not cloudy)
    return (torch.from_numpy(np.stack(X)).to(dev), torch.from_numpy(np.stack(Y)).to(dev),
            torch.from_numpy(np.stack(M)).to(dev), torch.tensor(C, device=dev))

# fixed validation set: full frames, 25% gaps of all four kinds
vrng = np.random.default_rng(1234)
VX, VY, VM = [], [], []
for i, t in enumerate(val_t):
    win = window(cube, int(t))
    kind = ["random", "block", "streak", "full"][i % 4]
    hide = gap_mask(kind, 0.25, win.shape, vrng)
    obs = np.where(hide, np.nan, win)
    VX.append(model_input(cube, int(t), obs, aux=bool(a.aux)))
    VY.append(win[T - 1]); VM.append(hide[T - 1])
VX = torch.from_numpy(np.stack(VX)); VY = np.stack(VY); VM = np.stack(VM)

def validate(net):
    net.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(VX), 16):
            preds.append(net(VX[i:i + 16].to(dev)).cpu().numpy())
    p = np.concatenate(preds) * cube.sd + cube.mu
    net.train()
    return float(np.sqrt(((p - VY)[VM] ** 2).mean()))

net = GapConvLSTM(cin=6 if a.aux else 2, k=a.kernel).to(dev)
print("parameters:", n_params(net), flush=True)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
best, bad, hist = 1e9, 0, []
t0 = time.time()
for ep in range(1, a.epochs + 1):
    tl = []
    for _ in range(a.steps):
        x, y, m, clear = make_batch(ep)
        pred = net(x)
        mse = ((pred - y) ** 2)[m].mean()
        # SSIM needs the full true frame, which only clear target days have
        loss = mse + 0.2 * ssim_loss(pred[clear], y[clear]) if clear.any() else mse
        opt.zero_grad(); loss.backward(); opt.step()
        tl.append(float(loss.detach()))
    v = validate(net)
    # The validation set always holds all four gap types at 25 %, so it only becomes a
    # fair yardstick once the curriculum has introduced them. LR reduction and early
    # stopping start at the final curriculum stage; checkpoints are kept from epoch 10.
    if ep >= a.min_epochs:
        sched.step(v)
    hist.append(dict(epoch=ep, train_loss=float(np.mean(tl)), val_rmse=v, lr=opt.param_groups[0]["lr"],
                     stage=curriculum(ep)[1][0], minutes=(time.time() - t0) / 60))
    print(json.dumps(hist[-1]), flush=True)
    if ep >= 10 and v < best - 1e-4:
        best, bad = v, 0
        torch.save(net.state_dict(), os.path.join(a.out, "best.pt"))
    elif ep >= a.min_epochs:
        bad += 1
    if ep >= a.min_epochs and bad >= 5:
        print("early stop", flush=True); break
json.dump(dict(args=vars(a), params=n_params(net), best_val_rmse=best, history=hist, mu=cube.mu, sd=cube.sd),
          open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
print("done, best val RMSE", best, flush=True)
