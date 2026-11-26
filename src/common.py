"""Shared pieces: data loading, leak-free splits, artificial gaps, model inputs, metrics.

Splits are made by year, so no day used for testing is ever seen in training:
  train targets : fully clear days 2001-2015
  validation    : fully clear days 2016
  test (synthetic gaps)  : fully clear days 2018-2020
  test (real gaps)       : year 2017, scored by hiding observed pixels with real cloud
                           masks taken from other 2017 days
  external test          : the 2021-2025 artificial-gap set prepared by the team
For a target day t the network sees days t-T+1 .. t (T = 10). Baselines that use
future days (linear interpolation, ridge) may also see t+1 .. t+F.
"""
import numpy as np

T = 10          # sequence length (past days incl. the target day)
F = 10          # future days visible to interpolation-type baselines
TRAIN_YEARS = (2001, 2015)
VAL_YEARS = (2016, 2016)
TEST_YEARS = (2018, 2020)
REAL_YEAR = 2017

class Cube:
    def __init__(self, path="data/cube.npz"):
        z = np.load(path)
        self.lst = z["lst"].astype(np.float32)            # (N, H, W), NaN = missing
        self.dates = z["dates"].astype("datetime64[D]")
        self.ndvi = z["ndvi"].astype(np.float32)          # (300, H, W) monthly
        self.ndbi = z["ndbi"].astype(np.float32)
        self.dem = z["dem"].astype(np.float32)
        self.N, self.H, self.W = self.lst.shape
        self.year = self.dates.astype("datetime64[Y]").astype(int) + 1970
        mon = self.dates.astype("datetime64[M]").astype(int)
        self.month_idx = mon - (2001 - 1970) * 12          # 0 = Jan 2001
        self.doy = (self.dates - self.dates.astype("datetime64[Y]")).astype(int) + 1
        self.miss = np.isnan(self.lst).reshape(self.N, -1).mean(1)
        self.clear = self.miss == 0
        tr = (self.year >= TRAIN_YEARS[0]) & (self.year <= TRAIN_YEARS[1])
        obs = self.lst[tr]
        self.mu = float(np.nanmean(obs)); self.sd = float(np.nanstd(obs))
        self.dem_mu = float(self.dem.mean()); self.dem_sd = float(self.dem.std())
        self._clim = None

    def targets(self, years, clear=True):
        idx = np.where((self.year >= years[0]) & (self.year <= years[1]))[0]
        if clear:
            idx = idx[self.clear[idx]]
        return idx[(idx >= T - 1) & (idx < self.N - F)]

    @property
    def clim(self):
        """Per-pixel climatology from training years: mean of observed LST within
        +-7 days of each day-of-year. Shape (367, H, W), index = DOY."""
        if self._clim is None:
            tr = np.where((self.year >= TRAIN_YEARS[0]) & (self.year <= TRAIN_YEARS[1]))[0]
            s = np.zeros((367, self.H, self.W)); n = np.zeros((367, self.H, self.W))
            for i in tr:
                v = self.lst[i]; ok = ~np.isnan(v)
                for d in range(self.doy[i] - 7, self.doy[i] + 8):
                    dd = (d - 1) % 366 + 1
                    s[dd][ok] += v[ok]; n[dd][ok] += 1
            c = np.where(n > 0, s / np.maximum(n, 1), np.nan)
            for d in range(1, 367):
                bad = np.isnan(c[d]); c[d][bad] = np.nanmean(c[d])
            c[0] = c[1]
            self._clim = c.astype(np.float32)
        return self._clim

# ----------------------------------------------------------------------------- gaps
def gap_mask(kind, rate, shape, rng, donor=None):
    """Return a boolean 'hide' mask of shape (T+F, h, w) for one sample.
    Index T-1 is the target day. Only the target day is scored.
      random : each target pixel hidden with probability `rate`
      block  : 4-8 px rectangles on the target day until `rate` is covered
      streak : pixels chosen with probability `rate`; each is hidden for 3-8
               consecutive days that include the target day
      full   : the whole target day is hidden, and every other day in the
               window is hidden with probability `rate`
      cloud  : the target day is hidden with a real cloud mask (`donor`)
    """
    L, h, w = shape
    hide = np.zeros(shape, bool)
    t = T - 1
    if kind == "random":
        hide[t] = rng.random((h, w)) < rate
    elif kind == "block":
        m = np.zeros((h, w), bool); target = rate * h * w
        while m.sum() < target:
            bh, bw = rng.integers(4, 9, 2)
            y = rng.integers(0, max(1, h - bh + 1)); x = rng.integers(0, max(1, w - bw + 1))
            m[y:y + bh, x:x + bw] = True
        hide[t] = m
    elif kind == "streak":
        sel = rng.random((h, w)) < rate
        ys, xs = np.nonzero(sel)
        lens = rng.integers(3, 9, len(ys))
        before = (rng.random(len(ys)) * lens).astype(int)        # days before the target
        for y, x, ln, b in zip(ys, xs, lens, before):
            s = max(0, t - b); e = min(L, s + ln)
            hide[s:e, y, x] = True
    elif kind == "full":
        hide[t] = True
        days = rng.random(L) < rate; days[t] = True
        hide[days] = True
    elif kind == "cloud":
        hide[t] = donor
    else:
        raise ValueError(kind)
    return hide

# ----------------------------------------------------------------------------- inputs
def window(cube, t, y0=0, x0=0, h=None, w=None, lst=None):
    """Raw window of LST days t-T+1 .. t+F (NaN = real gap)."""
    h = h or cube.H; w = w or cube.W
    src = cube.lst if lst is None else lst
    return src[t - T + 1: t + F + 1, y0:y0 + h, x0:x0 + w].copy()

def model_input(cube, t, obs, y0=0, x0=0, aux=True):
    """Build the network input (T, C, h, w) from the observed window `obs`
    (already containing real and artificial gaps). Channels:
      0 LST (standardised, gaps = 0)   1 mask (1 = observed)
      2 NDVI  3 NDBI  4 DEM (standardised)  5 DOY (scaled to about -1..1)"""
    past = obs[:T]
    _, h, w = past.shape
    m = ~np.isnan(past)
    x_lst = np.where(m, (past - cube.mu) / cube.sd, 0.0)
    chans = [x_lst, m.astype(np.float32)]
    if aux:
        days = np.arange(t - T + 1, t + 1)
        mi = cube.month_idx[days]
        chans.append(cube.ndvi[mi, y0:y0 + h, x0:x0 + w])
        chans.append(cube.ndbi[mi, y0:y0 + h, x0:x0 + w])
        dem = (cube.dem[y0:y0 + h, x0:x0 + w] - cube.dem_mu) / cube.dem_sd
        chans.append(np.broadcast_to(dem, (T, h, w)))
        doy = (cube.doy[days] - 183.0) / 105.0
        chans.append(np.broadcast_to(doy[:, None, None], (T, h, w)))
    return np.stack(chans, 1).astype(np.float32)

# ----------------------------------------------------------------------------- metrics
def scores(pred, true):
    pred = np.asarray(pred, np.float64); true = np.asarray(true, np.float64)
    e = pred - true
    sst = ((true - true.mean()) ** 2).sum()
    return dict(n=int(len(true)), rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                bias=float(e.mean()), r2=float(1 - (e ** 2).sum() / sst) if sst > 0 else float("nan"),
                r=float(np.corrcoef(pred, true)[0, 1]) if len(true) > 2 else float("nan"))

def ssim_frame(pred, true):
    from skimage.metrics import structural_similarity
    rng = float(true.max() - true.min())
    return float(structural_similarity(true, pred, data_range=rng, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))
