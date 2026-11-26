"""Build one aligned data cube for the whole study.

Inputs  (data/raw/):
  LST_2001_2020.tif                 7305 daily bands, MOD11A1 LST_Day_1km in deg C, -9999 = missing
  LST_Full.tif                      1826 daily bands for 2021-2025 (same grid)
  aux/NDVI/NDVI_<year>_<month>.tif  monthly MOD13Q1 NDVI at 250 m
  aux/NDBI/NDBI_<year>_<month>.tif  monthly MCD43A4 NDBI at 500 m
  aux/DEM.tif                       SRTMGL1_003 at 30 m
Output  (data/cube.npz):
  lst   (9131, 114, 109) float32, NaN = missing
  dates (9131,) datetime64[D]
  ndvi, ndbi (300, 114, 109) float32 -- one map per month, 2001-01 .. 2025-12
  dem   (114, 109) float32
All auxiliary layers are averaged onto the 1 km LST grid (EPSG:32644).
Monthly NDVI/NDBI pixels that are empty (cloud) are filled with the long-term
mean of the same calendar month at that pixel.
"""
import argparse, os, re, json
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

p = argparse.ArgumentParser()
p.add_argument("--raw", default="data/raw")
p.add_argument("--out", default="data/cube.npz")
a = p.parse_args()

def read_lst(path):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        nod = src.nodata if src.nodata is not None else -9999
        desc = src.descriptions
        prof = dict(transform=src.transform, crs=src.crs, height=src.height, width=src.width)
    arr[arr == nod] = np.nan
    arr[arr < -100] = np.nan
    dates = []
    for d in desc:
        m = re.search(r"(\d{4})_(\d{2})_(\d{2})$", d)
        dates.append(np.datetime64(f"{m.group(1)}-{m.group(2)}-{m.group(3)}"))
    return arr, np.array(dates, dtype="datetime64[D]"), prof

lst1, d1, prof = read_lst(os.path.join(a.raw, "LST_2001_2020.tif"))
lst2, d2, prof2 = read_lst(os.path.join(a.raw, "LST_Full.tif"))
assert prof["transform"] == prof2["transform"] and prof["crs"] == prof2["crs"]
lst = np.concatenate([lst1, lst2]); dates = np.concatenate([d1, d2])
assert np.all(np.diff(dates).astype(int) == 1), "dates are not consecutive"
H, W = prof["height"], prof["width"]
print("LST", lst.shape, dates[0], dates[-1])

from scipy import ndimage

def fill_nearest(arr):
    """Fill NaN pixels with the value of the nearest valid pixel."""
    bad = np.isnan(arr)
    if not bad.any() or bad.all():
        return arr
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return arr[tuple(idx)]

def to_grid(path, resampling=Resampling.average):
    """Average a finer raster onto the 1 km LST grid.
    The Earth Engine exports clip a lon/lat rectangle inside a UTM grid, so the
    corners outside that rectangle are stored as exact 0 with no nodata flag.
    Those zeros are treated as missing."""
    dst = np.full((H, W), np.nan, np.float32)
    with rasterio.open(path) as src:
        srcarr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            srcarr[srcarr == src.nodata] = np.nan
        srcarr[srcarr == 0] = np.nan
        reproject(srcarr, dst, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
    return dst

months = [(y, m) for y in range(2001, 2026) for m in range(1, 13)]
def monthly(kind):
    out = np.full((len(months), H, W), np.nan, np.float32)
    for i, (y, m) in enumerate(months):
        f = os.path.join(a.raw, "aux", kind, f"{kind}_{y}_{m}.tif")
        if os.path.exists(f):
            out[i] = to_grid(f)
    raw_missing = float(np.isnan(out).mean())
    # fill empty pixels with the same-calendar-month mean at that pixel, then the map mean
    for m in range(12):
        clim = np.nanmean(out[m::12], axis=0)
        for i in range(m, len(months), 12):
            bad = np.isnan(out[i]); out[i][bad] = clim[bad]
    for i in range(len(months)):
        out[i] = fill_nearest(out[i])
    print(kind, "raw missing share %.3f" % raw_missing, "range", np.nanmin(out), np.nanmax(out))
    return out, raw_missing

ndvi, ndvi_miss = monthly("NDVI")
ndbi, ndbi_miss = monthly("NDBI")
dem = to_grid(os.path.join(a.raw, "aux", "DEM.tif"))
dem_edge = int(np.isnan(dem).sum())
dem = fill_nearest(dem)
print("DEM range", np.nanmin(dem), np.nanmax(dem), "edge pixels filled:", dem_edge)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez(a.out, lst=lst, dates=dates, ndvi=ndvi, ndbi=ndbi, dem=dem)

# ---- facts used in the poster / README -------------------------------------------
yrs = dates.astype("datetime64[Y]").astype(int) + 1970
miss_day = np.isnan(lst).reshape(len(lst), -1).mean(1) * 100
facts = {}
for name, sel in {"2001-2020": yrs <= 2020, "2001-2025": yrs <= 2025, "2017": yrs == 2017}.items():
    md = miss_day[sel]
    facts[name] = dict(days=int(sel.sum()), mean_missing=round(float(md.mean()), 2),
                       clear_days=int((md == 0).sum()), fully_missing_days=int((md == 100).sum()))
mon = dates.astype("datetime64[M]").astype(int) % 12
s = yrs <= 2020
facts["monthly_missing_2001_2020"] = [round(float(miss_day[s & (mon == m)].mean()), 1) for m in range(12)]
facts["monsoon_missing_2001_2020"] = round(float(miss_day[s & (mon >= 5) & (mon <= 8)].mean()), 1)
v = lst[yrs <= 2020]
facts["lst_range_2001_2020"] = [round(float(np.nanmin(v)), 2), round(float(np.nanmax(v)), 2)]
facts["lst_mean_2001_2020"] = round(float(np.nanmean(v)), 2)
facts["aux_raw_missing"] = dict(ndvi=round(ndvi_miss, 4), ndbi=round(ndbi_miss, 4))
facts["dem_range_m"] = [round(float(np.nanmin(dem)), 1), round(float(np.nanmax(dem)), 1)]
os.makedirs("results", exist_ok=True)
json.dump(facts, open("results/data_facts.json", "w"), indent=1)
print(json.dumps(facts, indent=1))
