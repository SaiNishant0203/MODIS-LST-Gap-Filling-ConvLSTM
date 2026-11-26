## Data

| Layer | Product | Native resolution | How it is used |
|---|---|---|---|
| Land surface temperature, daily | MODIS Terra **MOD11A1 v6.1**, `LST_Day_1km` (≈ 10:30 local time) | 1 km | target and input |
| NDVI, monthly mean | MODIS **MOD13Q1** | 250 m | input (vegetation) |
| NDBI, monthly median | MODIS **MCD43A4** bands 7 and 2 | 500 m | input (built-up area) |
| Elevation | **SRTMGL1_003** | 30 m | input (terrain) |
| Day of year | from the date | – | input (season) |

* Area: 77.986–78.986° E, 16.885–17.885° N (1° × 1° around Hyderabad), UTM 44N (EPSG:32644),
  109 × 114 pixels of 1 km.
* LST quality filter: `QC_Day` bits 0–1 ≤ 1 (good or "other" quality). Days with no image are empty.
* All layers were exported from Google Earth Engine with the notebook in
  [`notebooks/01_data_preparation_earth_engine.ipynb`](notebooks/01_data_preparation_earth_engine.ipynb)
  (written by U. V. Rohith). [`src/prep_data.py`](src/prep_data.py) averages NDVI, NDBI and DEM onto the
  1 km LST grid. The Earth Engine exports clip a lon/lat rectangle inside a UTM grid, so their corners
  are stored as 0; these are treated as missing and filled from the nearest valid pixel.
* Raw rasters (≈ 1.5 GB) are not in git. Put them in `data/raw/` as listed at the top of `src/prep_data.py`.

## Method

**Network** ([`src/model.py`](src/model.py)): the input is the last *T* = 10 days, each with six layers
(LST with gaps set to the training mean, a mask of observed pixels, NDVI, NDBI, standardised elevation,
scaled day of year). Two ConvLSTM layers (32 and 16 filters, 3 × 3) each followed by batch normalisation
and dropout (0.15, 0.10), a 1 × 1 convolution, and a skip connection that adds the last input LST frame.
71,729 parameters (198,705 with 5 × 5 kernels).

<img src="figures/architecture.png" width="360" alt="ConvLSTM architecture">

**Artificial gaps** ([`src/common.py`](src/common.py)), applied to fully clear days so the truth is known:

* *random* – each pixel of the target day hidden with probability *p*;
* *block* – 4–8 px rectangles until *p* of the target day is covered;
* *streak* – a share *p* of pixels hidden for 3–8 consecutive days that include the target day;
* *full scene* – the whole target day hidden, plus each other day with probability *p*.

**Training** ([`src/train.py`](src/train.py)) follows the paper: 32 × 32 patches with flips and mild
noise; curriculum (epochs 1–8: 10 % random and streak gaps; 9–16: 25 %, block and full-scene gaps from
epoch 10; 17–25: 30–50 %); loss = masked MSE on hidden pixels + 0.2 × (1 − SSIM); Adam 1e-3;
learning-rate halving on plateau and early stopping (patience 5) from the last curriculum stage on.
Every variant is trained with three seeds.

**Splits (by year, so no test day is ever used in training)**

| Set | Days |
|---|---|
| Training targets | fully clear days, 2001–2015 |
| Validation | fully clear days, 2016 (25 % gaps of all four types) |
| Test A – artificial gaps | fully clear days, 2018–2020 |
| Test B – real clouds | 2017: each day's observed pixels are hidden with the real cloud mask of another 2017 day |
| Test C – team test set | 2021–2025 with 10 / 20 / 30 % artificial gaps (`positions_*.npy`, `true_values_*.npy`) |

**Baselines** ([`src/evaluate.py`](src/evaluate.py)) see the same hidden pixels:
temporal mean (per-pixel 2001–2015 mean within ±7 days of the day of year), spatial mean (mean of the
visible pixels that day), linear interpolation in time (past and future days), and ridge regression on
8 spatial + 2 temporal neighbours (fitted on training days with the same gap type and rate as each test).
Interpolation and ridge use the **next** day as well; the ConvLSTM only sees past days.

## Reproduce

```bash
pip install -r requirements.txt            # torch: use the CUDA wheel for your GPU
python src/prep_data.py                    # build data/cube.npz from data/raw/
bash scripts/run_all.sh                    # train 9 models, evaluate, make figures (~40 min on one GPU)
python scripts/results_tables.py rmse      # markdown table of results
```

The poster is built from the same result files:

```powershell
cd poster; python build_poster.py; powershell -File render.ps1 InGARSS2026_Poster_ID248.pptx render
```

## Repository layout

```
src/            data preparation, model, training, evaluation, figures
notebooks/      Earth Engine export and data-set preparation (U. V. Rohith)
scripts/        run_all.sh (whole pipeline), results_tables.py (tables + README.md)
results/        metrics.json, data facts, arrays behind the figures
runs/           trained weights (best.pt) and training logs for all 12 runs
figures/        every figure in this README and on the poster
poster/         poster build script, text, template, final .pptx / .pdf / preview
paper/          camera-ready paper and its LaTeX source
docs/           readme/ (README sources)
```

`README.md` is generated: edit `docs/readme/template.md` and run `python scripts/results_tables.py readme`.

## Team

Pratapani Sai Nishant, Sai Akhil Nistala, Uppucharla Venkata Rohith and Shruti Upadhyaya,
Department of Civil Engineering, IIT Hyderabad.

MODIS and SRTM data: NASA / USGS LP DAAC, accessed through Google Earth Engine.
