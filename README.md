# Filling cloud gaps in MODIS land surface temperature over Hyderabad with a ConvLSTM

Code, data pipeline, results and poster for the InGARSS 2026 paper

> **Spatio-Temporal Reconstruction of MODIS Land Surface Temperature over Hyderabad Using Convolutional LSTM**<br>
> Pratapani Sai Nishant, Sai Akhil Nistala, Uppucharla Venkata Rohith, Shruti Upadhyaya<br>
> Department of Civil Engineering, IIT Hyderabad · IEEE InGARSS 2026, Hyderabad, 1–4 December 2026 · paper ID 248
> · [camera-ready PDF](paper/InGARSS_2026_Final.pdf) · [poster](poster/InGARSS2026_Poster_ID248.pdf)

![A clear 2017 day hidden with a real cloud mask and filled by ConvLSTM and ridge regression](figures/example_real2017_clear.png)
*13 March 2017. A real cloud mask from another day hides the eastern part of a clear scene (b).
The ConvLSTM (c) fills it with 0.83 °C RMSE; ridge regression (d) with 2.26 °C. (e, f) absolute errors.*

## In short

* Clouds hide about half of the MODIS view over Hyderabad: **51.5%** of daily pixels are missing
  in 2001–2020, and **90%** in June–September.
* A small ConvLSTM (71,729 parameters) that reads the last 10 days of LST plus NDVI, NDBI, elevation and
  day of year fills **artificial gaps of every type better than four classical methods**: it beats the best
  classical method in all 12 tests on held-out 2018–2020 days and at all 3 levels of the team's 2021–2025 test set.
* With **real cloud masks** (2017) the picture splits. On clear days the ConvLSTM is clearly best
  (**1.60 °C vs 2.07 °C** for ridge). On days that already had clouds it is **2.2 °C too warm**
  and a plain spatial mean wins. The model learned only from clear days, so it fills in clear-sky temperatures.
* **Follow-up (not in the paper):** also training on partly cloudy days, with real cloud masks, cuts the cloudy-day warm bias from +2.2 to +0.6 °C and makes it the best method on all 2017 days (2.18 °C vs 2.46 °C for the spatial mean), at a small cost on clean artificial gaps (random 25 %: 0.52 → 0.60 °C).

## Why: half of the data is missing

![Missing pixels per day and per month](figures/missing_data.png)

Every day is one 109 × 114 pixel image (1 km). Dark blue days are fully cloudy. Of 7,305 days in 2001–2020,
**2,083** have no valid pixel at all and only **1,089** are completely clear.

## Study area and data

| | |
|---|---|
| ![Study area](figures/study_area.jpg) | ![LST and missing pixels on 4 June 2020](figures/lst_4june2020.jpg) |

![Inputs: mean LST, NDVI, NDBI and elevation](figures/inputs.png)

### Data sources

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

![The four artificial gap types](figures/gap_types.png)

## Results

All numbers are RMSE in °C on hidden pixels whose true value is known; ConvLSTM values are the mean ± s.d.
of three training runs. Bold = best in the row.

![Summary of results](figures/rmse_summary.png)

| Test | Temporal mean | Spatial mean | Linear interp. | Ridge (8+2 neighbours) | ConvLSTM, LST + mask | **ConvLSTM, 6 inputs (paper)** | ConvLSTM, 6 inputs, 5×5 | Follow-up: + cloudy-day training |
|---|---|---|---|---|---|---|---|---|
| Random 10% | 2.76 | 2.17 | 2.76 | 0.58 | 0.52 ±0.01 | **0.50 ±0.02** | 0.58 ±0.03 | 0.60 ±0.07 |
| Random 25% | 2.75 | 2.18 | 2.76 | 0.83 | 0.53 ±0.03 | **0.52 ±0.02** | 0.56 ±0.03 | 0.60 ±0.08 |
| Random 50% | 2.75 | 2.17 | 2.76 | 1.32 | 0.63 ±0.09 | 0.64 ±0.05 | **0.60 ±0.02** | 0.68 ±0.10 |
| Block 10% | 2.73 | 2.21 | 2.74 | 1.79 | 1.09 ±0.12 | 1.04 ±0.04 | **0.76 ±0.02** | 1.04 ±0.10 |
| Block 25% | 2.74 | 2.15 | 2.76 | 1.86 | 1.17 ±0.12 | 1.11 ±0.04 | **0.83 ±0.03** | 1.12 ±0.10 |
| Block 50% | 2.74 | 2.17 | 2.75 | 1.96 | 1.31 ±0.11 | 1.23 ±0.04 | **1.01 ±0.04** | 1.26 ±0.09 |
| Streak 10% | 2.75 | 2.18 | 2.69 | 0.57 | 0.52 ±0.01 | **0.51 ±0.01** | 0.60 ±0.02 | 0.62 ±0.07 |
| Streak 25% | 2.75 | 2.17 | 2.68 | 0.77 | 0.53 ±0.02 | **0.52 ±0.02** | 0.57 ±0.02 | 0.62 ±0.08 |
| Streak 50% | 2.76 | 2.17 | 2.69 | 1.20 | 0.63 ±0.09 | 0.63 ±0.05 | **0.61 ±0.01** | 0.68 ±0.09 |
| Full scene 10% | 2.75 | 4.04 | 2.76 | 2.21 | 1.83 ±0.06 | **1.67 ±0.05** | 1.76 ±0.04 | 1.87 ±0.09 |
| Full scene 24% | 2.75 | 3.76 | 2.64 | 2.22 | 1.93 ±0.06 | **1.76 ±0.05** | 1.84 ±0.03 | 1.92 ±0.09 |
| Full scene 50% | 2.75 | 4.15 | 2.59 | 2.35 | 2.32 ±0.06 | **1.93 ±0.05** | 1.98 ±0.02 | 2.14 ±0.16 |
| 2017, real cloud masks (all days) | 3.03 | 2.46 | 3.57 | 3.14 | 2.87 ±0.12 | 2.95 ±0.04 | 2.97 ±0.09 | **2.18 ±0.11** |
| 2017, clear days | 2.63 | 2.37 | 3.03 | 2.07 | 1.64 ±0.09 | **1.60 ±0.03** | 1.62 ±0.03 | 1.67 ±0.01 |
| 2017, cloudy days | 3.23 | 2.51 | 3.82 | 3.57 | 3.34 ±0.14 | 3.45 ±0.05 | 3.48 ±0.11 | **2.40 ±0.14** |
| 2021–25 set, 10% | 4.51 | 2.17 | 2.99 | 1.20 | 1.09 ±0.06 | 1.14 ±0.09 | 1.16 ±0.11 | **1.00 ±0.10** |
| 2021–25 set, 20% | 4.51 | 2.17 | 2.98 | 1.55 | 1.12 ±0.05 | 1.20 ±0.11 | 1.18 ±0.10 | **1.04 ±0.10** |
| 2021–25 set, 30% | 4.51 | 2.17 | 2.99 | 1.95 | 1.17 ±0.05 | 1.29 ±0.12 | 1.22 ±0.09 | **1.08 ±0.10** |

### Every gap type and rate

![RMSE against gap rate](figures/rmse_by_gap_rate.png)

* The ConvLSTM error barely grows with the gap rate for random and streak gaps (0.50 → 0.64 °C from 10 % to
  50 %), while ridge regression doubles (0.58 → 1.32 °C) because its neighbours disappear.
* **Blocks** are the hardest artificial case for a 3 × 3 network, because the middle of a block is far from
  any visible pixel. 5 × 5 kernels cut the error by about a quarter (1.11 → 0.83 °C at 25 %).
* **Full scenes**: nothing of the day is visible. The ConvLSTM still beats ridge regression, which uses the
  next day as well, by 18–25 %.

![Block gaps](figures/example_block_25.png)
![Full scene](figures/example_full_24.png)

### Real clouds (2017): clear days vs cloudy days

2017 was never used for training. Each 2017 day's observed pixels are hidden with the real cloud mask of
another 2017 day, then scored.

| Test | Temporal mean | Spatial mean | Linear interp. | Ridge (8+2 neighbours) | ConvLSTM, LST + mask | **ConvLSTM, 6 inputs (paper)** | ConvLSTM, 6 inputs, 5×5 | Follow-up: + cloudy-day training |
|---|---|---|---|---|---|---|---|---|
| Random 10% | -1.29 | -0.00 | -1.39 | **-0.00** | -0.03 | +0.09 | -0.10 | +0.05 |
| Random 25% | -1.28 | +0.00 | -1.39 | **+0.00** | -0.04 | +0.09 | -0.08 | +0.06 |
| Random 50% | -1.28 | **+0.00** | -1.39 | +0.05 | -0.08 | +0.08 | -0.07 | +0.03 |
| Block 10% | -1.27 | +0.05 | -1.41 | -0.02 | -0.06 | +0.17 | **-0.01** | -0.11 |
| Block 25% | -1.28 | +0.06 | -1.41 | -0.04 | -0.07 | +0.18 | **-0.00** | -0.16 |
| Block 50% | -1.28 | +0.10 | -1.40 | **-0.02** | -0.08 | +0.19 | +0.04 | -0.24 |
| Streak 10% | -1.28 | -0.00 | -1.26 | **+0.00** | -0.02 | +0.09 | -0.11 | +0.07 |
| Streak 25% | -1.28 | -0.00 | -1.26 | **+0.00** | -0.03 | +0.10 | -0.08 | +0.08 |
| Streak 50% | -1.29 | **-0.00** | -1.27 | +0.05 | -0.06 | +0.11 | -0.03 | +0.05 |
| Full scene 10% | -1.28 | -1.90 | -1.46 | +0.08 | **-0.07** | +0.24 | +0.25 | -0.52 |
| Full scene 24% | -1.28 | -1.65 | -1.38 | +0.11 | **-0.07** | +0.23 | +0.24 | -0.38 |
| Full scene 50% | -1.28 | -1.97 | -1.15 | **+0.12** | -0.14 | +0.23 | +0.18 | -0.30 |
| 2017, real cloud masks (all days) | **-0.06** | -0.10 | -0.10 | +1.24 | +1.32 | +1.50 | +1.43 | +0.22 |
| 2017, clear days | -1.26 | -0.08 | -1.36 | **-0.05** | -0.07 | +0.11 | +0.08 | -0.50 |
| 2017, cloudy days | +0.56 | **-0.11** | +0.56 | +1.92 | +2.05 | +2.23 | +2.14 | +0.60 |
| 2021–25 set, 10% | +3.19 | **+0.00** | +0.01 | +0.49 | +0.30 | +0.45 | +0.33 | +0.32 |
| 2021–25 set, 20% | +3.19 | **+0.00** | +0.03 | +0.84 | +0.34 | +0.51 | +0.35 | +0.34 |
| 2021–25 set, 30% | +3.19 | **+0.00** | +0.05 | +1.23 | +0.40 | +0.59 | +0.37 | +0.37 |

*Bias = filled − true (°C).*

![Predicted vs true, 2017](figures/scatter_2017.png)

On the 65 clear days the ConvLSTM is the best method by a wide margin. On cloudy days the land that can
still be seen is cooler than on clear days (shade, wet soil), but the model only ever saw clear target days in
training, so it fills in clear-sky values. The same shows up through the monsoon at one city pixel:

![One pixel through 2017](figures/timeseries_2017.png)

and in whole monsoon scenes, where the fills also show stripe artefacts:

![Natural gaps in 2017, filled](figures/natural_gaps_2017.png)

### Do NDVI, NDBI, elevation and day of year help?

![Effect of the auxiliary layers](figures/aux_effect.png)

They help where whole areas are missing (full scenes 1.76 vs 1.93 °C, blocks 1.11 vs 1.17 °C), make no
difference for random and streak gaps, and do not help under real clouds.

### Follow-up: training on cloudy days too

If the warm bias comes from training only on clear days, training on cloudy days should remove it. The follow-up keeps everything the same (architecture, curriculum, 3 seeds) but draws half of every batch from partly cloudy training days (2001–2015). Those days are hidden with the real cloud mask of another day, and the loss is counted only on pixels that were actually observed (`python src/train.py --cloudy 0.5`). RMSE in °C, bias = filled − true:

| Test | Best classical | ConvLSTM, paper setup | ConvLSTM + cloudy-day training |
|---|---|---|---|
| Random 25 % | 0.83 (ridge) | **0.52 (bias +0.09)** | 0.60 (bias +0.06) |
| Block 25 % | 1.86 (ridge) | **1.11 (bias +0.18)** | 1.12 (bias -0.16) |
| Streak 25 % | 0.77 (ridge) | **0.52 (bias +0.10)** | 0.62 (bias +0.08) |
| Full scene 24 % | 2.22 (ridge) | **1.76 (bias +0.23)** | 1.92 (bias -0.38) |
| 2021–25 set, 20 % | 1.55 (ridge) | 1.20 (bias +0.51) | **1.04 (bias +0.34)** |
| 2017, all days | 2.46 (spatial mean) | 2.95 (bias +1.50) | **2.18 (bias +0.22)** |
| 2017, clear days | 2.07 (ridge) | **1.60 (bias +0.11)** | 1.67 (bias -0.50) |
| 2017, cloudy days | 2.51 (spatial mean) | 3.45 (bias +2.23) | **2.40 (bias +0.60)** |
| 2017, < 20 % cloud | 2.54 (spatial mean) | 3.14 (bias +2.03) | **2.25 (bias +0.42)** |
| 2017, 20–50 % cloud | **2.47 (spatial mean)** | 4.16 (bias +2.76) | 2.88 (bias +1.14) |
| 2017, 50–80 % cloud | **2.27 (spatial mean)** | 4.99 (bias +3.67) | 2.98 (bias +1.66) |

On cloudy days the bias shrinks from +2.2 to +0.6 °C, the model becomes the best method on all 2017 days and on the 2021–25 set, and it gives up a little accuracy on the clean, clear-day artificial tests. On heavily clouded days (more than 20 % cloud) the same-day spatial mean is still better, so there is room for a model that sees the whole scene, such as a U-Net encoder.

### Training

![Validation error during training](figures/training_curves.png)

The validation set holds all four gap types, so the error drops sharply at epoch 10, when the curriculum adds
block and full-scene gaps.

### Other metrics

<details><summary>R², Pearson r, SSIM and MAE for every test</summary>

**R²**

| Test | Temporal mean | Spatial mean | Linear interp. | Ridge (8+2 neighbours) | ConvLSTM, LST + mask | **ConvLSTM, 6 inputs (paper)** | ConvLSTM, 6 inputs, 5×5 | Follow-up: + cloudy-day training |
|---|---|---|---|---|---|---|---|---|
| Random 10% | 0.716 | 0.824 | 0.716 | 0.988 | 0.990 | **0.991** | 0.988 | 0.986 |
| Random 25% | 0.718 | 0.824 | 0.716 | 0.974 | 0.990 | **0.990** | 0.988 | 0.986 |
| Random 50% | 0.718 | 0.825 | 0.717 | 0.935 | 0.985 | 0.985 | **0.987** | 0.983 |
| Block 10% | 0.722 | 0.818 | 0.720 | 0.881 | 0.955 | 0.959 | **0.978** | 0.959 |
| Block 25% | 0.719 | 0.827 | 0.714 | 0.871 | 0.948 | 0.954 | **0.974** | 0.953 |
| Block 50% | 0.719 | 0.823 | 0.716 | 0.856 | 0.935 | 0.943 | **0.962** | 0.940 |
| Streak 10% | 0.719 | 0.823 | 0.732 | 0.988 | 0.990 | **0.990** | 0.987 | 0.986 |
| Streak 25% | 0.719 | 0.824 | 0.732 | 0.978 | 0.990 | **0.990** | 0.988 | 0.986 |
| Streak 50% | 0.717 | 0.824 | 0.731 | 0.946 | 0.985 | 0.985 | **0.986** | 0.982 |
| Full scene 10% | 0.718 | 0.392 | 0.717 | 0.819 | 0.876 | **0.897** | 0.885 | 0.869 |
| Full scene 24% | 0.718 | 0.474 | 0.740 | 0.817 | 0.862 | **0.884** | 0.874 | 0.862 |
| Full scene 50% | 0.718 | 0.360 | 0.751 | 0.794 | 0.800 | **0.861** | 0.854 | 0.829 |
| 2017, real cloud masks (all days) | 0.764 | 0.844 | 0.674 | 0.748 | 0.788 | 0.777 | 0.773 | **0.878** |
| 2017, clear days | 0.765 | 0.809 | 0.689 | 0.854 | 0.909 | **0.913** | 0.911 | 0.905 |
| 2017, cloudy days | 0.763 | 0.857 | 0.668 | 0.710 | 0.746 | 0.730 | 0.725 | **0.869** |
| 2021–25 set, 10% | 0.251 | 0.827 | 0.671 | 0.947 | 0.956 | 0.952 | 0.950 | **0.962** |
| 2021–25 set, 20% | 0.251 | 0.827 | 0.672 | 0.912 | 0.954 | 0.946 | 0.948 | **0.960** |
| 2021–25 set, 30% | 0.251 | 0.827 | 0.671 | 0.860 | 0.949 | 0.938 | 0.945 | **0.957** |

**Pearson r**

| Test | Temporal mean | Spatial mean | Linear interp. | Ridge (8+2 neighbours) | ConvLSTM, LST + mask | **ConvLSTM, 6 inputs (paper)** | ConvLSTM, 6 inputs, 5×5 | Follow-up: + cloudy-day training |
|---|---|---|---|---|---|---|---|---|
| Random 10% | 0.886 | 0.908 | 0.889 | 0.994 | 0.996 | **0.996** | 0.994 | 0.994 |
| Random 25% | 0.886 | 0.907 | 0.889 | 0.987 | 0.995 | **0.996** | 0.995 | 0.994 |
| Random 50% | 0.886 | 0.908 | 0.890 | 0.967 | 0.993 | 0.993 | **0.994** | 0.992 |
| Block 10% | 0.888 | 0.905 | 0.892 | 0.939 | 0.979 | 0.981 | **0.990** | 0.980 |
| Block 25% | 0.887 | 0.910 | 0.889 | 0.933 | 0.975 | 0.978 | **0.988** | 0.977 |
| Block 50% | 0.887 | 0.908 | 0.890 | 0.925 | 0.968 | 0.973 | **0.982** | 0.971 |
| Streak 10% | 0.886 | 0.907 | 0.891 | 0.994 | 0.996 | **0.996** | 0.994 | 0.993 |
| Streak 25% | 0.887 | 0.908 | 0.892 | 0.989 | 0.995 | **0.995** | 0.994 | 0.993 |
| Streak 50% | 0.886 | 0.908 | 0.891 | 0.973 | 0.993 | 0.993 | **0.993** | 0.991 |
| Full scene 10% | 0.886 | 0.737 | 0.893 | 0.905 | 0.939 | **0.951** | 0.948 | 0.939 |
| Full scene 24% | 0.886 | 0.771 | 0.902 | 0.904 | 0.932 | **0.944** | 0.943 | 0.932 |
| Full scene 50% | 0.886 | 0.723 | 0.895 | 0.892 | 0.899 | **0.931** | 0.931 | 0.914 |
| 2017, real cloud masks (all days) | 0.881 | 0.919 | 0.832 | 0.887 | 0.919 | 0.922 | 0.921 | **0.939** |
| 2017, clear days | 0.916 | 0.900 | 0.870 | 0.924 | 0.954 | **0.958** | 0.958 | 0.957 |
| 2017, cloudy days | 0.888 | 0.926 | 0.832 | 0.891 | 0.922 | 0.926 | 0.923 | **0.939** |
| 2021–25 set, 10% | 0.798 | 0.909 | 0.828 | 0.977 | 0.981 | 0.981 | 0.979 | **0.984** |
| 2021–25 set, 20% | 0.798 | 0.909 | 0.829 | 0.969 | 0.980 | 0.979 | 0.978 | **0.983** |
| 2021–25 set, 30% | 0.798 | 0.909 | 0.828 | 0.958 | 0.979 | 0.977 | 0.976 | **0.982** |

**SSIM** (whole reconstructed frame, only where the full true frame is known)

| Test | Temporal mean | Spatial mean | Linear interp. | Ridge (8+2 neighbours) | ConvLSTM, LST + mask | **ConvLSTM, 6 inputs (paper)** | ConvLSTM, 6 inputs, 5×5 | Follow-up: + cloudy-day training |
|---|---|---|---|---|---|---|---|---|
| Random 10% | 0.745 | 0.812 | 0.731 | 0.979 | 0.980 | **0.980** | 0.974 | 0.975 |
| Random 25% | 0.604 | 0.664 | 0.589 | 0.902 | 0.953 | **0.954** | 0.948 | 0.942 |
| Random 50% | 0.512 | 0.516 | 0.506 | 0.716 | 0.895 | 0.893 | **0.903** | 0.879 |
| Block 10% | 0.874 | 0.883 | 0.872 | 0.903 | 0.953 | 0.957 | **0.971** | 0.954 |
| Block 25% | 0.732 | 0.736 | 0.729 | 0.775 | 0.889 | 0.897 | **0.927** | 0.888 |
| Block 50% | 0.597 | 0.545 | 0.601 | 0.618 | 0.802 | 0.817 | **0.853** | 0.792 |
| Streak 10% | 0.745 | 0.813 | 0.704 | 0.979 | 0.980 | **0.980** | 0.973 | 0.973 |
| Streak 25% | 0.604 | 0.664 | 0.511 | 0.909 | **0.952** | 0.952 | 0.945 | 0.938 |
| Streak 50% | 0.512 | 0.515 | 0.373 | 0.705 | 0.887 | 0.887 | **0.895** | 0.870 |
| Full scene 10% | 0.694 | 0.370 | 0.732 | 0.724 | 0.829 | **0.836** | 0.831 | 0.813 |
| Full scene 24% | 0.694 | 0.371 | 0.734 | 0.725 | 0.821 | **0.828** | 0.825 | 0.806 |
| Full scene 50% | 0.694 | 0.370 | 0.747 | 0.713 | 0.773 | **0.788** | 0.786 | 0.772 |
| 2017, real cloud masks (all days) | 0.782 | 0.659 | 0.759 | 0.802 | 0.895 | 0.901 | **0.904** | 0.886 |
| 2017, clear days | 0.782 | 0.659 | 0.759 | 0.802 | 0.895 | 0.901 | **0.904** | 0.886 |

**MAE (°C)**

| Test | Temporal mean | Spatial mean | Linear interp. | Ridge (8+2 neighbours) | ConvLSTM, LST + mask | **ConvLSTM, 6 inputs (paper)** | ConvLSTM, 6 inputs, 5×5 | Follow-up: + cloudy-day training |
|---|---|---|---|---|---|---|---|---|
| Random 10% | 2.15 | 1.61 | 2.20 | 0.40 | 0.39 | **0.38** | 0.43 | 0.43 |
| Random 25% | 2.14 | 1.62 | 2.20 | 0.59 | 0.39 | **0.38** | 0.42 | 0.44 |
| Random 50% | 2.15 | 1.61 | 2.20 | 0.97 | 0.47 | 0.48 | **0.45** | 0.50 |
| Block 10% | 2.13 | 1.62 | 2.18 | 1.31 | 0.80 | 0.76 | **0.56** | 0.75 |
| Block 25% | 2.13 | 1.59 | 2.20 | 1.38 | 0.86 | 0.82 | **0.61** | 0.81 |
| Block 50% | 2.13 | 1.61 | 2.19 | 1.49 | 0.98 | 0.92 | **0.74** | 0.92 |
| Streak 10% | 2.14 | 1.62 | 2.06 | 0.40 | 0.39 | **0.38** | 0.45 | 0.45 |
| Streak 25% | 2.14 | 1.61 | 2.07 | 0.54 | 0.39 | **0.39** | 0.43 | 0.45 |
| Streak 50% | 2.15 | 1.61 | 2.07 | 0.86 | 0.47 | 0.47 | **0.45** | 0.50 |
| Full scene 10% | 2.15 | 3.11 | 2.19 | 1.73 | 1.45 | **1.31** | 1.38 | 1.45 |
| Full scene 24% | 2.15 | 2.95 | 2.11 | 1.74 | 1.51 | **1.37** | 1.44 | 1.49 |
| Full scene 50% | 2.15 | 3.17 | 2.01 | 1.83 | 1.79 | **1.51** | 1.55 | 1.66 |
| 2017, real cloud masks (all days) | 2.38 | 1.87 | 2.79 | 2.39 | 2.03 | 2.09 | 2.05 | **1.57** |
| 2017, clear days | 2.03 | 1.80 | 2.50 | 1.57 | 1.24 | 1.21 | **1.20** | 1.23 |
| 2017, cloudy days | 2.57 | 1.91 | 2.94 | 2.82 | 2.45 | 2.56 | 2.50 | **1.75** |
| 2021–25 set, 10% | 3.57 | 1.60 | 2.31 | 0.71 | 0.68 | 0.71 | 0.74 | **0.66** |
| 2021–25 set, 20% | 3.57 | 1.60 | 2.30 | 1.01 | 0.70 | 0.75 | 0.74 | **0.68** |
| 2021–25 set, 30% | 3.57 | 1.60 | 2.30 | 1.36 | 0.74 | 0.82 | 0.77 | **0.71** |

</details>

## Poster

[![Poster](poster/poster_preview.png)](poster/InGARSS2026_Poster_ID248.pdf)

`poster/InGARSS2026_Poster_ID248.pptx` is built on the official InGARSS 2026 A0 template by
`poster/build_poster.py`; all numbers on it are read from `results/metrics.json`.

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

## Citation

```bibtex
@inproceedings{nishant2026convlstm,
  title     = {Spatio-Temporal Reconstruction of {MODIS} Land Surface Temperature over {Hyderabad} Using Convolutional {LSTM}},
  author    = {Pratapani Sai Nishant and Sai Akhil Nistala and Uppucharla Venkata Rohith and Shruti Upadhyaya},
  booktitle = {IEEE India Geoscience and Remote Sensing Symposium (InGARSS)},
  address   = {Hyderabad, India},
  year      = {2026}
}
```
