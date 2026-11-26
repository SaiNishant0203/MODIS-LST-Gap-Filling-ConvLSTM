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

* Clouds hide about half of the MODIS view over Hyderabad: **{{MISS}}%** of daily pixels are missing
  in 2001–2020, and **{{MONSOON}}%** in June–September.
* A small ConvLSTM (71,729 parameters) that reads the last 10 days of LST plus NDVI, NDBI, elevation and
  day of year fills **artificial gaps of every type better than four classical methods**: it beats the best
  classical method in all 12 tests on held-out 2018–2020 days and at all 3 levels of the team's 2021–2025 test set.
* With **real cloud masks** (2017) the picture splits. On clear days the ConvLSTM is clearly best
  (**{{C17}} °C vs {{C17B}} °C** for ridge). On days that already had clouds it is **{{BIAS}} °C too warm**
  and a plain spatial mean wins. The model learned only from clear days, so it fills in clear-sky temperatures.
* {{FOLLOWUP_SHORT}}

## Why: half of the data is missing

![Missing pixels per day and per month](figures/missing_data.png)

Every day is one 109 × 114 pixel image (1 km). Dark blue days are fully cloudy. Of 7,305 days in 2001–2020,
**{{FULLDAYS}}** have no valid pixel at all and only **{{CLEARDAYS}}** are completely clear.

## Study area and data

| | |
|---|---|
| ![Study area](figures/study_area.jpg) | ![LST and missing pixels on 4 June 2020](figures/lst_4june2020.jpg) |

![Inputs: mean LST, NDVI, NDBI and elevation](figures/inputs.png)

{{STATIC_DATA}}

![The four artificial gap types](figures/gap_types.png)

## Results

All numbers are RMSE in °C on hidden pixels whose true value is known; ConvLSTM values are the mean ± s.d.
of three training runs. Bold = best in the row.

![Summary of results](figures/rmse_summary.png)

{{RMSE_TABLE}}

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

{{BIAS_TABLE}}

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

{{FOLLOWUP_LONG}}

### Training

![Validation error during training](figures/training_curves.png)

The validation set holds all four gap types, so the error drops sharply at epoch 10, when the curriculum adds
block and full-scene gaps.

### Other metrics

<details><summary>R², Pearson r, SSIM and MAE for every test</summary>

**R²**

{{R2_TABLE}}

**Pearson r**

{{R_TABLE}}

**SSIM** (whole reconstructed frame, only where the full true frame is known)

{{SSIM_TABLE}}

**MAE (°C)**

{{MAE_TABLE}}

</details>

## Poster

[![Poster](poster/poster_preview.png)](poster/InGARSS2026_Poster_ID248.pdf)

`poster/InGARSS2026_Poster_ID248.pptx` is built on the official InGARSS 2026 A0 template by
`poster/build_poster.py`; all numbers on it are read from `results/metrics.json`.

{{STATIC_REST}}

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
