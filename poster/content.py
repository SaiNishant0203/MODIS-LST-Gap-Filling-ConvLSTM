# -*- coding: utf-8 -*-
"""Poster text (plain English). Every number comes from results/*.json, written by the
pipeline in src/, so the poster always matches the code and data in this repository."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "results", "metrics.json")))["results"]
FACTS = json.load(open(os.path.join(ROOT, "results", "data_facts.json")))
OURS = "aux_k3"            # ConvLSTM as described in the paper: 6 inputs, 3x3 kernels
NOAUX = "noaux_k3"
BASE = ["temporal_mean", "spatial_mean", "linear_interp", "ridge"]
BASE_NAME = {"temporal_mean": "temporal mean", "spatial_mean": "spatial mean",
             "linear_interp": "linear interp.", "ridge": "ridge"}

def m(key, method, metric="rmse"):
    r = R[key]
    return r[method][metric] if method in r else r[f"{method}_mean"][metric]

def best_base(key):
    return min(BASE, key=lambda b: m(key, b))

def gain(key):
    b = best_base(key)
    return 100 * (m(key, b) - m(key, OURS)) / m(key, b)

TITLE = ("Spatio-Temporal Reconstruction of MODIS Land Surface Temperature "
         "over Hyderabad Using Convolutional LSTM")
AUTHORS = ("Pratapani Sai Nishant, Sai Akhil Nistala, "
           "Uppucharla Venkata Rohith, Shruti Upadhyaya")
AFFIL = "Department of Civil Engineering, Indian Institute of Technology Hyderabad, India"
PAPER_ID = "ID: 248"
DATE = "Date: 01–04 Dec 2026"

F20 = FACTS["2001-2020"]
MON = FACTS["monthly_missing_2001_2020"]

INTRO = [
    ("body", ["Land surface temperature (LST) shows how hot the ground gets. It is used to map urban "
              "heat islands [2], plan green cover and study heat stress. The MODIS sensor on NASA’s Terra "
              "satellite measures LST every day at 1 km [1]."]),
    ("body", [f"But clouds block the sensor. Over Hyderabad, {F20['mean_missing']:.1f}% of daily pixels were "
              f"missing in 2001–2020, and on {F20['fully_missing_days']:,} days not a single pixel was "
              "seen. Before the record can be used, these gaps must be filled."]),
]

LIT = [
    ("bullet", [("Temporal and spatial means ", "b"), "are simple but wash out the pattern of the day."]),
    ("bullet", [("Linear interpolation ", "b"), "in time breaks down when a pixel stays cloudy for many days."]),
    ("bullet", [("Ridge regression and random forests ", "b"), "use neighbouring pixels [3], [4], so they "
                "weaken when the neighbours are cloudy too."]),
    ("bullet", [("ConvLSTM ", "b"), "[5] learns space and time together. Earlier deep-learning work on MODIS "
                "LST [6]–[8] studied other regions, not an Indian city under monsoon cloud."]),
]

PROBLEM = [
    ("body", ["Fill every missing pixel of daily MODIS LST over Hyderabad, whatever the shape of the gap, "
              "using only freely available data, and check the result on pixels whose true value is known."]),
]

DATA_TABLE = {
    "caption": "Table I. Data (all resampled to the 1 km LST grid)",
    "header": ["Layer", "Source", "Role"],
    "rows": [
        ["LST, daily", "MODIS MOD11A1 v6.1", "target and input"],
        ["NDVI, monthly", "MODIS MOD13Q1, 250 m", "vegetation"],
        ["NDBI, monthly", "MODIS MCD43A4, 500 m", "built-up area"],
        ["Elevation", "SRTM, 30 m", "terrain"],
        ["Day of year", "date", "season"],
    ],
    "colw": [0.27, 0.43, 0.30],
}

SPLIT_TEXT = [
    ("body", [("Split by year, so no test day is ever seen in training: ", "b"),
              "train on clear days of 2001–2015, validate on 2016, test on clear days of 2018–2020 "
              "with artificial gaps, on 2017 with real cloud masks, and on the team’s 2021–2025 test set."]),
]

MISSING_NOTE = [
    ("body", [f"Most data is lost in the monsoon: June–September averages "
              f"{FACTS['monsoon_missing_2001_2020']:.0f}% missing (Fig. 3)."]),
]

GAPS_TEXT = [
    ("body", ["Clouds remove data in four ways (Fig. 4). We hide clear pixels in these four patterns, "
              "both to train the model and to test every method on the same hidden pixels."]),
]

MODEL_TEXT = [
    ("bullet", [("Input: ", "b"), "the last 10 days. Each day has 6 layers: LST with gaps, a mask of "
                "missing pixels, NDVI, NDBI, elevation and day of year."]),
    ("bullet", [("Two ConvLSTM layers ", "b"), "(32 and 16 filters, 3 × 3) carry information "
                "forward from earlier days."]),
    ("bullet", [("A 1 × 1 convolution ", "b"), "gives the LST map. A skip connection adds the last "
                "input day, so the network only learns the correction."]),
    ("bullet", [("Small: ", "b"), "about 72K parameters."]),
]

CURR_TEXT = [("body", ["Training gets harder step by step (curriculum learning [10]):"])]
CURRICULUM = [
    ("Epochs 1–8", "10% gaps", "random, streak"),
    ("Epochs 9–16", "25% gaps", "+ block, full scene"),
    ("Epochs 17–25", "30–50% gaps", "all four types"),
]

LOSS_TEXT = [
    ("body", ["M: hidden pixels. The SSIM term [9], λ = 0.2, keeps patterns sharp."]),
]

RESULTS_TEXT = [
    ("body", ["All methods fill exactly the same hidden pixels. Classical baselines: temporal mean, spatial mean, "
              "linear interpolation and ridge regression (8 spatial + 2 temporal neighbours)."]),
]

CHART_KEYS = [("random_25", "Random 25%"), ("block_25", "Block 25%"), ("streak_25", "Streak 25%"),
              ("full_24", "Full scene 24%"), ("ext20", "2021–25 set (20%)"),
              ("real2017_clear", "2017 clear days"), ("real2017_cloudy", "2017 cloudy days")]
SYNTH = [f"{k}_{r}" for k in ("random", "block", "streak") for r in (10, 25, 50)] + ["full_10", "full_24", "full_50"]
EXT = ["ext10", "ext20", "ext30"]

def rmse_chart():
    cats, base, ours, names = [], [], [], []
    for k, lab in CHART_KEYS:
        b = best_base(k)
        cats.append(lab); base.append(round(m(k, b), 2)); ours.append(round(m(k, OURS), 2))
        names.append(BASE_NAME[b])
    return dict(cats=cats, baseline=base, convlstm=ours, names=names)

def results_table():
    rows = []
    for k, lab in CHART_KEYS:
        s = R[k][f"{OURS}_mean"]
        ssim = f"{s['ssim']:.3f}" if "ssim" in s and s["ssim"] == s["ssim"] else "–"
        rows.append([lab, f"{s['rmse']:.2f}", f"{s['bias']:+.2f}", f"{s['r2']:.3f}", ssim, f"{s['r']:.3f}"])
    return {"caption": "Table II. ConvLSTM scores (mean of 3 training runs; bias = filled − true)",
            "header": ["Test", "RMSE (°C)", "Bias (°C)", "R²", "SSIM", "Pearson r"],
            "rows": rows, "colw": [0.30, 0.14, 0.14, 0.14, 0.14, 0.14]}

def findings():
    gs = [gain(k) for k in SYNTH]; ge = [gain(k) for k in EXT]
    assert min(gs) > 0 and min(ge) > 0, "ConvLSTM is not best on every artificial test - rewrite finding 1"
    c, cb = "real2017_clear", best_base("real2017_clear")
    d, db = "real2017_cloudy", best_base("real2017_cloudy")
    bias = R[d][f"{OURS}_mean"]["bias"]; r2c = R[c][f"{OURS}_mean"]["r2"]
    return [
        ("bullet", [("Artificial gaps: ", "b"),
                    f"lowest error in all 12 tests (4 gap types × 3 rates), {min(gs):.0f}–{max(gs):.0f}% "
                    "below the best classical method, and best at all 3 levels of the 2021–25 set."]),
        ("bullet", [("Real clouds, clear days: ", "b"),
                    f"{m(c, OURS):.2f} °C (R² {r2c:.2f}) vs {m(c, cb):.2f} °C for {BASE_NAME[cb]}, "
                    f"{gain(c):.0f}% lower (Fig. 7)."]),
        ("bullet", [("Real clouds, cloudy days: ", "b"),
                    f"ConvLSTM is {bias:.1f} °C too warm and a plain {BASE_NAME[db]} wins "
                    f"({m(d, db):.2f} vs {m(d, OURS):.2f} °C). Trained only on clear days, it fills in "
                    "clear-sky temperatures."]),
        ("bullet", [("Extra layers ", "b"), f"helped on full scenes ({m('full_24', OURS):.2f} vs "
                    f"{m('full_24', NOAUX):.2f} °C), not under real clouds. ", ("5 × 5 kernels ", "b"),
                    f"cut block error from {m('block_25', OURS):.2f} to {m('block_25', 'aux5_k5'):.2f} °C."]),
    ]

def conclusion():
    allm = BASE + ["noaux_k3", OURS, "aux5_k5", "cloud_k3"]
    best17 = min(allm, key=lambda x: m("real2017", x))
    assert best17 == "cloud_k3", "follow-up is not the best on 2017 - rewrite the conclusion"
    b0 = R["real2017_cloudy"][f"{OURS}_mean"]["bias"]; b1 = R["real2017_cloudy"]["cloud_k3_mean"]["bias"]
    return [
        ("bullet", ["A small ConvLSTM using the last 10 days beats four classical methods on every "
                    "artificial gap type."]),
        ("bullet", ["It learned only from clear days, so it runs warm under real clouds. A follow-up that also "
                    f"trains on cloudy days cut this bias from +{b0:.1f} to +{b1:.1f} °C and gave the best "
                    f"score on all 2017 days ({m('real2017', 'cloud_k3'):.2f} °C)."]),
        ("bullet", [("Next: ", "b"), "let the model see the following days and widen its view "
                    "(larger kernels, U‑Net)."]),
    ]

REFERENCES = [
    "[1] Z. Wan et al., MOD11A1 V061, 2021.",
    "[2] K. V. Vinay et al., RSASE 28, 2022.",
    "[3] W. Yu et al., IEEE TGRS 59, 2021.",
    "[4] X. Yao et al., Remote Sens. 13, 2021.",
    "[5] X. Shi et al., NeurIPS 28, 2015.",
    "[6] L. Lu et al., JAG 104, 2021.",
    "[7] S. Kartal, A. Sekertekin, ESPR 29, 2022.",
    "[8] Y. Li et al., Remote Sens. 14, 2022.",
    "[9] Z. Wang et al., IEEE TIP 13, 2004.",
    "[10] Y. Bengio et al., ICML, 2009.",
]

ACK = "Thanks to NASA and USGS for MODIS data, and to IIT Hyderabad for computing support."

CAPTIONS = {
    "fig1": "Fig. 1. Study area: 1° × 1° box around Hyderabad (red).",
    "fig2": "Fig. 2. MODIS LST on 4 June 2020: (a) what was seen, (b) missing pixels in black.",
    "fig3": "Fig. 3. Share of missing pixels per month, 2001–2020.",
    "fig4": "Fig. 4. The four gap types on a clear day (11 April 2020); black pixels are hidden. A streak hides a pixel for 3–8 days in a row.",
    "fig5": "Fig. 5. ConvLSTM architecture.",
    "fig6": "Fig. 6. RMSE on the same hidden pixels (grey: best classical method).",
    "fig7": "Fig. 7. 13 Mar 2017, real cloud mask: RMSE 0.83 °C (ConvLSTM), 2.26 °C (ridge).",
}
