"""Print the README results tables (markdown) from results/metrics.json."""
import json, sys

R = json.load(open("results/metrics.json"))["results"]
METHODS = [("temporal_mean", "Temporal mean"), ("spatial_mean", "Spatial mean"),
           ("linear_interp", "Linear interp."), ("ridge", "Ridge (8+2 neighbours)"),
           ("noaux_k3", "ConvLSTM, LST + mask"), ("aux_k3", "**ConvLSTM, 6 inputs (paper)**"),
           ("aux5_k5", "ConvLSTM, 6 inputs, 5×5"), ("cloud_k3", "Follow-up: + cloudy-day training")]
SCEN = [("random_10", "Random 10%"), ("random_25", "Random 25%"), ("random_50", "Random 50%"),
        ("block_10", "Block 10%"), ("block_25", "Block 25%"), ("block_50", "Block 50%"),
        ("streak_10", "Streak 10%"), ("streak_25", "Streak 25%"), ("streak_50", "Streak 50%"),
        ("full_10", "Full scene 10%"), ("full_24", "Full scene 24%"), ("full_50", "Full scene 50%"),
        ("real2017", "2017, real cloud masks (all days)"), ("real2017_clear", "2017, clear days"),
        ("real2017_cloudy", "2017, cloudy days"), ("ext10", "2021–25 set, 10%"),
        ("ext20", "2021–25 set, 20%"), ("ext30", "2021–25 set, 30%")]

def get(k, m, metric):
    r = R[k]
    if m in r:
        return r[m].get(metric, float("nan")), None
    return r[f"{m}_mean"].get(metric, float("nan")), r[f"{m}_std"].get(metric)

def table(metric="rmse", fmt="{:.2f}"):
    global METHODS
    METHODS = [x for x in METHODS if x[0] in R["random_25"] or f"{x[0]}_mean" in R["random_25"]]
    head = "| Test | " + " | ".join(n for _, n in METHODS) + " |"
    out = [head, "|" + "---|" * (len(METHODS) + 1)]
    for k, lab in SCEN:
        if k not in R:
            continue
        vals = [get(k, m, metric) for m, _ in METHODS]
        if all(v != v for v, _ in vals):
            continue
        if metric in ("rmse", "mae"):
            best = min(v for v, _ in vals); is_best = lambda v: abs(v - best) < 1e-9
        elif metric == "bias":
            best = min(abs(v) for v, _ in vals); is_best = lambda v: abs(abs(v) - best) < 1e-9
        else:
            best = max(v for v, _ in vals if v == v); is_best = lambda v: abs(v - best) < 1e-9
        cells = []
        for v, sd in vals:
            if v != v:
                cells.append("–"); continue
            s = (f"{v:+.2f}" if metric == "bias" else fmt.format(v)) + (f" ±{sd:.2f}" if sd is not None and metric == "rmse" else "")
            cells.append(f"**{s}**" if is_best(v) else s)
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(out)

def followup_texts():
    """Paragraphs on the follow-up run (cloud_k3), with every number taken from metrics.json."""
    if "cloud_k3_mean" not in R["random_25"]:
        return "", "Not run."
    g = lambda k, m, x="rmse": get(k, m, x)[0]
    B = ["temporal_mean", "spatial_mean", "linear_interp", "ridge"]
    best = lambda k: min(B, key=lambda b: g(k, b))
    name = {"temporal_mean": "temporal mean", "spatial_mean": "spatial mean", "linear_interp": "linear interp.", "ridge": "ridge"}
    short = (f"**Follow-up (not in the paper):** also training on partly cloudy days, with real cloud masks, cuts the "
             f"cloudy-day warm bias from {g('real2017_cloudy', 'aux_k3', 'bias'):+.1f} to "
             f"{g('real2017_cloudy', 'cloud_k3', 'bias'):+.1f} °C and makes it the best method on all 2017 days "
             f"({g('real2017', 'cloud_k3'):.2f} °C vs {g('real2017', best('real2017')):.2f} °C for the "
             f"{name[best('real2017')]}), at a small cost on clean artificial gaps (random 25 %: "
             f"{g('random_25', 'aux_k3'):.2f} → {g('random_25', 'cloud_k3'):.2f} °C).")
    rows = [("random_25", "Random 25 %"), ("block_25", "Block 25 %"), ("streak_25", "Streak 25 %"),
            ("full_24", "Full scene 24 %"), ("ext20", "2021–25 set, 20 %"), ("real2017", "2017, all days"),
            ("real2017_clear", "2017, clear days"), ("real2017_cloudy", "2017, cloudy days"),
            ("real2017_cloud_lt20", "2017, < 20 % cloud"), ("real2017_cloud_20_50", "2017, 20–50 % cloud"),
            ("real2017_cloud_50_80", "2017, 50–80 % cloud")]
    lines = ["| Test | Best classical | ConvLSTM, paper setup | ConvLSTM + cloudy-day training |", "|---|---|---|---|"]
    for k, lab in rows:
        if k not in R:
            continue
        b = best(k)
        a_, c_ = g(k, "aux_k3"), g(k, "cloud_k3")
        cells = [f"{g(k, b):.2f} ({name[b]})", f"{a_:.2f} (bias {g(k, 'aux_k3', 'bias'):+.2f})",
                 f"{c_:.2f} (bias {g(k, 'cloud_k3', 'bias'):+.2f})"]
        vals = [g(k, b), a_, c_]; i = vals.index(min(vals)); cells[i] = f"**{cells[i]}**"
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    long = ("If the warm bias comes from training only on clear days, training on cloudy days should remove it. "
            "The follow-up keeps everything the same (architecture, curriculum, 3 seeds) but draws half of every "
            "batch from partly cloudy training days (2001–2015). Those days are hidden with the real cloud mask "
            "of another day, and the loss is counted only on pixels that were actually observed "
            "(`python src/train.py --cloudy 0.5`). RMSE in °C, bias = filled − true:\n\n" + "\n".join(lines) +
            f"\n\nOn cloudy days the bias shrinks from {g('real2017_cloudy', 'aux_k3', 'bias'):+.1f} to "
            f"{g('real2017_cloudy', 'cloud_k3', 'bias'):+.1f} °C, the model becomes the best method on all "
            "2017 days and on the 2021–25 set, and it gives up a little accuracy on the clean, clear-day artificial "
            "tests. On heavily clouded days (more than 20 % cloud) the same-day spatial mean is still better, so there "
            "is room for a model that sees the whole scene, such as a U-Net encoder.")
    return short, long

def build_readme():
    """Fill README.template.md -> README.md: tables, numbers in the text, static sections,
    and the follow-up paragraphs (docs/followup_short.md, docs/followup_long.md)."""
    import os
    t = open("docs/readme/template.md", encoding="utf8").read()
    for metric in ("rmse", "mae", "bias", "r2", "r", "ssim"):
        t = t.replace("{{" + metric.upper() + "_TABLE}}", table(metric, "{:.3f}" if metric in ("r2", "r", "ssim") else "{:.2f}"))
    F = json.load(open("results/data_facts.json"))
    g = lambda k, m="aux_k3": get(k, m, "rmse")[0]
    vals = {
        "MISS": f"{F['2001-2020']['mean_missing']:.1f}", "MONSOON": f"{F['monsoon_missing_2001_2020']:.0f}",
        "FULLDAYS": f"{F['2001-2020']['fully_missing_days']:,}", "CLEARDAYS": f"{F['2001-2020']['clear_days']:,}",
        "C17": f"{g('real2017_clear'):.2f}", "C17B": f"{g('real2017_clear', 'ridge'):.2f}",
        "D17": f"{g('real2017_cloudy'):.2f}", "D17B": f"{g('real2017_cloudy', 'spatial_mean'):.2f}",
        "BIAS": f"{get('real2017_cloudy', 'aux_k3', 'bias')[0]:.1f}",
        "R25": f"{g('random_25'):.2f}", "S25": f"{g('streak_25'):.2f}", "F24": f"{g('full_24'):.2f}",
    }
    for k, v in vals.items():
        t = t.replace("{{" + k + "}}", v)
    st = open("docs/readme/static_sections.md", encoding="utf8").read()
    i = st.index("## Reproduce")
    t = t.replace("{{STATIC_DATA}}", st[:i].replace("## Data\n", "### Data sources\n", 1).strip())
    t = t.replace("{{STATIC_REST}}", st[i:].strip())
    short, long = followup_texts()
    t = t.replace("{{FOLLOWUP_SHORT}}", short).replace("{{FOLLOWUP_LONG}}", long)
    assert "{{" not in t, t[t.index("{{"):t.index("{{") + 40]
    open("README.md", "w", encoding="utf8").write(t)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "readme":
        build_readme(); print("README.md written")
    else:
        metric = sys.argv[1] if len(sys.argv) > 1 else "rmse"
        sys.stdout.reconfigure(encoding="utf-8")
        print(table(metric, "{:.3f}" if metric in ("r2", "r", "ssim") else "{:.2f}"))
