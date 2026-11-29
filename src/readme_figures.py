"""Figures for README.md, drawn only from committed result files.

    python -m src.readme_figures            # writes docs/figures/readme/<name>-light.svg and <name>-dark.svg

Every number comes from results/v2/final, results/v3/final or results/v5 (all tracked). Nothing is fitted or
re-evaluated here. Colours follow the v5 figures (src/v5/figures.py): one hue per model family, never by rank.
The 2024-2025 and 2026 windows had been seen by v2 and v3, so every v5 number on them is labelled post-hoc.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "readme"
V5 = ROOT / "results" / "v5"
CONFIRMATION = "confirmation WY2016-2023"

# The ten study models of the v5 benchmark, in the memo's order.
STUDY = [("BL-PERS", "1  Persistence"), ("BL-TREND", "2  Trend extrapolation"), ("BL-MONTH", "3  Monthly seasonal mean"),
         ("BL-DOY", "4  Smoothed day-of-year seasonal"), ("A-RIDGE", "5  Ridge regression"), ("HGB-V5", "6  HGB v5"),
         ("A-N1", "7  LSTM"), ("A-N2", "8  GRU"), ("A-N3", "9  TCN"), ("A-N4", "10  Water-balance LSTM (N4)")]
WINDOWS = [("tuning_WY2012-2015", "Tuning folds", "WY2012–2015 · 1,248 rows"),
           ("confirmation_WY2016-2023", "Confirmation folds", "WY2016–2023 · 2,500 rows"),
           ("HELD_posthoc", "2024–2025, post-hoc", "593 rows"),
           ("T26_posthoc", "2026, post-hoc", "251 rows")]
COMPARISONS = [("P1", "HGB v5 − HGB[S,N,C,R]"), ("P3", "LSTM − HGB v5"), ("P4", "GRU − HGB v5"), ("P5", "TCN − HGB v5"),
               ("P6", "N4 − HGB v5"), ("P7", "HGB v5 − storage-only HGB[S,C,R]"),
               ("P8", "N4 water balance − N4 direct"), ("T2", "Tuned Ridge − tuned HGB v5")]
CONDITIONS = [("regime", "rapid fill (>= +10 pp)", "Rapid filling (≥ +10 pp)"),
              ("regime", "rapid drawdown (<= -10 pp)", "Rapid drawdown (≤ −10 pp)"),
              ("regime", "other", "Other weeks"),
              ("wy_class", "dry (BN/D/C)", "Dry years"),
              ("wy_class", "wet (W/AN)", "Wet years")]
TIMED = [("A-RIDGE", "Ridge"), ("HGB-V5", "HGB v5"), ("A-N2", "GRU"), ("A-N1", "LSTM"), ("A-N4", "N4"), ("A-N3", "TCN")]

THEMES = {
    "light": dict(ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7",
                  HGB="#2a78d6", Ridge="#eb6834", network="#1baf7a", baseline="#a8a69f"),
    "dark": dict(ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a", axis="#4a4a46",
                 HGB="#3987e5", Ridge="#d95926", network="#199e70", baseline="#77756f"),
}
FAMILY_NAME = {"baseline": "Seasonal or simple baseline", "Ridge": "Linear (Ridge)", "HGB": "Gradient boosting (HGB)",
               "network": "Neural network"}


def family(model_id):
    if model_id.startswith("BL"):
        return "baseline"
    if "RIDGE" in model_id:
        return "Ridge"
    if "HGB" in model_id:
        return "HGB"
    return "network"


# ---------------------------------------------------------------- data (no plotting library needed)

def website_model_tests():
    """The frozen v2 HGB against the smoothed day-of-year baseline on its two one-shot test windows."""
    v2 = json.loads((ROOT / "results/v2/final/metrics.json").read_text())
    v3 = json.loads((ROOT / "results/v3/final/metrics.json").read_text())["mae"]
    return [{"window": "2024–2025", "note": "preregistered, 593 forecasts", "model": v2["ML"],
             "baseline": v2["Smoothed DOY seasonal"]},
            {"window": "2026", "note": "evaluated once, 251 forecasts", "model": v3["pred_A_frozen"]["mae"],
             "baseline": v3["base_doy"]["mae"]}]


def ten_model_mae():
    """MAE of the ten study models in each window: {window file: {model id: mae}}."""
    out = {}
    for name, _, _ in WINDOWS:
        table = pd.read_csv(V5 / "metrics" / f"{name}.csv").set_index("model")
        out[name] = {m: float(table.loc[m, "mae"]) for m, _ in STUDY}
    return out


def planned_comparisons():
    table = pd.read_csv(V5 / "stats" / "comparisons.csv")
    table = table[table.population == CONFIRMATION].set_index("id")
    rows = []
    for cid, label in COMPARISONS:
        r = table.loc[cid]
        lo, hi = (float(x) for x in r.ci95_9w.strip("[]").split(","))
        rows.append({"id": cid, "label": label, "estimate": float(r.estimate_pp), "lo": lo, "hi": hi,
                     "p_holm": float(r.p_holm), "supported": str(r.verdict).startswith("supported")})
    return rows


def ablation():
    """Change in confirmation MAE when one group of inputs changes, the algorithm held fixed."""
    table = pd.read_csv(V5 / "stats" / "comparisons.csv")
    table = table[table.population == CONFIRMATION].set_index("id")

    def row(cid, sign):
        r = table.loc[cid]
        return sign * float(r.estimate_pp), float(r.p_max), float(r.p_holm) if pd.notna(r.p_holm) else None

    snow, p_snow, _ = row("B-HGB-SCR vs B-HGB-SNCR", -1)        # adding snow = SNCR - SCR
    gefs, p_gefs, _ = row("B-HGB-SNGCR vs B-HGB-SNCR", +1)
    flows, p_flows, _ = row("B-HGB-SNQCR vs B-HGB-SNCR", +1)
    noflow, p_noflow, _ = row("B-N1 vs B-N1-NOFLOW", -1)        # removing flows = NOFLOW - N1
    every, _, p_every = row("P7", +1)
    return [
        {"label": "Add snowpack to HGB", "family": "HGB", "delta": snow, "note": f"not established (p = {p_snow:.3f})"},
        {"label": "Add GEFS forecasts to HGB[S,N,C,R]", "family": "HGB", "delta": gefs,
         "note": f"not established (p = {p_gefs:.3f})"},
        {"label": "Add historical flows to HGB[S,N,C,R]", "family": "HGB", "delta": flows,
         "note": f"no gain (p = {p_flows:.3f})"},
        {"label": "Remove historical flows from the LSTM", "family": "network", "delta": noflow,
         "note": "worse; CIs exclude 0 (unadjusted)"},
        {"label": "Add every input group to storage-only HGB", "family": "HGB", "delta": every,
         "note": f"supported (Holm p = {p_every:.3f})"},
    ]


def conditions():
    by = {"regime": pd.read_csv(V5 / "metrics" / "confirmation_WY2016-2023_by_regime.csv"),
          "wy_class": pd.read_csv(V5 / "metrics" / "confirmation_WY2016-2023_by_wy_class.csv")}
    rows = []
    for column, key, label in CONDITIONS:
        t = by[column]
        t = t[t[column] == key].set_index("model")
        rows.append({"label": label, "n": int(t.loc["BL-DOY", "n"]),
                     **{m: float(t.loc[m, "mae"]) for m in ("BL-DOY", "HGB-V5", "A-N4")}})
    return rows


def training_time():
    table = pd.read_csv(V5 / "metrics" / "confirmation_WY2016-2023.csv").set_index("model")
    return [{"model": m, "label": label, "seconds": float(table.loc[m, "train_seconds_total"])} for m, label in TIMED]


# ---------------------------------------------------------------- drawing

def _signed(x):
    """A signed value with a true minus sign, as in the README."""
    return f"{x:+.3f}".replace("-", "−")


def _style(ax, t, grid_axis="x"):
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0, pad=4)
    ax.grid(axis=grid_axis, color=t["grid"], linewidth=0.7)
    ax.set_axisbelow(True)


def _titles(fig, t, title, subtitle, y=0.985):
    fig.text(0.01, y, title, fontsize=13, fontweight="bold", color=t["ink"], ha="left", va="top")
    fig.text(0.01, y - 0.055, subtitle, fontsize=9.5, color=t["ink2"], ha="left", va="top")


def _note(fig, t, text, y=0.01):
    fig.text(0.01, y, text, fontsize=8, color=t["muted"], ha="left", va="bottom", wrap=True)


def _legend(fig, t, handles, y, x=0.01):
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y), ncol=len(handles), frameon=False,
                     fontsize=9, handlelength=1.2, columnspacing=1.6, labelcolor=t["ink2"])
    return leg


def draw_website_model(plt, t):
    from matplotlib.patches import Patch
    data = website_model_tests()
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.70, bottom=0.2)
    width, gap = 0.34, 0.04
    for i, d in enumerate(data):
        for j, (key, colour) in enumerate((("model", t["HGB"]), ("baseline", t["baseline"]))):
            x = i + (j - 0.5) * (width + gap)
            ax.bar(x, d[key], width=width, color=colour, linewidth=0)
            ax.text(x, d[key] + 0.06, f"{d[key]:.3f}", ha="center", va="bottom", fontsize=10, color=t["ink"],
                    fontweight="bold" if key == "model" else "normal")
        cut = 1 - d["model"] / d["baseline"]
        ax.text(i, -0.42, f"{d['window']}", ha="center", va="top", fontsize=10.5, color=t["ink"], fontweight="bold")
        ax.text(i, -0.72, f"{d['note']} · {cut:.0%} lower error", ha="center", va="top", fontsize=9, color=t["ink2"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 3.5)
    ax.set_xticks([])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("MAE, pp of capacity", color=t["ink2"], fontsize=9)
    _style(ax, t, grid_axis="y")
    _titles(fig, t, "The website model on its two one-shot tests",
            "Mean absolute error of the 30-day storage change, in percentage points (pp) of capacity. Lower is better.")
    _legend(fig, t, [Patch(color=t["HGB"], label="HGB v2, the website model (frozen)"),
                     Patch(color=t["baseline"], label="Smoothed day-of-year seasonal baseline")], y=0.86)
    _note(fig, t, "Sources: results/v2/final/metrics.json, results/v3/final/metrics.json. Neither window was used to "
                  "train or choose the model.")
    return fig


def draw_ten_models(plt, t):
    from matplotlib.patches import Patch
    data = ten_model_mae()
    fig, axes = plt.subplots(1, 4, figsize=(11, 5.6), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.74, bottom=0.17, wspace=0.12)
    labels = [label for _, label in STUDY]
    ys = list(range(len(STUDY)))[::-1]
    for ax, (name, title, sub) in zip(axes, WINDOWS):
        values = data[name]
        learned = {m: v for m, v in values.items() if not m.startswith("BL")}
        best = min(learned, key=learned.get)
        for y, (m, _) in zip(ys, STUDY):
            ax.barh(y, values[m], height=0.66, color=t[family(m)], linewidth=0)
            if m in (best, "BL-DOY"):
                ax.text(values[m] + 0.08, y, f"{values[m]:.3f}", va="center", fontsize=8.5, color=t["ink"],
                        fontweight="bold" if m == best else "normal")
        ax.set_title(f"{title}\n", fontsize=10, color=t["ink"], fontweight="bold", loc="left", pad=2)
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=8.5, color=t["ink2"], va="bottom")
        ax.set_xlim(0, 6.6)
        ax.set_xticks([0, 2, 4, 6])
        _style(ax, t)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=9, color=t["ink"])
    fig.text(0.6, 0.095, "MAE, pp of capacity (lower is better). Bold value: lowest learned model in that window.",
             ha="center", fontsize=8.5, color=t["ink2"])
    _titles(fig, t, "Ten models, four evaluation windows",
            "v5 benchmark: every model trained on the same dataset, folds and rows. No model is best everywhere.")
    _legend(fig, t, [Patch(color=t[f], label=FAMILY_NAME[f]) for f in ("baseline", "Ridge", "HGB", "network")],
            y=0.875)
    _note(fig, t, "2024–2025 and 2026 had already been used as test sets by v2 and v3, so v5 results there are "
                  "post-hoc and were not used to choose a model. Source: results/v5/metrics/.")
    return fig


def draw_comparisons(plt, t):
    from matplotlib.lines import Line2D
    rows = planned_comparisons()
    fig, ax = plt.subplots(figsize=(10, 4.9))
    fig.subplots_adjust(left=0.29, right=0.74, top=0.76, bottom=0.17)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        colour = t["HGB"] if r["supported"] else t["ink2"]
        ax.plot([r["lo"], r["hi"]], [y, y], color=colour, linewidth=2, solid_capstyle="round")
        ax.plot(r["estimate"], y, marker="D" if r["supported"] else "o", markersize=8, color=colour,
                markeredgecolor="none")
        verdict = "supported" if r["supported"] else "not established"
        ax.text(1.03, y, f"{_signed(r['estimate'])} pp · {verdict} (Holm p = {r['p_holm']:.3f})",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.8,
                color=t["ink"] if r["supported"] else t["ink2"], fontweight="bold" if r["supported"] else "normal")
    ax.axvline(0, color=t["ink2"], linewidth=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['id']}  {r['label']}" for r in rows], fontsize=9, color=t["ink"])
    ax.set_xlim(-0.5, 1.05)
    ax.set_xlabel("Paired MAE difference, first − second (pp). Negative favours the first model.", fontsize=8.8,
                  color=t["ink2"])
    _style(ax, t)
    _titles(fig, t, "Is a difference real? Planned comparisons on the confirmation folds",
            "Estimate and 95% moving-block bootstrap interval (9-week blocks); 2,500 paired forecasts, 417 dates.")
    _legend(fig, t, [Line2D([], [], color=t["HGB"], marker="D", linewidth=2, label="supported after Holm correction"),
                     Line2D([], [], color=t["ink2"], marker="o", linewidth=2, label="not established")], y=0.875)
    _note(fig, t, "Supported = 95% intervals at 5-, 9- and 13-week blocks all exclude zero and Holm-adjusted p < 0.05. "
                  "Source: results/v5/stats/comparisons.csv.")
    return fig


def draw_ablation(plt, t):
    from matplotlib.patches import Patch
    rows = ablation()
    fig, ax = plt.subplots(figsize=(10, 4.3))
    fig.subplots_adjust(left=0.30, right=0.67, top=0.74, bottom=0.18)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        ax.barh(y, r["delta"], height=0.6, color=t[r["family"]], linewidth=0)
        ax.text(1.03, y, f"{_signed(r['delta'])} pp · {r['note']}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8.8, color=t["ink"] if "supported" in r["note"] else t["ink2"],
                fontweight="bold" if r["note"].startswith("supported") else "normal")
    ax.axvline(0, color=t["ink2"], linewidth=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9, color=t["ink"])
    ax.set_xlim(-0.3, 0.4)
    ax.set_xlabel("Change in confirmation MAE (pp). Negative = lower error.", fontsize=8.8, color=t["ink2"])
    _style(ax, t)
    _titles(fig, t, "Which inputs helped? Ablation on the confirmation folds",
            "One group of inputs changed at a time, with the algorithm and its settings held fixed.")
    _legend(fig, t, [Patch(color=t["HGB"], label="HGB"), Patch(color=t["network"], label="LSTM")], y=0.875)
    _note(fig, t, "Only the combined addition is supported after Holm correction. Source: results/v5/stats/comparisons.csv.")
    return fig


def draw_conditions(plt, t):
    from matplotlib.lines import Line2D
    rows = conditions()
    series = [("BL-DOY", "Smoothed DOY baseline", "baseline", "o"), ("HGB-V5", "HGB v5", "HGB", "s"),
              ("A-N4", "N4 (water-balance LSTM)", "network", "D")]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.74, bottom=0.18)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        lo, hi = min(r[m] for m, *_ in series), max(r[m] for m, *_ in series)
        ax.plot([lo, hi], [y, y], color=t["grid"], linewidth=3, solid_capstyle="round", zorder=1)
        best = min(("HGB-V5", "A-N4"), key=lambda m: r[m])
        for m, _, fam, marker in series:
            ax.plot(r[m], y, marker=marker, markersize=9, color=t[fam], markeredgecolor="none", zorder=3)
        ax.text(r[best], y + 0.3, f"{r[best]:.2f}", ha="center", va="bottom", fontsize=8.5, color=t["ink"],
                fontweight="bold")
        ax.text(r["BL-DOY"], y + 0.3, f"{r['BL-DOY']:.2f}", ha="center", va="bottom", fontsize=8.5, color=t["ink2"])
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['label']}  (n = {r['n']:,})" for r in rows], fontsize=9, color=t["ink"])
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("MAE, pp of capacity. Bold value: the better of HGB v5 and N4.", fontsize=8.8, color=t["ink2"])
    _style(ax, t)
    _titles(fig, t, "Error by hydrological condition, confirmation folds WY2016–2023",
            "Errors are several times larger when a reservoir fills fast; there HGB beats N4.")
    _legend(fig, t, [Line2D([], [], color=t[fam], marker=marker, linewidth=0, markersize=8, label=name)
                     for _, name, fam, marker in series], y=0.875)
    _note(fig, t, "Rapid filling or drawdown uses the observed 30-day change; wet and dry use the DWR water-year type. "
                  "Source: results/v5/metrics/confirmation_WY2016-2023_by_*.csv.")
    return fig


def draw_training_time(plt, t):
    rows = training_time()
    fig, ax = plt.subplots(figsize=(10, 3.9))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.74, bottom=0.2)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        ax.barh(y, r["seconds"], height=0.6, color=t[family(r["model"])], linewidth=0)
        text = f"{r['seconds']:,.2f} s" if r["seconds"] < 1 else f"{r['seconds']:,.1f} s" if r["seconds"] < 10 \
            else f"{r['seconds']:,.0f} s"
        ax.text(r["seconds"] * 1.15, y, text, va="center", fontsize=9, color=t["ink"])
    ax.set_xscale("log")
    ax.set_xlim(0.05, 30000)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9.5, color=t["ink"])
    ax.set_xlabel("Total training time over the eight confirmation folds (seconds, log scale)", fontsize=8.8,
                  color=t["ink2"])
    _style(ax, t)
    _titles(fig, t, "Training cost", "HGB trains in seconds; the networks take minutes to an hour.")
    _note(fig, t, "Networks sum three seeds, run on nine parallel single-thread workers, so hardware use differed. "
                  "Source: results/v5/metrics/confirmation_WY2016-2023.csv.")
    return fig


FIGURES = {"website_model_tests": draw_website_model, "ten_models_mae": draw_ten_models,
           "planned_comparisons": draw_comparisons, "ablation": draw_ablation, "conditions": draw_conditions,
           "training_time": draw_training_time}


def build(out=OUT):
    """Write every figure in both themes; return the paths written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "path", "svg.hashsalt": "watershedshift-readme", "axes.unicode_minus": True})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, draw in FIGURES.items():
        for theme, t in THEMES.items():
            fig = draw(plt, t)
            path = out / f"{name}-{theme}.svg"
            fig.savefig(path, transparent=True, metadata={"Date": None})
            plt.close(fig)
            written.append(path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    for path in build(args.out):
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    main()
