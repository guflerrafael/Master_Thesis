"""Summary figures for the supervisor-meeting slides (docs/presentation/).

  figures/presentation/georef_offset_by_year.png  ICNF ignition − first SEVIRI detection, median per year
  figures/presentation/ap_progression.png         AP @ 5 km over the project (numbers from notes §5.3–6.17)
  figures/presentation/test_summary.png           final test metrics, baseline vs. both models
  figures/presentation/test_summary_2025.png      single test 2024-2025 (notes §9.20), from outputs/final_2023/
  figures/presentation/recall_by_context.png      validation recall @ 10 km by context (model_review §3.3)
  figures/presentation/focal_loss.png             BCE vs. focal loss for an ignition and a background pixel
  figures/presentation/quantisation_floor.png     why a cell-based estimate cannot get closer than ~1.5 km

Run from the repository root:
  .venv/bin/python src/plot_presentation_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import eda_figures as E

FIG = E.ROOT / "figures" / "presentation"
MODEL = E.PROC / "model"
KM_EW, KM_NS = 3.2, 4.5          # native cell size over Portugal [km]


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(name)


def georef_offset_by_year():
    """Per target: ICNF position (true frame) minus the FRP-weighted centroid of the first detection
    slot within 2 cells in [start − 1 h, start + 6 h] (raw sensor positions, no correction)."""
    fires = pd.read_parquet(MODEL / "fires.parquet")
    fires = fires[fires["is_target"]]
    det = pd.read_parquet(MODEL / "detections.parquet", columns=["time_utc", "i", "j", "frp_mw"])
    det = det.sort_values("time_utc").reset_index(drop=True)
    t = det["time_utc"].dt.tz_convert(None).values
    rows = []
    for f in fires.itertuples():
        s0 = f.start_utc.tz_convert(None)
        a, b = np.searchsorted(t, [(s0 - pd.Timedelta("1h")).to_datetime64(), (s0 + pd.Timedelta("6h")).to_datetime64()])
        d = det.iloc[a:b]
        d = d[(d["i"] - f.i_f) ** 2 + (d["j"] - f.j_f) ** 2 <= 4]
        if d.empty:
            continue
        d = d[d["time_utc"] == d["time_utc"].min()]
        w = d["frp_mw"]
        rows.append((f.start_utc, f.year, f.i_f - np.average(d["i"], weights=w), f.j_f - np.average(d["j"], weights=w)))
    off = pd.DataFrame(rows, columns=["start", "year", "di", "dj"])
    off["east_km"] = off["dj"] * KM_EW
    off["north_km"] = -off["di"] * KM_NS
    med = off.groupby("year")[["east_km", "north_km"]].median()
    n = off.groupby("year").size()
    print("  targets with a first detection:", len(off))
    print(med.round(2).to_string())

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.axhline(0, color=E.BASE, lw=1)
    ax.axvspan(2017.9, 2019.5, color=E.NEUTRAL, zorder=0)
    ax.text(2018.7, -1.9, "after the\nEUMETSAT\ncorrection\n(Dec 2017)", ha="center", va="center", fontsize=8, color=E.INK2)
    ax.plot(med.index, med["east_km"], "-o", color=E.BLUE, lw=2, ms=5, label="east")
    ax.plot(med.index, med["north_km"], "-s", color=E.ORANGE, lw=2, ms=5, label="north")
    ax.text(med.index[0] - 0.3, med["east_km"].iloc[0], "east", color=E.INK2, ha="right", va="center")
    ax.text(med.index[0] - 0.3, med["north_km"].iloc[0], "north", color=E.INK2, ha="right", va="center")
    ax.set_xlim(2002.6, 2019.5)
    ax.set_xticks(range(2004, 2020, 2))
    ax.set_ylabel("median offset [km]")
    ax.set_title("ICNF ignition − first SEVIRI detection, per year (uncorrected positions)")
    ax.text(2019.45, -4.2, f"{len(off):,} target fires; years with few fires (2008: n = {n.get(2008, 0)}) are noisy",
            ha="right", fontsize=7.5, color=E.MUTED)
    ax.set_ylim(-4.5, 2.2)
    save(fig, "georef_offset_by_year.png")


def ap_progression():
    stages = [  # (label, AP @ 5 km, kind)
        ("baseline (nucleus birth)", 0.237, "base"),
        ("ConvLSTM v1, 1 seed", 0.302, "model"),
        ("reference, 3 seeds, last 5", 0.309, "model"),
        ("baseline, corrected", 0.448, "base"),
        ("reference, corrected", 0.597, "model"),
        ("3D CNN final (validation)", 0.621, "model"),
        ("3D CNN final (test 2017–19)", 0.623, "model"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(stages))[::-1]
    for yi, (lab, v, k) in zip(y, stages):
        ax.barh(yi, v, height=0.62, color=E.BLUE if k == "model" else E.BASE)
        ax.text(v + 0.008, yi, f"{v:.2f}", va="center", fontsize=8.5, color=E.INK)
    ax.set_yticks(y, [s[0] for s in stages])
    ax.axhline(3.5, color=E.ORANGE, lw=1.4, ls="--")
    ax.text(0.70, 3.62, "geo-referencing correction", color=E.ORANGE, fontsize=8.5, ha="right", va="bottom")
    ax.set_xlim(0, 0.72)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AP @ 5 km (validation 2015–16 unless noted)")
    ax.set_title("Localisation quality over the project")
    save(fig, "ap_progression.png")


def test_summary():
    metrics = ["AP @ 5 km", "AP @ 10 km", "recall @ 10 km", "recall @ 5 km\nwith neighbours", "recall @ 5 km\n≥ 1,000 ha"]
    series = [  # (name, values, std, colour)
        ("baseline: nucleus birth", [0.501, 0.593, 0.856, 0.734, 0.733], [0] * 5, E.BASE),
        ("3D CNN", [0.623, 0.711, 0.938, 0.833, 0.839], [0.012, 0.004, 0.004, 0.003, 0.010], E.BLUE),
        ("ConvLSTM", [0.620, 0.714, 0.933, 0.826, 0.817], [0.013, 0.013, 0.008, 0.003, 0.000], E.AQUA),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    x = np.arange(len(metrics))
    w = 0.26
    for k, (name, v, s, c) in enumerate(series):
        xs = x + (k - 1) * (w + 0.01)
        ax.bar(xs, v, width=w, color=c, label=name, yerr=s, error_kw=dict(lw=0.8, ecolor=E.INK2))
    for xi, v in zip(x, series[1][1]):
        ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", fontsize=8, color=E.INK)
    for xi, v in zip(x, series[0][1]):
        ax.text(xi - w - 0.01, v + 0.025, f"{v:.2f}", ha="center", fontsize=8, color=E.INK2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8.5)
    ax.set_title("Test 2017–2019 (3 seeds, mean ± std)", pad=24)
    save(fig, "test_summary.png")


def _mean_std(cell):
    m, s = str(cell).split("±")
    return float(m), float(s)


def test_summary_2025():
    """Single test 2024-2025 (notes §9.20): place metrics and space-time AP, from evaluate_test.py output."""
    out = E.ROOT / "outputs" / "final_2023"
    res = pd.read_csv(out / "test_results_summary.csv").set_index(["method", "k [km]"])
    tim = pd.read_csv(out / "test_time_summary.csv").set_index(["method", "time", "k [km]"])
    series = [  # (label, method in the csv, time variant, colour)
        ("baseline: nucleus birth", "baseline: nucleus birth", "model", E.BASE),
        ("2D model cnn3d_final (2004–2023)", "final_2023/cnn3d_final", "rule", E.BLUE),
        ("space-time cnn3d_st (2004–2023)", "final_2023/cnn3d_st", "combined", E.ORANGE),
    ]
    place = [("AP @ 5 km", 5, "AP"), ("AP @ 10 km", 10, "AP"),
             ("recall @ 10 km\nclose pairs\n(17 targets)", 10, "recall | in_pair=True"),
             ("recall @ 10 km\nalready burning\n(43 targets)", 10, "recall | already_burning=True"),
             ("recall @ 10 km\n≥ 1,000 ha\n(50 targets)", 10, "recall | size_class=≥1k")]
    spacetime = [("AP @ 10 km\n|Δt| ≤ 1 h", "AP tau=1 h"), ("AP @ 10 km\n|Δt| ≤ 2 h", "AP tau=2 h")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), gridspec_kw=dict(width_ratios=[5, 2.2]), sharey=True)
    w = 0.26
    for ax, cats in zip(axes, (place, spacetime)):
        x = np.arange(len(cats))
        for k, (lab, meth, tvar, col) in enumerate(series):
            if ax is axes[0]:
                ms = [_mean_std(res.loc[(meth, kk), c]) for _, kk, c in cats]
            else:
                ms = [_mean_std(tim.loc[(meth, tvar, 10), c]) for _, c in cats]
            v, s = np.array(ms).T
            xs = x + (k - 1) * (w + 0.01)
            ax.bar(xs, v, width=w, color=col, label=lab, yerr=s if s.any() else None,
                   error_kw=dict(lw=0.8, ecolor=E.INK2))
            if k > 0:
                for xi, vi, si in zip(xs, v, s):
                    ax.text(xi, vi + si + 0.02, f"{vi + 1e-9:.2f}", ha="center", fontsize=7.5,
                            color=E.INK if k == 2 else E.INK2)
        ax.set_xticks(x, [c[0] for c in cats], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.08)
    axes[0].set_title("place (3 seeds, mean ± std)")
    axes[1].set_title("place and ignition time")
    axes[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.2), fontsize=8.5)
    fig.suptitle("Single test 2024–2025 (232 targets)", x=0.01, ha="left", y=1.06, fontsize=10, weight="bold")
    save(fig, "test_summary_2025.png")


def recall_by_context():
    groups = [  # (label, n, model, baseline) — recall @ 10 km, validation, cnn3d_final ensemble
        ("another target ≤ 2 cells,\nsame period", 52, 0.44, 0.37),
        ("ignition next to an\nactive fire (6 h history)", 72, 0.75, 0.31),
        ("same place burned\n6–78 h before", 89, 0.89, 0.87),
        ("fresh (nothing nearby\nin the 78 h before)", 242, 0.95, 0.93),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(groups))[::-1]
    h = 0.36
    ax.barh(y + h / 2 + 0.01, [g[3] for g in groups], height=h, color=E.BASE, label="baseline")
    ax.barh(y - h / 2 - 0.01, [g[2] for g in groups], height=h, color=E.BLUE, label="3D CNN")
    for yi, g in zip(y, groups):
        ax.text(g[2] + 0.01, yi - h / 2 - 0.01, f"{g[2]:.2f}", va="center", fontsize=8)
        ax.text(g[3] + 0.01, yi + h / 2 + 0.01, f"{g[3]:.2f}", va="center", fontsize=8, color=E.INK2)
    ax.set_yticks(y, [f"{g[0]}  (n = {g[1]})" for g in groups], fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("recall @ 10 km (validation 2015–16)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Where the model wins, and where it still fails")
    save(fig, "recall_by_context.png")


def quantisation_floor():
    """Pixel quantisation floor: ignition points spread uniformly over a native cell, all estimated by the
    cell centre. Simulation (no data); measured medians from evaluation_cnn3d_st.md §3.1 for reference."""
    rng = np.random.default_rng(0)
    n = 200_000
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw=dict(width_ratios=[1, 1.45]))
    d = np.hypot(*rng.uniform([-KM_EW / 2, -KM_NS / 2], [KM_EW / 2, KM_NS / 2], (n, 2)).T)   # SEVIRI cell

    # (a) one SEVIRI cell and its neighbours
    ax = axes[0]
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            centre = (di, dj) == (0, 0)
            ax.add_patch(plt.Rectangle((dj * KM_EW - KM_EW / 2, di * KM_NS - KM_NS / 2), KM_EW, KM_NS,
                                       facecolor=E.NEUTRAL if centre else "white", edgecolor=E.BASE, lw=1.0))
    pts = rng.uniform([-KM_EW / 2, -KM_NS / 2], [KM_EW / 2, KM_NS / 2], (30, 2))
    for x, y in pts:
        ax.plot([0, x], [0, y], color=E.BASE, lw=0.8, zorder=2)
    ax.scatter(pts[:, 0], pts[:, 1], s=26, marker="*", color=E.ORANGE, zorder=3, label="ICNF ignition points")
    ax.scatter([0], [0], s=60, marker="+", lw=2, color=E.INK, zorder=4, label="cell centre = estimate")
    med = np.median(d)
    ax.add_patch(plt.Circle((0, 0), med, fill=False, ls="--", lw=1.2, color=E.BLUE, zorder=3))
    ax.annotate(f"median distance\n{med:.2f} km", (med * 0.71, med * 0.71), xytext=(KM_EW / 2 + 0.3, KM_NS / 2 + 0.6),
                color=E.BLUE, fontsize=8, ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=E.BLUE, lw=0.8))
    ax.annotate("", xy=(KM_EW / 2, -KM_NS / 2 - 0.35), xytext=(-KM_EW / 2, -KM_NS / 2 - 0.35),
                arrowprops=dict(arrowstyle="<->", color=E.INK2, lw=0.9))
    ax.text(0, -KM_NS / 2 - 0.55, f"{KM_EW} km", ha="center", va="top", fontsize=8, color=E.INK2)
    ax.annotate("", xy=(-KM_EW / 2 - 0.35, KM_NS / 2), xytext=(-KM_EW / 2 - 0.35, -KM_NS / 2),
                arrowprops=dict(arrowstyle="<->", color=E.INK2, lw=0.9))
    ax.text(-KM_EW / 2 - 0.5, 0, f"{KM_NS} km", ha="right", va="center", fontsize=8, color=E.INK2, rotation=90)
    ax.set_xlim(-1.5 * KM_EW, 1.5 * KM_EW); ax.set_ylim(-1.5 * KM_NS, 1.5 * KM_NS)
    ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.08), fontsize=7.5, ncol=1, handletextpad=0.3)
    ax.set_title("(a) one SEVIRI cell over Portugal", y=1.1)

    # (b) distance to the cell centre, SEVIRI and a 1 km sensor
    ax = axes[1]
    grids = [("SEVIRI, 3.2 × 4.5 km cells", KM_EW, KM_NS, E.BLUE),
             ("1 km sampling (MTG FCI), 1.07 × 1.5 km", KM_EW / 3, KM_NS / 3, E.AQUA)]
    r = np.linspace(0, 3.2, 400)
    for k, (name, w_, h_, col) in enumerate(grids):
        dd = d if k == 0 else np.hypot(*rng.uniform([-w_ / 2, -h_ / 2], [w_ / 2, h_ / 2], (n, 2)).T)
        ax.plot(r, (dd[:, None] <= r[None]).mean(0), color=col, lw=2.2, label=name)
        m = np.median(dd)
        ax.plot([m, m], [0, 0.5], color=col, lw=1, ls=":")
        ax.text(m + 0.05, 0.47, f"median\n{m:.2f} km", color=col, fontsize=7.8, ha="left", va="top")
    ax.axhline(0.5, color=E.BASE, lw=0.8, ls=":")
    within2 = (d <= 2).mean()
    ax.plot([2], [within2], "o", color=E.BLUE, ms=5)
    ax.annotate(f"only {within2:.0%} within 2 km,\neven with the perfect cell", (2, within2), xytext=(2.15, 0.6),
                fontsize=7.8, color=E.INK2, arrowprops=dict(arrowstyle="-", color=E.BASE, lw=0.8))
    measured = [("pixel quantisation (real ICNF points)", 1.52), ("oracle: nearest detected cell", 1.61),
                ("cnn3d_st, ensemble + log-parabola", 1.82), ("cnn3d_st hits @ 5 km", 2.02)]
    for k, (lab, v) in enumerate(measured):
        ax.plot([v], [1.035], marker="v", color=E.INK2 if k < 2 else E.ORANGE, ms=6, clip_on=False)
        ax.text(v, 1.06, str(k + 1), ha="center", va="bottom", fontsize=7, color=E.INK2)
    fig.text(0.01, -0.13, "Measured medians on validation 2015–16 (markers ▼ in b):  "
             + "   ".join(f"({k + 1}) {lab} {v:.2f} km" for k, (lab, v) in enumerate(measured[:2])) + "\n"
             + "   ".join(f"({k + 3}) {lab} {v:.2f} km" for k, (lab, v) in enumerate(measured[2:]))
             + ".  Curves: ignition points spread uniformly over one cell (simulation). The model sits 0.2–0.4 km above the oracle,\n"
             "which is not attainable: it uses the label to pick the cell.", fontsize=7.4, color=E.INK2, ha="left", linespacing=1.5)
    ax.set_xlim(0, 3.2); ax.set_ylim(0, 1.0)
    ax.set_xlabel("distance from the ICNF point to the cell centre [km]")
    ax.set_ylabel("share of ignition points")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=1)
    ax.set_title("(b) how close a cell-based estimate can get", y=1.1)
    fig.suptitle("Pixel quantisation floor: knowing the right cell is not enough to get closer than about 1.5 km",
                 x=0.01, ha="left", y=1.12, fontsize=10, weight="bold")
    save(fig, "quantisation_floor.png")


def focal_loss():
    p = np.linspace(0.005, 0.995, 400)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    ax = axes[0]
    ax.plot(p, -np.log(p), color=E.BASE, lw=2, label="cross-entropy")
    ax.plot(p, -(1 - p) ** 2 * np.log(p), color=E.BLUE, lw=2, label="focal: (1 − p)² weight")
    ax.set_title("ignition pixel (y = 1)")
    ax.set_xlabel("predicted probability p")
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(p, -np.log(1 - p), color=E.BASE, lw=2, label="cross-entropy")
    ax.plot(p, -p ** 2 * np.log(1 - p), color=E.BLUE, lw=2, label="focal, far away (y = 0)")
    ax.plot(p, -(1 - 0.6) ** 4 * p ** 2 * np.log(1 - p), color=E.AQUA, lw=2, ls="--",
            label="focal, next to ignition (y = 0.6)")
    ax.set_title("background pixel")
    ax.set_xlabel("predicted probability p")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_ylim(0, 4)
        ax.set_xlim(0, 1)
    save(fig, "focal_loss.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    georef_offset_by_year()
    ap_progression()
    test_summary()
    test_summary_2025()
    recall_by_context()
    focal_loss()
    quantisation_floor()
