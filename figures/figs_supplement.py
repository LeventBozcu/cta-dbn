"""Figs. S1-S5 of the supplement, drawn from the aggregate numbers in figures/data/ and figures/data_main/.

S1 the simulated event rates, S2 the mortality curves, S3 the pairing sensitivity, S4 the distribution of the filtered
latent severity state, S5 the treatment levels. Same style as Figs. 2 and 3.

  python figures/figs_supplement.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
for f in (HERE / "fonts").glob("*.ttf"):            # Liberation Serif (Times New Roman metrics) if the system lacks it
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif", "mathtext.it": "Liberation Serif:italic",
                     "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.title_fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 600, "savefig.bbox": "tight",
                     "hatch.linewidth": 0.5})
D, DM = HERE / "data", HERE / "data_main"
CTA, GBDT_C, LR_C, GREY, LGREY = "#0070C0", "#404040", "#A6A6A6", "#7F7F7F", "#BFBFBF"
GR = [("SOFA 0-2", "SOFA < 6", "#A9D18E", "o"), ("SOFA 3", "SOFA 6–9", "#3A9A4A", "s"), ("SOFA 4", "SOFA ≥ 10", "#1E4D24", "D")]
XL = {"IV": ["none", "< 500", "500–\n1,000", "1,000–\n2,000", "≥ 2,000"], "VP": ["none", "< 0.08", "0.08–\n0.20", "0.20–\n0.45", "≥ 0.45"]}
XLAB = {"IV": "IV fluid in the 4-h window (mL)", "VP": "Vasopressor, norepinephrine equivalent (µg/kg/min)"}


def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.04, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def figS2():
    roc, pr, S = pd.read_csv(D / "mortality_roc.csv"), pd.read_csv(D / "mortality_pr.csv"), pd.read_csv(D / "mortality_summary.csv").set_index("model")
    M = [("cta", "CTA-DBN", CTA, "-"), ("gbdt", "GBDT", GBDT_C, "-"), ("lr", "LR", LR_C, "-"), ("sapsii", "SAPS-II", GREY, (0, (4, 1.6))), ("oasis", "OASIS", GREY, (0, (1, 1.2)))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.85, 3.1), layout="constrained")
    for key, name, col, ls in M[::-1]:
        r = roc[roc.model == key]; a.plot(r.fpr, r.tpr, color=col, ls=ls, lw=1.2, label=name, zorder=3 if key == "cta" else 2)
        p = pr[pr.model == key]; b.plot(p.recall, p.precision, color=col, ls=ls, lw=1.2, zorder=3 if key == "cta" else 2)
    a.plot([0, 1], [0, 1], color=LGREY, lw=0.8, ls="--"); b.axhline(S.prevalence.iloc[0], color=LGREY, lw=0.8, ls="--")
    a.set(xlim=(0, 1), ylim=(0, 1.0), xlabel="False positive rate", ylabel="True positive rate")
    b.set(xlim=(0, 1), ylim=(0, 1.0), xlabel="Recall", ylabel="Precision")
    for ax in (a, b): ax.set_aspect("equal", adjustable="box")
    h, l = a.get_legend_handles_labels(); a.legend(h[::-1], l[::-1], loc="lower right", handlelength=2.0)
    letter(a, "a", -0.22); letter(b, "b", -0.22)
    return fig


def figS3():
    Wf = pd.read_csv(D / "treatment_response.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.85, 2.7), layout="constrained")
    for ax, t, lt in ((axs[0], "IV", "a"), (axs[1], "VP", "b")):
        ax.axhline(0, color=LGREY, lw=0.7)
        for g, lab, col, mk in GR:
            for p, ls in (("same", "-"), ("next", (0, (4, 2)))):
                q = Wf[(Wf.pairing == p) & (Wf.treatment == t) & (Wf.group == g)].sort_values("level")
                ax.plot(np.r_[0, q.level], np.r_[0, q.value], ls=ls, color=col, marker=mk, ms=3.2, lw=1.2, mfc=col if p == "same" else "white")
        ax.set_xticks(range(5)); ax.set_xticklabels(XL[t]); ax.set_xlabel(XLAB[t]); ax.set_xlim(-0.3, 4.3)
        ax.set_ylabel("Change in P(MAP ≥ 65 mmHg)\nin the next 4 h, vs none"); letter(ax, lt, -0.2)
    hs = [Line2D([], [], color=c, marker=m, lw=1.2, ms=3.2) for _, _, c, m in GR] + [Line2D([], [], color="black", lw=1.2), Line2D([], [], color="black", lw=1.2, ls=(0, (4, 2)))]
    fig.legend(hs, [l for _, l, _, _ in GR] + ["treatment in the same window", "treatment in the next window"], loc="outside lower center", ncol=3,
               handlelength=2.0, columnspacing=1.2)
    return fig


def figS4():
    H = pd.read_csv(DM / "sim_latent_severity.csv").set_index("group")
    rows = [("Early sepsis (SOFA < 6, lactate < 2)", "Early sepsis"), ("High lactate (>= 4 mmol/L)", "High lactate"),
            ("Fluid overload (balance >= 3 L)", "Fluid overload"), ("All hypotensive windows", "All MAP < 65 mmHg")]
    fig, ax = plt.subplots(figsize=(6.85, 2.1), layout="constrained"); cm = plt.get_cmap("YlOrRd")
    cols = [cm(0.12 + 0.11 * k) for k in range(8)]
    for i, (key, _) in enumerate(rows):
        left = 0
        for k in range(8):
            v = H.loc[key, f"H{k + 1}"]; ax.barh(i, v, left=left, color=cols[k], edgecolor="white", lw=0.5, height=0.62); left += v
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Share of windows by latent severity state")
    sm = plt.cm.ScalarMappable(cmap=mpl.colors.ListedColormap(cols), norm=mpl.colors.BoundaryNorm(np.arange(0.5, 9.5), 8))
    cb = fig.colorbar(sm, ax=ax, ticks=range(1, 9), fraction=0.05, pad=0.02); cb.set_label("Latent severity state")
    return fig


def figS1():
    E = pd.read_csv(DM / "sim_multistep_events.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.6), layout="constrained")
    for key, lab, mk, dy in (("MAP < 65 mmHg", "MAP < 65 mmHg", "o", 0.007), ("SOFA >= 10", "SOFA ≥ 10", "s", -0.005), ("Lactate >= 4 mmol/L", "Lactate ≥ 4 mmol/L", "D", 0.0)):
        e = E[E.event == key].sort_values("hours")
        ax.plot(e.hours, e.predicted_rate, "-", color=CTA, lw=1.4)
        ax.plot(e.hours, e.observed_rate, ls="none", marker=mk, ms=4.0, mfc="white", mec="black", mew=0.9)
        ax.text(25.8, e.predicted_rate.iloc[-1] + dy, lab, va="center")
    ax.set_xticks(range(4, 25, 4)); ax.set_xlim(3, 38); ax.spines["bottom"].set_bounds(3, 24); ax.set_ylim(0, 0.2)
    ax.set_xlabel("Hours after the first window"); ax.set_ylabel("Share of stays")
    ax.legend([Line2D([], [], color=CTA, lw=1.4), Line2D([], [], ls="none", marker="o", mfc="white", mec="black")], ["simulated", "observed"],
              loc="upper left", ncol=2, handlelength=2.0)
    return fig


def figS5():
    L = pd.read_csv(D / "treatment_levels.csv")
    S = [("MIMIC-IV, all windows", "MIMIC-IV", "all", "#3d3d3d", None), ("MIMIC-IV, MAP < 65 mmHg", "MIMIC-IV", "hypotensive", "white", "#3d3d3d"),
         ("CareVue, all windows", "CareVue", "all", "#a8a8a8", None), ("CareVue, MAP < 65 mmHg", "CareVue", "hypotensive", "white", "#a8a8a8")]
    fig, axs = plt.subplots(1, 2, figsize=(6.85, 2.7), layout="constrained")
    for ax, t, lt in ((axs[0], "IV", "a"), (axs[1], "VP", "b")):
        x = np.arange(5); w = 0.19
        for k, (lab, coh, sub, fc, hec) in enumerate(S):
            v = L[(L.cohort == coh) & (L.treatment == t) & (L.subset == sub)].sort_values("level").percent.to_numpy()
            ax.bar(x + (k - 1.5) * w, v, w, color=fc, edgecolor=hec or fc, hatch="//////" if hec else None, lw=0.6, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(XL[t]); ax.set_xlabel(XLAB[t]); ax.set_ylabel("Windows (%)"); ax.set_ylim(0, 100); letter(ax, lt, -0.15)
    axs[1].legend(loc="upper right", handlelength=1.6)
    return fig


if __name__ == "__main__":
    for name, f in (("FigS1_event_rates", figS1), ("FigS2_mortality_roc_pr", figS2), ("FigS3_pairing", figS3),
                    ("FigS4_latent_severity", figS4), ("FigS5_treatment_levels", figS5)):
        try:
            fig = f()
        except FileNotFoundError as e:            # a figure whose numbers are not committed (docs/paper_map.md)
            print("skipped", name, "- missing", Path(e.filename).name)
            continue
        fig.savefig(HERE / f"{name}.png"); plt.close(fig); print("saved", name)
