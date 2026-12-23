"""Fig. 2: prediction on the external cohort, four panels.

(a) AUROC of the 24-hour simulation against carrying the first window forward; (b) simulated and observed recovery
after a hypotensive window; (c) mortality AUROC with its 95 % interval; (d) mortality calibration by decile. Serif
lettering and colours matching Fig. 1, no titles or statements on the figure. Reads the aggregate tables in
figures/data_main/ and results/table4_mortality.csv. Final width 174 mm (6.85 in), smallest text 7 pt.

  python figures/fig2_prediction.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager

MODEL = "CTA-DBN"                                   # the name shown in the legends
HERE = Path(__file__).resolve().parent
dm, out3 = HERE / "data_main", HERE.parent / "results"
for f in sorted((HERE / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(f))
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif", "mathtext.it": "Liberation Serif:italic",
         "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42}
CTA, GREY, LGREY, BLACK = "#0070C0", "#7F7F7F", "#BFBFBF", "#000000"
GBDT_C, LR_C = "#404040", "#A6A6A6"


def letter(ax, s, dx):
    ax.text(dx, 1.04, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def fig2():
    mpl.rcParams.update(STYLE)
    E = pd.read_csv(dm / "sim_multistep_events.csv"); Cc = pd.read_csv(dm / "sim_calibration_carevue.csv")
    M = pd.read_csv(out3 / "table4_mortality.csv").set_index("Method"); K = pd.read_csv(dm / "mortality_calibration.csv")
    fig = plt.figure(figsize=(6.85, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], hspace=0.48, wspace=0.42, left=0.10, right=0.985, top=0.95, bottom=0.09)
    a = fig.add_subplot(gs[0, 0])
    for key, lab, mk, dy in (("Lactate >= 4 mmol/L", "Lactate ≥ 4", "D", -0.022), ("SOFA >= 10", "SOFA ≥ 10", "s", 0.022), ("MAP < 65 mmHg", "MAP < 65", "o", 0.0)):
        e = E[E.event == key].sort_values("hours")
        a.plot(e.hours, e.auroc_same_as_now, ls=(0, (4, 2)), color=GREY, marker=mk, ms=3.4, mfc="white", mec=GREY, lw=1.0)
        a.plot(e.hours, e.auroc_model, "-", color=CTA, marker=mk, ms=3.4, lw=1.4)
        a.text(25.0, e.auroc_model.iloc[-1] + dy, lab, va="center")
    a.set_xticks(range(4, 25, 4)); a.set_xlim(3, 32); a.spines["bottom"].set_bounds(3, 24); a.set_ylim(0.55, 1.03)
    a.set_xlabel("Hours after the first window"); a.set_ylabel("AUROC")
    a.legend([Line2D([], [], color=CTA, lw=1.4), Line2D([], [], color=GREY, lw=1.0, ls=(0, (4, 2)))], [f"{MODEL} simulation", "same as now"],
             loc="upper right", handlelength=2.2, bbox_to_anchor=(1.0, 1.05))
    letter(a, "a", -0.20)
    b = fig.add_subplot(gs[0, 1])
    q = Cc[(Cc.cohort == "hypotensive pool") & (Cc.group == "All hypotensive windows")].sort_values("hours"); hh = np.r_[0, q.hours]
    b.plot(hh, np.r_[0, q.pred_p_map65], "-", color=CTA, lw=1.4, marker="o", ms=3.0, label="simulated", zorder=3)
    b.plot(hh, np.r_[0, q.obs_p_map65], ls=(0, (4, 2)), color=BLACK, lw=1.1, marker="o", ms=3.4, mfc="white", mec=BLACK, label="observed", zorder=3)
    b.set_xticks(range(0, 25, 4)); b.set_xlim(-0.8, 24.8); b.set_ylim(0, 0.85); b.legend(loc="lower right", handlelength=2.0)
    b.set_xlabel("Hours after MAP < 65 mmHg"); b.set_ylabel("Share with MAP ≥ 65 mmHg"); letter(b, "b", -0.24)
    c = fig.add_subplot(gs[1, 0])
    rows = [("CTA-DBN", MODEL, CTA), ("GBDT", "GBDT", GBDT_C), ("LR", "LR", LR_C), ("SAPS-II", "SAPS-II", LGREY), ("OASIS", "OASIS", LGREY)]
    for i, (key, lab, col) in enumerate(rows):
        r = M.loc[key]; c.plot([r["AUROC lo"], r["AUROC hi"]], [i, i], color=col, lw=1.6, solid_capstyle="butt")
        c.plot(r.AUROC, i, "o", color=col, ms=5.0, mec="white", mew=0.6, zorder=3)
    c.set_yticks(range(len(rows))); c.set_yticklabels([l for _, l, _ in rows]); c.set_ylim(len(rows) - 0.4, -0.6)
    c.set_xlim(0.6, 0.83); c.set_xticks([0.6, 0.7, 0.8]); c.set_xlabel("AUROC, in-hospital death"); letter(c, "c", -0.20)
    d = fig.add_subplot(gs[1, 1]); d.plot([0, 0.7], [0, 0.7], ls=(0, (4, 2)), color=LGREY, lw=0.9, zorder=1)
    for mdl, lab, col, mk in (("lr", "LR", LR_C, "^"), ("gbdt", "GBDT", GBDT_C, "s"), ("cta", MODEL, CTA, "o")):
        k = K[K.model == mdl].sort_values("decile")
        d.plot(k.mean_predicted, k.observed, "-", color=col, marker=mk, ms=3.0, lw=1.1, zorder=3 if mdl == "cta" else 2, label=lab)
    d.set_xlim(0, 0.7); d.set_ylim(0, 0.7); d.set_xticks([0, 0.2, 0.4, 0.6]); d.set_yticks([0, 0.2, 0.4, 0.6])
    h, l = d.get_legend_handles_labels(); d.legend(h[::-1], l[::-1], loc="upper left", handlelength=1.6, bbox_to_anchor=(-0.02, 1.04))
    d.set_xlabel("Predicted risk"); d.set_ylabel("Observed death rate"); letter(d, "d", -0.24)
    return fig


if __name__ == "__main__":
    f = fig2(); f.savefig(HERE / "Fig2_prediction.png"); plt.close(f); print("saved Fig2_prediction")
