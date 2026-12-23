"""Fig. 3: treatment response, four panels.

(a-b) the dose-response contrast of each treatment in hypotensive windows, by current SOFA, with the model's
interval; (c) strategies held for 24 hours against one decision followed by usual care; (d) the 4-hour contrast in
three clinical phenotypes. Same style as Fig. 2. Reads the aggregate tables in figures/data_main/ only.

  python figures/fig3_treatment_response.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif", "mathtext.it": "Liberation Serif:italic",
         "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42}
CTA, GREY, LGREY, BLACK = "#0070C0", "#7F7F7F", "#BFBFBF", "#000000"
GBDT_C, LR_C = "#404040", "#A6A6A6"


def letter(ax, s, dx):
    ax.text(dx, 1.04, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def fig3(dm):
    mpl.rcParams.update(STYLE)
    Wf = pd.read_csv(dm / "treatment_response.csv"); Pf = pd.read_csv(dm / "sim_strategies_fixed.csv"); Pp = pd.read_csv(dm / "sim_strategies_policy.csv")
    GR = [("SOFA 0-2", "SOFA < 6", "#A9D18E", "o"), ("SOFA 3", "SOFA 6–9", "#3A9A4A", "s"), ("SOFA 4", "SOFA ≥ 10", "#1E4D24", "D")]
    ARMS = [("fluid", "Fluid", "#0070C0"), ("vasopressor", "Vasopressor", "#C55A11"), ("both", "Both", "#7030A0")]
    PHEN = [("Early sepsis (SOFA < 6, lactate < 2)", "Early sepsis"), ("High lactate (>= 4 mmol/L)", "High lactate"),
            ("Fluid overload (balance >= 3 L)", "Fluid overload")]
    ALLW = "All hypotensive windows"
    fig = plt.figure(figsize=(6.85, 5.0))
    outer = fig.add_gridspec(2, 1, hspace=0.55, left=0.095, right=0.985, top=0.95, bottom=0.08)
    top = outer[0].subgridspec(1, 2, wspace=0.06); bot = outer[1].subgridspec(1, 2, wspace=0.30)
    a = fig.add_subplot(top[0]); b = fig.add_subplot(top[1], sharey=a)
    XL = {"IV": ["none", "< 500", "500–\n1,000", "1,000–\n2,000", "≥ 2,000"], "VP": ["none", "< 0.08", "0.08–\n0.20", "0.20–\n0.45", "≥ 0.45"]}
    for ax, t, xlab in ((a, "IV", "IV fluid in the 4-h window (mL)"), (b, "VP", "Vasopressor, norepinephrine equivalent (µg/kg/min)")):
        ax.axhline(0, color=LGREY, lw=0.7, zorder=1)
        for g, lab, col, mk in GR:
            q = Wf[(Wf.pairing == "same") & (Wf.treatment == t) & (Wf.group == g)].sort_values("level"); x = np.r_[0, q.level]
            ax.fill_between(x, np.r_[0, q.lo], np.r_[0, q.hi], color=col, alpha=0.22, lw=0, zorder=1)
            ax.plot(x, np.r_[0, q.value], "-", color=col, marker=mk, ms=3.6, lw=1.4, label=lab, zorder=3)
        ax.set_xticks(range(5)); ax.set_xticklabels(XL[t]); ax.set_xlabel(xlab); ax.set_xlim(-0.3, 4.3)
    a.set_ylim(-0.025, 0.18); a.set_ylabel("Change in P(MAP ≥ 65 mmHg)\nin the next 4 h, vs none")
    plt.setp(b.get_yticklabels(), visible=False)
    b.legend(loc="upper right", handlelength=1.8, title="Current SOFA", title_fontsize=8, alignment="left")
    letter(a, "a", -0.16); letter(b, "b", -0.04)
    c = fig.add_subplot(bot[0]); c.axvspan(12, 24.3, color="#F2F2F2", lw=0, zorder=0)
    for D_, ls, mk, kind in ((Pf, "-", "o", "kept"), (Pp, (0, (4, 2)), "s", "once")):
        none = D_[(D_.group == ALLW) & (D_.arm == "none")].set_index("hours").p_map65
        for arm, lab, col in ARMS:
            q = (D_[(D_.group == ALLW) & (D_.arm == arm)].set_index("hours").p_map65 - none).sort_index()
            c.plot(np.r_[0, q.index], np.r_[0, q.values], ls=ls, color=col, marker=mk, ms=3.0, lw=1.3, mfc="white" if kind == "once" else col, zorder=3)
            if kind == "kept":
                c.text(25.0, q.loc[24], lab, va="center", color=col)
    c.set_xticks(range(0, 25, 4)); c.set_xlim(-0.6, 33); c.spines["bottom"].set_bounds(-0.6, 24.3); c.set_ylim(0, 0.27)
    c.set_xlabel("Hours after the decision"); c.set_ylabel("Change in P(MAP ≥ 65 mmHg)\nvs no treatment")
    c.legend([Line2D([], [], color="black", lw=1.2, marker="o", ms=3), Line2D([], [], color="black", lw=1.2, ls=(0, (4, 2)), marker="s", ms=3, mfc="white")],
             ["kept for 24 h", "once, then usual care"], loc="upper left", handlelength=2.2)
    letter(c, "c", -0.22)
    d = fig.add_subplot(bot[1]); x = np.arange(len(PHEN)); w = 0.26
    for j, (arm, lab, col) in enumerate(ARMS):
        v = [Pp[(Pp.group == key) & (Pp.hours == 4)].set_index("arm").p_map65.pipe(lambda s: s[arm] - s["none"]) for key, _ in PHEN]
        d.bar(x + (j - 1) * w, v, w * 0.92, color=col, label=lab, zorder=2)
    d.set_xticks(x); d.set_xticklabels([lab for _, lab in PHEN]); d.set_ylim(0, 0.2); d.set_xlim(-0.55, 2.55)
    d.set_ylabel("Change in P(MAP ≥ 65 mmHg)\nat 4 h, vs no treatment"); d.legend(loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.8)
    letter(d, "d", -0.22)
    return fig


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    f = fig3(HERE / "data_main"); f.savefig(HERE / "Fig3_treatment_response.png"); plt.close(f)
    print("saved Fig3_treatment_response")
