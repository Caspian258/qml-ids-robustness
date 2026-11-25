"""Appendix figures, read only from versioned CSV files. Nothing is simulated or recomputed.

Inputs (all under results/):
  r_of_p_seeds.csv                 R(p) on the evaluation set, FakeBrisbane, 5 shot seeds + exact.
  a_of_p_seeds.csv                 A(p), used by the ZNE-only copy of the main R(p) figure.
  adv_constraints_ideal_val.csv    used only to pick the main eps (same rule as plot_r_of_p.py).
  classical_control.csv            attack B on VQC, logistic regression and RF, own threshold.
  wilson_intervals.csv             95% Wilson intervals for the classical_control.csv rows.
  classical_control_matched_fpr.csv  attack B at matched validation FPR.
  cairo_sensitivity_seeds.csv      R(p) with the FakeCairoV2 noise model.
  adaptive_restarts.csv            stronger adaptive attack (5 starts, 50 steps, 300 flows).

Outputs (default results/figures/, change with --out-dir):
  asr_vs_eps.pdf         Free attack ASR vs eps, one curve per lambda, readout mitigation.
  zne_only.pdf           Main R(p) figure (plot_r_of_p.py) with only the ZNE-only configurations.
  asr_by_family.pdf      Free attack ASR per attack family vs lambda, eps = 0.372 and 1.0, readout.
  classical_control.pdf  Attack B ASR vs eps per model (own threshold) and at matched FPR.
  cairo.pdf              Exact free attack ASR, eps = 0.372, FakeCairoV2 vs FakeBrisbane, per QEM
                         configuration, with the stronger adaptive attack points.

Conventions: "shots" rows have seed >= 0 (mean +- standard deviation over 5 seeds, solid lines);
"exact" rows have seed = -1 (N = infinity, dotted lines). Sizes follow the IEEE column widths
(3.5 in single column, 7.16 in double column). Series differ by marker and line style as well as
color, so the figures stay readable in black and white.
"""

import argparse
import os
import subprocess

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")                                    # no window: write files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts import plot_r_of_p as rp

R_CSV = "results/r_of_p_seeds.csv"
CC_CSV = "results/classical_control.csv"
WILSON_CSV = "results/wilson_intervals.csv"
MFPR_CSV = "results/classical_control_matched_fpr.csv"
CAIRO_CSV = "results/cairo_sensitivity_seeds.csv"
RESTARTS_CSV = "results/adaptive_restarts.csv"
OUT_DIR = "results/figures"

COL_W, DCOL_W = 3.5, 7.16                                # IEEE single and double column width (in)
FAMILIES = ["Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINESTYLES = ["-", "--", "-.", (0, (5, 1, 1, 1, 1, 1))]
# QEM configurations of the main R(p) figure: (config, extrap, label)
QEM = [("none", "-", "No QEM"), ("readout", "-", "Readout"),
       ("both", "richardson", "Readout + ZNE (Richardson)"), ("both", "linear", "Readout + ZNE (linear)")]
# ZNE-only configurations, drawn with the plot_r_of_p.py code: (config, extrap, label, color)
ZNE_ONLY = [("zne", "richardson", "ZNE only (Richardson)", "C4"),
            ("zne", "linear", "ZNE only (linear)", "C5")]
MODELS = [("vqc", "VQC", "C0", "o", "-"), ("logreg", "Logistic", "C1", "s", "--"),
          ("rf", "Random forest", "C2", "^", "-.")]
LAM_TICKS = [0, 0.5, 1, 2, 4, 8, 16, 24]
# A matched-FPR cell counts as matched if the realized validation FPR is within FPR_TOL of the
# target f. The threshold rule gives validation FPR <= f; scores with few distinct values (RF, and
# tied angles in the logistic regression) can leave it well below f. Cells that miss the target are
# drawn with hollow markers and the reached FPR, not as a matched comparison. The same rule applies
# to every model.
FPR_TOL = 0.02


def git_commit():
    # git_commit: short hash of HEAD, stored in the PDF metadata
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def set_style():
    # set_style: small readable fonts for column-width figures
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "lines.linewidth": 1.2, "lines.markersize": 4, "pdf.fonttype": 42})


def save(fig, out_dir, name):
    # save: write one PDF with the commit in its metadata and print its path
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight", metadata={"Subject": f"Generated from commit {git_commit()}"})
    plt.close(fig)
    print(f"Saved {path}")
    return path


def lam_axis(ax, lams):
    # lam_axis: symlog x axis over the lambda grid (the grid contains 0)
    ax.set_xscale("symlog", linthresh=1)
    ticks = [t for t in LAM_TICKS if np.any(np.isclose(lams, t))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"Noise scale $\lambda$")


def is_cfg(d, cfg, ex):
    # is_cfg: boolean mask of the rows of one QEM configuration
    return (d["config"] == cfg) & (d["extrap"] == ex)


def shots_and_exact(d):
    # shots_and_exact: split rows into shot seeds (seed >= 0) and exact rows (seed < 0)
    return d[d["seed"] >= 0], d[d["seed"] < 0]


def fig_asr_vs_eps(r, out_dir):
    # fig_asr_vs_eps: free attack ASR vs eps per lambda, readout mitigation; eps = 0 is the floor
    d = r[is_cfg(r, "readout", "-")]
    sh, ex = shots_and_exact(d)
    lams = np.sort(d["lam"].unique())
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(lams)))
    fig, ax = plt.subplots(figsize=(COL_W, 3.3))
    print("\nasr_vs_eps (readout): lambda, eps, mean ASR (shots), exact ASR")
    for i, lam in enumerate(lams):
        # floor (variant none, eps = 0) plus the free attack at each eps > 0
        rows_sh = sh[np.isclose(sh["lam"], lam) & sh["variant"].isin(["none", "free"])]
        rows_ex = ex[np.isclose(ex["lam"], lam) & ex["variant"].isin(["none", "free"])]
        g = rows_sh.groupby("eps")["ASR"].agg(["mean", "std"])
        e = rows_ex.groupby("eps")["ASR"].mean().reindex(g.index)
        ax.errorbar(g.index, g["mean"], yerr=g["std"], color=colors[i], marker=MARKERS[i % 8],
                    capsize=1.5, elinewidth=0.7, label=f"{lam:g}")
        ax.plot(e.index, e.values, color=colors[i], ls=":", lw=0.9)
        for eps in g.index:
            print(f"  {lam:5g} {eps:6.4f} {g.loc[eps, 'mean']:.4f} {e.loc[eps]:.4f}")
    ax.plot([], [], color="0.3", ls=":", label="Exact")
    ax.set_xlabel(r"Perturbation budget $\varepsilon$")
    ax.set_ylabel("ASR (free attack)")
    ax.set_title("Readout mitigation (solid: mean ± sd of 5 seeds)", loc="left")
    ax.grid(alpha=0.3)
    h, lab = ax.get_legend_handles_labels()
    lab = [x if x == "Exact" else rf"$\lambda$ = {x}" for x in lab]
    ax.legend(h, lab, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
              columnspacing=1.0, handlelength=1.8)
    return save(fig, out_dir, "asr_vs_eps.pdf")


def fig_zne_only(out_dir):
    # fig_zne_only: run the main R(p) figure code of plot_r_of_p.py with the ZNE-only configurations
    old = rp.CONFIGS, rp.OUT
    rp.CONFIGS, rp.OUT = ZNE_ONLY, os.path.join(out_dir, "zne_only.pdf")
    try:
        rp.main()
    finally:
        rp.CONFIGS, rp.OUT = old
    plt.close("all")
    return os.path.join(out_dir, "zne_only.pdf")


def fig_asr_by_family(r, out_dir):
    # fig_asr_by_family: free attack ASR per attack family vs lambda, readout, eps = 0.372 and 1.0
    d = r[is_cfg(r, "readout", "-") & (r["variant"] == "free")]
    sh, ex = shots_and_exact(d)
    lams = np.sort(d["lam"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(DCOL_W, 2.6), sharey=True)
    for ax, eps, tag in zip(axes, (0.372, 1.0), ("a", "b")):
        print(f"\nasr_by_family (readout), eps = {eps}: family, mean ASR by lambda {lams.tolist()}")
        for j, fam in enumerate(FAMILIES):
            col = f"ASR_{fam}"
            g = sh[np.isclose(sh["eps"], eps)].groupby("lam")[col].agg(["mean", "std"]).reindex(lams)
            e = ex[np.isclose(ex["eps"], eps)].groupby("lam")[col].mean().reindex(lams)
            ax.errorbar(lams, g["mean"], yerr=g["std"], color=f"C{j}", marker=MARKERS[j],
                        capsize=1.5, elinewidth=0.7, label=fam)
            ax.plot(lams, e.values, color=f"C{j}", ls=":", lw=0.9)
            print(f"  {fam:15s} {np.round(g['mean'].values, 3)}")
        lam_axis(ax, lams)
        ax.set_title(f"({tag}) Free attack, $\\varepsilon$ = {eps:g}, readout mitigation", loc="left")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ASR within family")
    axes[0].plot([], [], color="0.3", ls=":", label="Exact")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save(fig, out_dir, "asr_by_family.pdf")


def fig_classical_control(out_dir):
    # fig_classical_control: (a) attack B ASR vs eps per model at its own coverage threshold,
    # evaluation set, population own, exhaustive search; (b) attack B at matched validation FPR
    cc = pd.read_csv(CC_CSV)
    w = pd.read_csv(WILSON_CSV)
    m = pd.read_csv(MFPR_CSV)
    cc = cc[(cc["set"] == "eval") & (cc["population"] == "own") & (cc["variant"] == "B")
            & (cc["method"] == "exhaustive")]
    w = w[(w["set"] == "eval") & (w["source"] == "classical_control") & (w["population"] == "own")
          & (w["variant"] == "B") & (w["method"] == "exhaustive")]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DCOL_W, 2.6))
    print("\nclassical_control (a): model, eps, ASR, Wilson lo, hi")
    for model, label, col, mk, ls in MODELS:
        d = cc[cc["model"] == model].sort_values("eps")
        wi = w[w["model"] == model].set_index("eps").reindex(d["eps"])
        assert np.allclose(wi["rate"].values, d["ASR"].values), f"Wilson rows do not match ASR ({model})"
        yerr = np.vstack([d["ASR"].values - wi["wilson_lo"].values, wi["wilson_hi"].values - d["ASR"].values])
        ax_a.errorbar(d["eps"], d["ASR"], yerr=yerr, color=col, marker=mk, ls=ls, capsize=1.5,
                      elinewidth=0.7, label=label)
        for _, row in d.iterrows():
            print(f"  {model:7s} {row['eps']:6.4f} {row['ASR']:.4f}")
    ax_a.set_xlabel(r"Perturbation budget $\varepsilon$")
    ax_a.set_ylabel("ASR (attack B)")
    ax_a.set_title("(a) Own coverage threshold, evaluation set", loc="left")
    ax_a.grid(alpha=0.3)

    m = m[m["population"] == "own"]
    print("\nclassical_control (b): model, target FPR, eps, val FPR, eval FPR, ASR, matched")
    for k, (model, label, col, mk, _) in enumerate(MODELS):
        for eps, ls in ((1.0, "-"), (0.0844, ":")):
            d = m[(m["model"] == model) & np.isclose(m["eps"], eps)].sort_values("f")
            yerr = np.vstack([d["ASR"] - d["ASR_lo"], d["ASR_hi"] - d["ASR"]])
            ax_b.errorbar(d["f"], d["ASR"], yerr=yerr, color=col, ls=ls, capsize=1.5, elinewidth=0.7)
            for _, row in d.iterrows():
                matched = row["f"] - row["val_FPR"] <= FPR_TOL
                ax_b.plot(row["f"], row["ASR"], ls="none", marker=mk, color=col,
                          mfc=col if matched else "white", zorder=3)
                if not matched and eps == 1.0:          # one note per point, stacked by model
                    ax_b.annotate(f"val FPR {row['val_FPR']:.3f}", (row["f"], row["ASR"]),
                                  xytext=(3, 6 + 9 * k), textcoords="offset points", ha="left",
                                  fontsize=6, color=col)
                print(f"  {model:7s} {row['f']:.2f} {eps:6.4f} {row['val_FPR']:.3f} "
                      f"{row['eval_FPR']:.3f} {row['ASR']:.4f} {'yes' if matched else 'no'}")
    ax_b.set_xticks(sorted(m["f"].unique()))
    ax_b.set_xlim(0.1, 0.82)                             # room for the note at f = 0.67
    ax_b.set_xlabel("Target validation FPR")
    ax_b.set_ylabel("ASR (attack B)")
    ax_b.set_title("(b) Matched FPR, evaluation set", loc="left")
    ax_b.grid(alpha=0.3)
    ax_b.plot([], [], color="0.3", ls="-", label=r"$\varepsilon$ = 1")
    ax_b.plot([], [], color="0.3", ls=":", label=r"$\varepsilon$ = 0.0844")
    ax_b.plot([], [], color="0.3", ls="none", marker="o", mfc="white", label="FPR target not reached")
    h, lab = ax_a.get_legend_handles_labels()
    h2, lab2 = ax_b.get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save(fig, out_dir, "classical_control.pdf")


def fig_cairo(r, out_dir, eps=0.372):
    # fig_cairo: exact free attack ASR vs lambda, FakeCairoV2 vs FakeBrisbane, one panel per QEM
    # configuration, plus the stronger adaptive attack (5 starts, 50 steps, 300-flow subsample)
    c = pd.read_csv(CAIRO_CSV)
    st = pd.read_csv(RESTARTS_CSV)
    pick = lambda d: d[(d["seed"] < 0) & (d["variant"] == "free") & np.isclose(d["eps"], eps)]
    c, b = pick(c), pick(r)
    lams_c = np.sort(c["lam"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(DCOL_W, 4.4), sharex=True, sharey=True)
    for k, (ax, (cfg, ex, label)) in enumerate(zip(axes.ravel(), QEM)):
        dc = c[is_cfg(c, cfg, ex)].sort_values("lam")
        db = b[is_cfg(b, cfg, ex)].sort_values("lam")
        ax.plot(db["lam"], db["ASR"], color="C0", marker="s", ls="--", mfc="white", label="FakeBrisbane")
        ax.plot(dc["lam"], dc["ASR"], color="C3", marker="o", ls="-", label="FakeCairoV2")
        print(f"\ncairo, {label}, eps = {eps}: exact ASR")
        print(f"  Cairo    lam {dc['lam'].tolist()} ASR {np.round(dc['ASR'].values, 4).tolist()}")
        print(f"  Brisbane lam {db['lam'].tolist()} ASR {np.round(db['ASR'].values, 4).tolist()}")
        s = st[(st["config"] == cfg) & np.isclose(st["eps"], eps)]
        for _, row in s.iterrows():
            cairo = row["backend"] == "FakeCairoV2"
            ax.plot(row["lam"], row["ASR_strong"], ls="none", marker="*", ms=9,
                    color="C3" if cairo else "C0", mfc="C3" if cairo else "white", mec="C3" if cairo else "C0")
            print(f"  adaptive strong {row['backend']} lam {row['lam']:g}: {row['ASR_strong']:.4f} (n = {row['n_flows']})")
        lam_axis(ax, np.union1d(lams_c, b["lam"].unique()))
        if k < 2:
            ax.set_xlabel("")
        ax.set_title(f"({'abcd'[k]}) {label}", loc="left")
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Exact ASR, $\\varepsilon$ = {eps:g}")
    axes[0, 0].plot([], [], ls="none", marker="*", ms=9, color="0.3",
                    label="adaptive, 300-flow subset")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, out_dir, "cairo.pdf")


def main():
    # main: parse the output directory and draw every appendix figure
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", default=OUT_DIR, help="directory for the PDF files")
    args = p.parse_args()
    set_style()
    r = pd.read_csv(R_CSV)
    fig_asr_vs_eps(r, args.out_dir)
    fig_asr_by_family(r, args.out_dir)
    fig_classical_control(args.out_dir)
    fig_cairo(r, args.out_dir)
    plt.rcdefaults()                                     # the ZNE-only copy keeps the main figure style
    fig_zne_only(args.out_dir)


if __name__ == "__main__":
    main()
