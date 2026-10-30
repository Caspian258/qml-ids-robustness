"""Figura de la Fase 3: R(p) frente a lambda y compromiso con A(p). No simula nada.

Entradas: results/r_of_p_seeds.csv (a0e330f), results/a_of_p_seeds.csv (2724034) y
results/adv_constraints_ideal_val.csv (6f9ac89).
  (a) Exceso del ataque libre sobre el piso (ASR - piso, pareado por semilla) con el eps principal,
      frente a lambda: media ± desviación de 5 semillas de shots (continua) y ASR exacta (punteada).
  (b) Piso, eps = 0 (continua), y exceso de la variante B con eps = 1 (punteada).
  (c) Compromiso: AUC limpio de A(p) frente a R = 1 - ASR con el eps principal; un punto por lambda.
  (d) FPR en el umbral de cobertura (política R) frente a lambda: costo operativo del detector.
eps principal: el eps > 0 de la rejilla cuyo ASR ideal sin restricciones en validación está más cerca
de 0.5. Regla elegida después de ver R(p): se declara como tal en el paper.
Salida: results/figures/r_of_p.pdf
"""

import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R_CSV = "results/r_of_p_seeds.csv"
A_CSV = "results/a_of_p_seeds.csv"
IDEAL_CSV = "results/adv_constraints_ideal_val.csv"
OUT = "results/figures/r_of_p.pdf"
# CONFIGS: (config, extrap, etiqueta en la figura, color); solo ZNE va al apéndice
CONFIGS = [("none", "-", "No QEM", "C0"), ("readout", "-", "Readout", "C1"),
           ("both", "richardson", "Readout + ZNE (Richardson)", "C2"),
           ("both", "linear", "Readout + ZNE (linear)", "C3")]
LABEL_LAMS = (0.0, 8.0, 16.0, 24.0)                     # lambdas etiquetados en el panel (c)


def git_commit():
    # git_commit: commit actual, se guarda en los metadatos del PDF
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def main_eps():
    # main_eps: eps > 0 de la rejilla cuyo ASR ideal (libre, PGD, validación) está más cerca de 0.5
    t = pd.read_csv(IDEAL_CSV)
    t = t[(t["variant"] == "free") & (t["method"] == "pgd") & (t["eps"] > 0)]
    return float(t.loc[(t["ASR"] - 0.5).abs().idxmin(), "eps"])


def sel(d, cfg, ex, **kw):
    # sel: filas de una configuración de QEM (config, extrap) con condiciones extra; eps con isclose
    m = (d["config"] == cfg) & (d["extrap"] == ex)
    for k, v in kw.items():
        m &= np.isclose(d[k], v) if k == "eps" else (d[k] == v)
    return d[m]


def main():
    # main: agrega por lambda y configuración, dibuja los tres paneles e imprime los valores dibujados
    r, a = pd.read_csv(R_CSV), pd.read_csv(A_CSV)
    eps = main_eps()
    sh, exact = r[r["seed"] >= 0], r[r["seed"] < 0]
    assert (exact[exact["variant"] == "none"]["ASR"] == 0).all(), "el piso exacto debe ser 0"
    lams = np.sort(r["lam"].unique())
    assert np.allclose(lams, np.sort(a["lam"].unique())), "las rejillas de lambda de A(p) y R(p) no coinciden"
    floor = (sh[sh["variant"] == "none"][["lam", "seed", "config", "extrap", "ASR"]]
             .rename(columns={"ASR": "floor"}))
    s = sh.merge(floor, on=["lam", "seed", "config", "extrap"])
    s["excess"] = s["ASR"] - s["floor"]

    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))
    ax = ax.ravel()
    print(f"eps principal = {eps}; lambda = {lams.tolist()}")
    for cfg, ex, label, col in CONFIGS:
        e = sel(s, cfg, ex, variant="free", eps=eps).groupby("lam")["excess"].agg(["mean", "std"]).reindex(lams)
        x_ex = sel(exact, cfg, ex, variant="free", eps=eps).set_index("lam")["ASR"].reindex(lams)
        f = sel(s, cfg, ex, variant="none").groupby("lam")["ASR"].agg(["mean", "std"]).reindex(lams)
        b = sel(s, cfg, ex, variant="B", eps=1.0).groupby("lam")["excess"].mean().reindex(lams)
        asr = sel(sh, cfg, ex, variant="free", eps=eps).groupby("lam")["ASR"].mean().reindex(lams)
        auc = sel(a[a["seed"] >= 0], cfg, ex).groupby("lam")["AUC"].mean().reindex(lams)
        fpr = sel(a[a["seed"] >= 0], cfg, ex).groupby("lam")["FPR_cov_R"].mean().reindex(lams)
        ax[0].errorbar(lams, e["mean"], yerr=e["std"], color=col, marker="o", ms=3, capsize=2, label=label)
        ax[0].plot(lams, x_ex, color=col, ls=":", lw=1)
        ax[1].errorbar(lams, f["mean"], yerr=f["std"], color=col, marker="o", ms=3, capsize=2, label=label)
        ax[1].plot(lams, b, color=col, ls=":", lw=1)
        ax[2].plot(auc, 1 - asr, color=col, marker="o", ms=3, label=label)
        ax[3].plot(lams, fpr, color=col, marker="o", ms=3, label=label)
        for lam in LABEL_LAMS:
            if lam in auc.index:
                ax[2].annotate(f"{lam:g}", (auc[lam], 1 - asr[lam]), fontsize=6, color=col,
                               xytext=(3, 3), textcoords="offset points")
        print(f"\n{label}")
        print(f"  exceso  {np.round(e['mean'].values, 3)}\n  exacta  {np.round(x_ex.values, 3)}")
        print(f"  piso    {np.round(f['mean'].values, 3)}\n  B@1     {np.round(b.values, 3)}")
        print(f"  AUC     {np.round(auc.values, 3)}\n  R       {np.round(1 - asr.values, 3)}")
        print(f"  FPR_cov {np.round(fpr.values, 3)}")

    for k in (0, 1, 3):
        ax[k].set_xscale("symlog", linthresh=1)
        ax[k].set_xticks(lams)
        ax[k].set_xticklabels([f"{l:g}" for l in lams])
        ax[k].set_xlabel(r"Noise scale $\lambda$")
    ax[0].set_ylabel("ASR − floor")
    ax[0].set_title(f"(a) Unconstrained attack, $\\varepsilon$ = {eps:g} (dotted: exact)", fontsize=9)
    ax[1].set_ylabel("ASR")
    ax[1].set_title("(b) Floor, $\\varepsilon$ = 0 (dotted: constrained B − floor, $\\varepsilon$ = 1)", fontsize=9)
    ax[2].set_xlabel("Clean AUC, A(p)")
    ax[2].set_ylabel(f"R = 1 − ASR, $\\varepsilon$ = {eps:g}")
    ax[2].set_title(r"(c) Trade-off (labels: $\lambda$)", fontsize=9)
    ax[3].set_ylabel("FPR at coverage threshold")
    ax[3].set_title(r"(d) Operating cost, policy R (TPR $\approx$ 0.95)", fontsize=9)
    ax[0].legend(fontsize=7)
    for k in range(4):
        ax[k].grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, metadata={"Subject": f"Generated from commit {git_commit()}"})
    print(f"\nSalida: {OUT}")


if __name__ == "__main__":
    main()
