"""Figura de la Fase 2: A(p) con y sin QEM, leída solo de results/a_of_p_seeds.csv (no recalcula).

(a) Política R: AUC frente a lam (media ± desviación entre 5 semillas de shots); en línea
    discontinua, la curva exacta (N = inf) de "sin QEM" y "solo lectura", que separa el efecto
    de la lectura asimétrica del efecto de los shots.
(b) Política F: FPR con el umbral de cobertura de la Fase 1 frente a lam.
Eje x simbólico-logarítmico porque la rejilla de lam incluye 0. Una sola escala y por panel.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                    # sin ventana: solo escribe archivos
import matplotlib.pyplot as plt
import pandas as pd

CSV = "results/a_of_p_seeds.csv"
OUT = Path("results/figures/a_of_p")                     # se guardan .pdf (paper) y .png (revisión)
# (config, extrap) -> etiqueta, color (paleta categórica de referencia, orden fijo), marcador
SERIES = [
    (("none", "-"), "No mitigation", "#2a78d6", "o"),
    (("readout", "-"), "Readout mitigation", "#eb6834", "s"),
    (("zne", "richardson"), "ZNE (Richardson)", "#1baf7a", "^"),
    (("both", "richardson"), "Readout + ZNE (Richardson)", "#eda100", "D"),
    (("both", "linear"), "Readout + ZNE (linear)", "#e87ba4", "v"),
]
EXACT = [("none", "-"), ("readout", "-")]                # curvas exactas que se dibujan en el panel (a)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"       # texto principal, texto secundario, rejilla


def summarize(df, metric):
    # summarize: media y desviación entre semillas de shots (seed >= 0) por (lam, config, extrap)
    shots = df[df["seed"] >= 0]
    return shots.groupby(["config", "extrap", "lam"])[metric].agg(["mean", "std"]).reset_index()


def exact_curve(df, metric, key):
    # exact_curve: curva N = inf (seed = -1) de una configuración, ordenada por lam
    e = df[(df["seed"] < 0) & (df["config"] == key[0]) & (df["extrap"] == key[1])]
    return e.sort_values("lam")[["lam", metric]]


def style_axis(ax, ylabel, title):
    # style_axis: eje x simlog en lam, rejilla discreta, texto en tintas neutras (nunca color de serie)
    ax.set_xscale("symlog", linthresh=0.5, linscale=0.5)
    ax.set_xlim(-0.05, 27)                               # sin la zona negativa que añade symlog
    ax.set_xticks([0, 0.5, 1, 2, 4, 8, 16, 24])
    ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8", "16", "24"])
    ax.set_xlabel(r"Noise scale $\lambda$ (1 = calibrated FakeBrisbane)", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def plot_panel(ax, df, metric):
    # plot_panel: una línea por configuración con barras de error (desviación entre semillas)
    s = summarize(df, metric)
    for (cfg, label, color, marker) in SERIES:
        d = s[(s["config"] == cfg[0]) & (s["extrap"] == cfg[1])].sort_values("lam")
        ax.errorbar(d["lam"], d["mean"], yerr=d["std"], label=label, color=color, marker=marker,
                    markersize=5, linewidth=1.6, capsize=2, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=0.8)


def main():
    # main: lee el CSV, dibuja los dos paneles y guarda PDF y PNG
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else CSV)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 3.8))

    plot_panel(ax_a, df, "AUC")
    colors = {cfg: c for cfg, _, c, _ in SERIES}
    for key in EXACT:                                    # curvas exactas, discontinuas y sin leyenda propia
        e = exact_curve(df, "AUC", key)
        ax_a.plot(e["lam"], e["AUC"], linestyle="--", linewidth=1.2, color=colors[key], alpha=0.8)
    ax_a.plot([], [], linestyle="--", color=MUTED, label=r"Exact ($N=\infty$)")   # entrada de leyenda
    ax_a.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax_a.text(0.02, 0.5, "chance", color=MUTED, fontsize=7, va="bottom", transform=ax_a.get_yaxis_transform())
    style_axis(ax_a, "AUC (evaluation set)", r"(a) Clean AUC, threshold re-chosen at each $\lambda$ (policy R)")

    plot_panel(ax_b, df, "FPR_cov_F")
    ax_b.set_ylim(0.55, 1.03)
    style_axis(ax_b, "False positive rate", "(b) Fixed Phase 1 threshold (policy F): FPR")

    handles, labels = ax_a.get_legend_handles_labels()
    handles, labels = handles[1:] + handles[:1], labels[1:] + labels[:1]   # la curva exacta, al final
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8,
               labelcolor=INK, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(f"Figura guardada en {OUT.with_suffix('.pdf')} y {OUT.with_suffix('.png')}")


if __name__ == "__main__":
    main()