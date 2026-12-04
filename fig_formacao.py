# -*- coding: utf-8 -*-
"""
fig_formacao.py — Geometria da formação em losango e do cenário de ataque

Gera a figura da seção 3.2 do TCC: os quatro USVs em losango, os seis
enlaces possíveis, a relação entre lado e diagonal, e a geometria da
aproximação radial ao interferidor.

A construção reproduz exatamente usv_ew.formacao_diamante. Como o swarm
ruma para o interferidor no sentido -x, bombordo (L) fica em -y e boreste
(R) em +y. Os rótulos dos vértices são apenas F, L, R e B; o significado
de cada um é dado no texto, e não na figura.

Saída:  ./resultados/fig_formacao.png
Execução:  python3 fig_formacao.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

DIR_SAIDA = "resultados"

NAVY  = "#1f3864"
TERRA = "#b5451f"
AZUL  = "#2e5f8a"


def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.0, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------- geometria, na mesma construção da biblioteca ----------
    xc, yc = 7.15, 2.25          # centro da formação
    a = 1.05                     # meia-diagonal

    F = (xc - a, yc)             # proa     — mais próximo do interferidor
    L = (xc, yc - a)             # bombordo — rumo -x: bombordo em -y
    R = (xc, yc + a)             # boreste  — rumo -x: boreste  em +y
    B = (xc + a, yc)             # popa
    J = (1.30, yc)               # interferidor

    # ---------- distância ao interferidor ----------
    ax.plot([J[0], xc], [yc, yc], color="0.6", lw=1.0, ls=(0, (6, 4)), zorder=1)
    ax.annotate("", xy=(xc, yc - 0.62), xytext=(J[0], yc - 0.62),
                arrowprops=dict(arrowstyle="<->", color="0.45", lw=1.2))
    ax.text((J[0] + xc) / 2, yc - 0.95, r"$d_j$", ha="center", va="center",
            fontsize=12, color="0.3")

    # ---------- interferidor ----------
    ax.add_patch(FancyBboxPatch((J[0] - 1.10, yc - 0.34), 2.20, 0.68,
                                boxstyle="round,pad=0.04,rounding_size=0.10",
                                linewidth=1.6, edgecolor=NAVY,
                                facecolor=NAVY, zorder=3))
    ax.text(J[0], yc, "Interferidor", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white", zorder=4)
    for ang in (-24, 0, 24):
        r = np.radians(ang)
        ax.add_patch(FancyArrowPatch(
            (J[0] + 1.20, yc),
            (J[0] + 1.20 + 1.00 * np.cos(r), yc + 1.00 * np.sin(r)),
            arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
            color=NAVY, alpha=0.55, zorder=2))

    # ---------- enlaces ----------
    for p, q in [(F, L), (F, R), (L, B), (R, B)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=TERRA, lw=2.2, zorder=2)
    for p, q in [(F, B), (L, R)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=AZUL, lw=1.8,
                ls=(0, (5, 3)), zorder=2)

    # ---------- USVs ----------
    for (x, y), rot in ((F, "F"), (L, "L"), (R, "R"), (B, "B")):
        ax.add_patch(Circle((x, y), 0.27, facecolor="white",
                            edgecolor="0.25", linewidth=1.8, zorder=5))
        ax.text(x, y, rot, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color="0.15", zorder=6)

    # ---------- cotas ----------
    mx, my = (F[0] + R[0]) / 2, (F[1] + R[1]) / 2
    ax.annotate(r"Lado $= s$", xy=(mx, my), xytext=(mx - 1.20, my + 0.90),
                fontsize=10.5, color=TERRA, ha="center",
                arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.1))
    ax.annotate(r"Diagonal $= s\sqrt{2}$", xy=(xc + 0.42, yc),
                xytext=(xc + 1.60, yc - 1.40), fontsize=10.5, color=AZUL,
                ha="center",
                arrowprops=dict(arrowstyle="->", color=AZUL, lw=1.1))

    # ---------- sentido da aproximação ----------
    ax.add_patch(FancyArrowPatch((6.00, 0.60), (4.00, 0.60),
                                 arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.6, color="0.35"))
    ax.text(5.00, 0.98, "Sentido da aproximação", ha="center",
            fontsize=9.5, color="0.35", style="italic")

    # ---------- legenda ----------
    ax.plot([], [], color=TERRA, lw=2.2, label="Enlaces laterais (quatro)")
    ax.plot([], [], color=AZUL, lw=1.8, ls=(0, (5, 3)),
            label="Enlaces diagonais (dois)")
    ax.legend(loc="upper left", fontsize=9.5, frameon=True, framealpha=0.95,
              bbox_to_anchor=(0.015, 0.99))

    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(DIR_SAIDA, "fig_formacao.png"), dpi=200)
    plt.close(fig)
    print("gravado em ./%s/fig_formacao.png" % DIR_SAIDA)


if __name__ == "__main__":
    main()
