# -*- coding: utf-8 -*-
"""
fig_arquitetura.py — Diagrama de blocos da arquitetura da simulação

Gera a figura da seção 3.2 do TCC: a biblioteca única de cálculo no topo,
os dois blocos de simulação, os três blocos de validação e verificação, o
bloco de consolidação e os produtos gerados.

Não depende dos demais programas nem produz resultado numérico: é figura
explicativa da organização do código. O título fica a cargo da legenda do
LaTeX, e por isso não se repete dentro da imagem.

Saída:  ./resultados/fig_arquitetura.png
Execução:  python3 fig_arquitetura.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DIR_SAIDA = "resultados"

NAVY  = "#1f3864"
TERRA = "#b5451f"
AZUL  = "#2e5f8a"
CINZA = "#5f6f7f"
FUNDO = "#f4f6f9"


def caixa(ax, x, y, l, a, titulo, corpo, cor, preenche=False, tam=9.0):
    """Caixa arredondada com título em negrito e corpo em fonte menor."""
    ax.add_patch(FancyBboxPatch(
        (x - l / 2, y - a / 2), l, a,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=1.5, edgecolor=cor,
        facecolor=(cor if preenche else "white"), zorder=3))
    ct = "white" if preenche else cor
    cb = "white" if preenche else "0.25"
    ax.text(x, y + a * 0.20, titulo, ha="center", va="center",
            fontsize=tam + 0.5, fontweight="bold", color=ct, zorder=4)
    ax.text(x, y - a * 0.18, corpo, ha="center", va="center",
            fontsize=tam - 1.4, color=cb, zorder=4, linespacing=1.4)


def seta(ax, xy_de, xy_para, cor="0.45", estilo="-|>", lw=1.3):
    ax.add_patch(FancyArrowPatch(
        xy_de, xy_para, arrowstyle=estilo, mutation_scale=13,
        linewidth=lw, color=cor, shrinkA=1, shrinkB=1, zorder=2))


def grupo(ax, x, y, l, a, rotulo, cor):
    """Moldura tracejada de agrupamento, com rótulo no topo."""
    ax.add_patch(FancyBboxPatch(
        (x - l / 2, y - a / 2), l, a,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        linewidth=1.0, edgecolor=cor, facecolor=FUNDO,
        linestyle=(0, (4, 3)), zorder=1))
    ax.text(x, y + a / 2 - 0.030, rotulo, ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=cor, zorder=4)


def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------- biblioteca ----------
    caixa(ax, 0.50, 0.900, 0.64, 0.150, "usv_ew.py",
          "biblioteca única de cálculo\n"
          "propagação · balanço de enlace · critério de negação\n"
          "geometria da formação · funções de grafo",
          NAVY, preenche=True, tam=10.0)

    # ---------- grupos ----------
    grupo(ax, 0.250, 0.530, 0.450, 0.250, "SIMULAÇÃO", TERRA)
    grupo(ax, 0.748, 0.530, 0.474, 0.250, "VALIDAÇÃO E VERIFICAÇÃO", AZUL)

    xb = (0.146, 0.358)
    caixa(ax, xb[0], 0.488, 0.172, 0.140, "Bloco B",
          "Etapa 1\ndeterminística", TERRA)
    caixa(ax, xb[1], 0.488, 0.172, 0.140, "Bloco C",
          "Etapa 2\nMonte Carlo", TERRA)

    xd = (0.590, 0.748, 0.906)
    caixa(ax, xd[0], 0.488, 0.140, 0.140, "Bloco D",
          "confronto\ncom o SHARC", AZUL, tam=8.4)
    caixa(ax, xd[1], 0.488, 0.140, 0.140, "Bloco F",
          "varredura no\ndomínio do tempo", AZUL, tam=8.4)
    caixa(ax, xd[2], 0.488, 0.140, 0.140, "teste",
          "grafo: as 64\nconfigurações", AZUL, tam=8.4)

    # ---------- barramento de distribuição ----------
    y_bus = 0.700
    ax.plot([0.50, 0.50], [0.825, y_bus], color="0.55", lw=1.3, zorder=2)
    ax.plot([xb[0], xd[2]], [y_bus, y_bus], color="0.55", lw=1.3, zorder=2)
    for x in xb + xd:
        seta(ax, (x, y_bus), (x, 0.562))

    # ---------- consolidação ----------
    caixa(ax, 0.50, 0.255, 0.42, 0.130, "Bloco E",
          "consolidação: confronto entre as etapas\ne síntese dos resultados",
          CINZA)
    seta(ax, (xb[0], 0.418), (0.408, 0.320), cor=TERRA, lw=1.5)
    seta(ax, (xb[1], 0.418), (0.516, 0.320), cor=TERRA, lw=1.5)

    # ---------- produtos ----------
    caixa(ax, 0.50, 0.062, 0.74, 0.104, "PRODUTOS",
          "19 figuras · 6 relatórios · 4 tabelas", "0.35", tam=9.5)
    seta(ax, (0.50, 0.190), (0.50, 0.116))

    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(DIR_SAIDA, "fig_arquitetura.png"), dpi=200)
    plt.close(fig)
    print("gravado em ./%s/fig_arquitetura.png" % DIR_SAIDA)


if __name__ == "__main__":
    main()
