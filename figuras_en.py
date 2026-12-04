# -*- coding: utf-8 -*-
"""
figuras_en.py — Versões em inglês das sete figuras do artigo (JDMS/SAGE)

Gera CÓPIAS NOVAS, em inglês, das figuras do TCC usadas no artigo. Nenhum
cálculo é refeito aqui: os valores vêm das mesmas funções dos blocos B, C e E
e de usv_ew.py, com a mesma semente. Só mudam idioma, dimensões e estilo.

  Fig. 1  fig_formation          <- fig_formacao.png          (fig_formacao.py)
  Fig. 2  fig_js_cascade_200m    <- fig_b_espacamento_200m.png (bloco B)
  Fig. 3  fig_range_vs_spacing   <- fig_b_sintese.png          (bloco B)
  Fig. 4  fig_pconnected_200m    <- fig_c_conexo_200m.png      (bloco C)
  Fig. 5  fig_mc_synthesis       <- fig_e_sintese_final.png    (bloco E)
  Fig. 6  fig_denial_levels      <- fig_c_escada_criterios.png (bloco C)
  Fig. 7  fig_sigma_sensitivity  <- fig_c_sensibilidade_sigma.png (bloco C)

Figuras acrescentadas para o Artigo 1 (JMOe, coluna única de 16,2 cm):
          fig_sweep_period       <- fig_f_periodo.png          (bloco F)
          fig_sweep_band         <- fig_f_banda_instantanea.png (bloco F)
          fig_passage            <- fig_f_passagem.png         (bloco F)
          fig_sharc              <- fig_d_validacao_sharc.png  (bloco D; exige o SHARC)

Convenções do modelo SAGE (sagej.cls, opção Afour), medidas na minuta:
  - largura de coluna 240,7 pt (3,33 in) e de texto 493,3 pt (6,83 in); cada
    figura é desenhada no tamanho final, sem redução no LaTeX;
  - fonte sem serifa (Arial), corpo único de 8 pt;
  - ponto decimal; distâncias em km com duas casas;
  - legível em preto e branco: as curvas diferem também por traço,
    espessura ou marcador, e não só por cor;
  - PNG a 800 dpi (line art) e PDF vetorial com fontes embutidas.

Ao final, confere os valores plotados contra os arquivos originais de
./resultados/ e grava ./resultados_en/conferencia_en.txt.

Saídas:    ./resultados_en/
Execução:  python3 figuras_en.py              (recalcula tudo; ~6 min)
           python3 figuras_en.py --reusar     (só redesenha, a partir do cache)
           python3 figuras_en.py --varredura  (só as figuras do bloco F, sem Monte Carlo)
           <python do SHARC> figuras_en.py --sharc   (só a figura do bloco D)
           python3 figuras_en.py --convergencia  (Artigo 2: fig_convergence, recalcula com o bloco C)
           python3 figuras_en.py --sigma03       (Artigo 2: fig_sigma0_vs_3, a partir do cache)
"""

import os
import re
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

import usv_ew as u
import bloco_b_deterministico as bb
import bloco_c_montecarlo as mc
import bloco_e_consolidacao as be
import bloco_f_varredura as bf

DIR_SAIDA = "resultados_en"
DIR_ORIG = "resultados"
CACHE = os.path.join(DIR_SAIDA, "cache_dados_en.pkl")

COLUNA = 240.7 / 72.27       # in — \columnwidth do sagej (Afour)
TEXTO = 493.3 / 72.27        # in — \textwidth do sagej (Afour)
JMOE = 12.0 / 2.54           # in — figura de 12 cm na coluna única do JMOe
CORPO = 8                    # pt — corpo único de todas as figuras
DPI = 800

INTERFERIDOR = "J-C"
CENARIOS = ["EL-2", "EL-3"]
ESP_REF = 200.0              # m — espaçamento de referência

NAVY = "#1f3864"
TERRA = "#b5451f"
AZUL = "#2e5f8a"
CORES = {"EL-2": TERRA, "EL-3": NAVY}
MARCADORES = {"EL-2": "o", "EL-3": "s"}

X_DIST = "Distance from jammer to formation center (km)"
SENTIDO = "Direction of approach →"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": CORPO,
    "axes.labelsize": CORPO,
    "axes.titlesize": CORPO,
    "xtick.labelsize": CORPO,
    "ytick.labelsize": CORPO,
    "legend.fontsize": CORPO,
    "legend.title_fontsize": CORPO,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.linewidth": 0.4,
    "legend.handlelength": 2.6,
    "legend.borderaxespad": 0.4,
    "pdf.fonttype": 42,          # fontes TrueType embutidas no PDF
    "savefig.dpi": DPI,
})


def db(x):
    """Decibéis com duas casas e sinal de menos tipográfico."""
    return f"{x:.2f}".replace("-", "\u2212")


def km(x):
    """Distância em km com duas casas e ponto decimal."""
    return f"{x:.2f}"


def gravar(fig, nome):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DIR_SAIDA, f"{nome}.{ext}"))
    plt.close(fig)
    print(f"  gravado: {DIR_SAIDA}/{nome}.png e .pdf")


def caixa(ax, x, y, txt, **kw):
    ax.text(x, y, txt, transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6",
                      lw=0.5, alpha=0.95), **kw)


def sentido(ax, y=0.04, va="bottom"):
    ax.annotate(SENTIDO, xy=(0.985, y), xycoords="axes fraction", ha="right",
                va=va, color="0.35", style="italic",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                          alpha=0.85))


# =============================================================================
# DADOS — todos vêm das funções originais dos blocos B, C e E
# =============================================================================
def levantar_dados():
    d = {}
    # Fig. 2 — mesma varredura do bloco B
    d["js"] = {c: bb.varrer_aproximacao(c, ESP_REF) for c in CENARIOS}
    d["js_eventos"] = {c: (u.distancia_evento(ESP_REF, c, INTERFERIDOR,
                                              "primeira_diagonal"),
                           u.distancia_evento(ESP_REF, c, INTERFERIDOR,
                                              "conectividade"))
                       for c in CENARIOS}
    # Fig. 3 — mesmos espaçamentos e funções de bb.figura_sintese
    esp = np.array([50, 100, 150, 200, 300, 400, 500, 750, 1000], dtype=float)
    d["sint_esp"] = esp
    d["sint"] = {c: np.array([u.alcance_conectividade(s, c, INTERFERIDOR)
                              for s in esp], dtype=float) for c in CENARIOS}
    # Fig. 5 — mesma síntese do bloco E (inclui as curvas de 200 m)
    print("Monte Carlo: síntese do bloco E")
    d["mc_sint"] = be.levanta_sintese()
    # Fig. 4 — curvas principais de 200 m (já em memória após a síntese)
    d["mc200"] = {c: mc.varrer_monte_carlo(c, ESP_REF) for c in CENARIOS}
    # Fig. 6 — patamares
    d["escada"] = mc.escada_criterios(mc.CENARIO_SENSIB, mc.ESPACAMENTO_SENSIB)
    # Fig. 7 — sensibilidade
    print("Monte Carlo: sensibilidade a sigma_prop")
    d["sens"] = mc.analise_sensibilidade()
    return d


# =============================================================================
# FIGURA 1 — formação e geometria (reproduz fig_formacao.py)
# =============================================================================
def fig_formation():
    larg, alt = COLUNA, COLUNA * 0.47
    fig = plt.figure(figsize=(larg, alt))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10 * alt / larg)
    ax.set_aspect("equal")
    ax.axis("off")

    xc, yc = 7.35, 2.45          # centro da formação
    a = 1.05                     # meia-diagonal
    F, L, R, B = (xc - a, yc), (xc, yc - a), (xc, yc + a), (xc + a, yc)
    J = (1.15, yc)

    # distância ao centro da formação
    ax.plot([J[0] + 1.0, xc], [yc, yc], color="0.6", lw=0.7,
            ls=(0, (5, 3)), zorder=1)
    y_cota = 0.40
    ax.annotate("", xy=(xc, y_cota), xytext=(J[0], y_cota),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=0.7,
                                shrinkA=0, shrinkB=0))
    ax.plot([xc, xc], [yc - a - 0.45, y_cota - 0.15], color="0.4", lw=0.5)
    ax.plot([J[0], J[0]], [yc - 0.42, y_cota - 0.15], color="0.4", lw=0.5)
    ax.text((J[0] + xc) / 2, y_cota + 0.10, "Range to formation center",
            ha="center", va="bottom", color="0.25")

    # interferidor
    ax.add_patch(FancyBboxPatch((J[0] - 0.95, yc - 0.32), 1.90, 0.64,
                                boxstyle="round,pad=0.03,rounding_size=0.10",
                                lw=0.8, ec=NAVY, fc=NAVY, zorder=3))
    ax.text(J[0], yc, "Jammer", ha="center", va="center",
            fontweight="bold", color="white", zorder=4)
    for ang in (-24, 0, 24):
        r = np.radians(ang)
        ax.add_patch(FancyArrowPatch(
            (J[0] + 1.02, yc), (J[0] + 1.02 + 0.95 * np.cos(r),
                                yc + 0.95 * np.sin(r)),
            arrowstyle="-|>", mutation_scale=6, lw=0.7, color=NAVY,
            alpha=0.6, zorder=2))

    # enlaces: laterais contínuos, diagonais tracejados
    for p, q in [(F, L), (F, R), (L, B), (R, B)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=TERRA, lw=1.4, zorder=2)
    for p, q in [(F, B), (L, R)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=AZUL, lw=1.0,
                ls=(0, (4, 2.5)), zorder=2)

    # USVs
    for (x, y), rot in ((F, "F"), (L, "L"), (R, "R"), (B, "B")):
        ax.add_patch(Circle((x, y), 0.34, fc="white", ec="0.2", lw=0.8,
                            zorder=5))
        ax.text(x, y, rot, ha="center", va="center", fontweight="bold",
                color="0.1", zorder=6)

    # cotas, que identificam também o tipo de enlace
    ax.annotate(r"Lateral link, $s$", xy=((F[0] + L[0]) / 2 - 0.05,
                                          (F[1] + L[1]) / 2 - 0.05),
                xytext=(4.75, 1.45), color=TERRA, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.6,
                                shrinkA=2))
    ax.annotate("Diagonal link, $s$\u221a2", xy=(xc + 0.62, yc + 0.02),
                xytext=(xc + 0.35, 4.25), color=AZUL, ha="center",
                va="center",
                arrowprops=dict(arrowstyle="->", color=AZUL, lw=0.6,
                                shrinkA=4))

    # sentido da aproximação
    ax.add_patch(FancyArrowPatch((1.90, 4.25), (0.30, 4.25),
                                 arrowstyle="-|>", mutation_scale=8, lw=0.8,
                                 color="0.35"))
    ax.text(2.05, 4.25, "Direction of approach", ha="left", va="center",
            color="0.35", style="italic")
    gravar(fig, "fig_formation")


# =============================================================================
# FIGURA 2 — J/S no USV F, 200 m (reproduz bb.figura_por_espacamento)
# =============================================================================
def fig_js_cascade(dados):
    fig, ax = plt.subplots(figsize=(TEXTO, 2.75))
    larg = {"EL-2": 2.8, "EL-3": 1.1}
    alfa = {"EL-2": 0.5, "EL-3": 1.0}
    for c in CENARIOS:
        reg = dados["js"][c]
        ax.plot(reg["d"] / 1000.0, reg["js_lateral"], color=CORES[c],
                lw=larg[c], alpha=alfa[c], solid_capstyle="round",
                label=f"{c}: lateral link ({reg['d_lateral']:.0f} m)")
        ax.plot(reg["d"] / 1000.0, reg["js_diagonal"], color=CORES[c],
                lw=larg[c] * 0.55, ls="--", alpha=alfa[c] * 0.8,
                label=f"{c}: diagonal link ({reg['d_diagonal']:.0f} m)")

    ax.axhline(u.LIMIAR_JS, color="0.15", lw=0.9, ls=":")
    ax.annotate(f"Denial threshold: J/S = {u.LIMIAR_JS:.0f} dB",
                xy=(0.985, u.LIMIAR_JS), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", color="0.15",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                          alpha=0.85))
    linhas = []
    for c in CENARIOS:
        dd, dl = (v / 1000.0 for v in dados["js_eventos"][c])
        ax.axvline(dl, color=CORES[c], lw=0.7, ls="-.", alpha=0.6)
        ax.axvline(dd, color=CORES[c], lw=0.7, ls=":", alpha=0.6)
        linhas.append((c, dd, dl))
    caixa(ax, 0.012, 0.96, "Links of USV F denied at\n" + "\n".join(
        f"{c}: diagonal {km(dd)} km; lateral {km(dl)} km"
        for c, dd, dl in linhas), va="top", ha="left")

    ax.set_xlabel(X_DIST)
    ax.set_ylabel("Jamming-to-signal ratio, J/S (dB)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", bbox_to_anchor=(0.995, 0.09),
              framealpha=0.95)
    ax.set_ylim(-20, 30)
    ax.invert_xaxis()
    sentido(ax, 0.02)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_js_cascade_200m")


# =============================================================================
# FIGURA 3 — alcance de negação contra espaçamento (reproduz bb.figura_sintese)
# =============================================================================
def fig_range_vs_spacing(dados):
    fig, ax = plt.subplots(figsize=(COLUNA, 2.35))
    esp = dados["sint_esp"]
    for c in CENARIOS:
        # EL-2 mais espessa e por baixo: onde os cenários coincidem, as duas
        # curvas continuam visíveis (mesma convenção do bloco B)
        ax.plot(esp, dados["sint"][c] / 1000.0, "-", marker=MARCADORES[c],
                color=CORES[c], lw=2.6 if c == "EL-2" else 1.0,
                ms=5.0 if c == "EL-2" else 2.8,
                alpha=0.55 if c == "EL-2" else 1.0, label=c)
    for c, va, dy in (("EL-3", "bottom", 1.5), ("EL-2", "top", -1.5)):
        hz = u.horizonte_radio(u.INTERFERIDORES[INTERFERIDOR]["h_jam"],
                               u.CENARIOS[c]["h_usv"]) / 1000.0
        nulo = u.primeiro_nulo(u.CENARIOS[c]["h_usv"], u.CENARIOS[c]["h_usv"],
                               u.CENARIOS[c]["freq"])
        s_fino = np.linspace(esp.min(), min(esp.max(), nulo), 200)
        lim = hz + s_fino / np.sqrt(2.0) / 1000.0
        ax.plot(s_fino, lim, color=CORES[c], lw=0.7, ls=":")
        ax.annotate(f"Horizon limit, {c}", xy=(s_fino[0], lim[0]),
                    xytext=(2, dy), textcoords="offset points", ha="left",
                    va=va, color=CORES[c])
    ax.set_xlabel(r"Spacing between USVs, $s$ (m)")
    ax.set_ylabel("Denial range (km)")
    ax.set_ylim(0, 38)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_range_vs_spacing")


# =============================================================================
# FIGURA 4 — P(conexo), 200 m (reproduz mc.figura_probabilidade)
# =============================================================================
def fig_pconnected(dados):
    fig, ax = plt.subplots(figsize=(COLUNA, 2.35))
    larg = {"EL-2": 2.6, "EL-3": 1.0}
    alfa = {"EL-2": 0.5, "EL-3": 1.0}
    for c in CENARIOS:
        reg = dados["mc200"][c]
        y = reg["p_conexo"]
        ax.plot(reg["d"] / 1000.0, y, "-", color=CORES[c], lw=larg[c],
                alpha=alfa[c], solid_capstyle="round", label=c)
        ax.fill_between(reg["d"] / 1000.0, y - reg["ic"], y + reg["ic"],
                        color=CORES[c], alpha=0.2, lw=0)
        ax.axvline(reg["alcance_det"] / 1000.0, color=CORES[c], lw=0.7,
                   ls="-.", alpha=0.6)
    caixa(ax, 0.03, 0.06, "Stage 1 denial range\n" + "\n".join(
        f"{c}: {km(r['alcance_det'] / 1000.0)} km"
        for c, r in dados["mc200"].items()), va="bottom", ha="left")
    ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel(X_DIST)
    ax.set_ylabel("P(swarm connected)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax.invert_xaxis()
    sentido(ax, 0.96, "top")
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_pconnected_200m")


# =============================================================================
# FIGURA 5 — síntese determinística + faixa Monte Carlo (be.figura_sintese_final)
# =============================================================================
def fig_mc_synthesis(dados):
    fig, ax = plt.subplots(figsize=(TEXTO, 2.9))
    hachura = {"EL-2": "////", "EL-3": None}
    for c in CENARIOS:
        d = dados["mc_sint"][c]
        ax.fill_between(d["esp"], d["d10"] / 1000, d["d90"] / 1000,
                        facecolor=CORES[c] if hachura[c] is None else "none",
                        edgecolor=CORES[c], hatch=hachura[c],
                        alpha=0.18 if hachura[c] is None else 0.55, lw=0,
                        label=f"{c}: band from P = 0.90 to P = 0.10")
        ax.plot(d["esp"], d["d50"] / 1000, "-", color=CORES[c],
                lw=2.4 if c == "EL-2" else 1.1, alpha=0.6 if c == "EL-2" else 1,
                label=f"{c}: P(swarm connected) = 0.50")
        ax.plot(d["esp"], d["det"] / 1000, "--", marker=MARCADORES[c],
                color=CORES[c], lw=0.9, ms=3.2,
                label=f"{c}: deterministic (Stage 1)")
    for c in CENARIOS:
        hz = u.horizonte_radio(u.INTERFERIDORES[INTERFERIDOR]["h_jam"],
                               u.CENARIOS[c]["h_usv"]) / 1000
        ax.axhline(hz, color=CORES[c], lw=0.7, ls=":")
        ax.annotate(f"Radio horizon, {c}: {hz:.1f} km", xy=(0.012, hz),
                    xycoords=("axes fraction", "data"), xytext=(0, 1.5),
                    textcoords="offset points", ha="left", va="bottom",
                    color=CORES[c])
    ax.set_xlabel(r"Spacing between USVs, $s$ (m)")
    ax.set_ylabel("Distance from jammer to\nformation center (km)")
    ax.set_ylim(4, 37)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", ncol=2, framealpha=0.95)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_mc_synthesis")


# =============================================================================
# FIGURA 6 — patamares de negação (reproduz mc.figura_escada)
# =============================================================================
def fig_denial_levels(dados):
    reg = dados["escada"]
    fig, ax = plt.subplots(figsize=(COLUNA, 2.9))
    estilos = [("p_4", "Intact swarm", NAVY, "-", 1.5),
               ("p_3", "Surviving trio", TERRA, (0, (6, 2)), 1.4),
               ("p_2", "Surviving pair", "#6f86a3", (0, (1, 1.2)), 1.8),
               ("p_silencio", "Complete silence", "#111111",
                (0, (6, 1.5, 1.5, 1.5)), 1.2)]
    for chave, rot, cor, ls, lw in estilos:
        ax.plot(reg["d"] / 1000.0, reg[chave], color=cor, ls=ls, lw=lw,
                label=rot)
    alc = reg["alcance_det"] / 1000.0
    ax.axvline(alc, color="0.45", lw=0.7, ls="-",
               label=f"Stage 1 range ({km(alc)} km)")
    for y in (0.10, 0.50, 0.90):
        ax.axhline(y, color="0.7", lw=0.5, ls=":")
    ax.set_xlabel(X_DIST)
    ax.set_ylabel("Probability")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              framealpha=0.95, handlelength=2.4, columnspacing=1.0)
    ax.invert_xaxis()
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_denial_levels")


# =============================================================================
# FIGURA 7 — sensibilidade a sigma_prop (reproduz mc.figura_sensibilidade)
# =============================================================================
def fig_sigma_sensitivity(dados):
    fig, ax = plt.subplots(figsize=(COLUNA, 2.95))
    tons = ["#111111", "#2e5f8a", "#5b86ab", TERRA, "#c8834f", "#8c7a5b"]
    marc = [None, "o", "s", None, "^", "D"]
    for (sg, reg), cor, mk in zip(sorted(dados["sens"].items()), tons, marc):
        rot = f"{sg:.0f} dB"
        if sg == 0:
            rot += " (= Stage 1)"
        elif sg == u.SIGMA_PROPAGACAO:
            rot += " (adopted)"
        elif sg > u.SIGMA_PROPAGACAO:
            rot += " (stress test)"
        ax.plot(reg["d"] / 1000.0, reg["p_conexo"],
                lw=1.8 if sg == u.SIGMA_PROPAGACAO else 1.0,
                ls="--" if sg > u.SIGMA_PROPAGACAO else "-", color=cor,
                marker=mk, ms=3, markevery=(int(10 + 7 * sg), 45),
                mfc="white" if mk else None, mew=0.7, label=rot)
    alc = list(dados["sens"].values())[0]["alcance_det"] / 1000.0
    ax.axvline(alc, color="0.45", lw=0.7, ls="-.")
    ax.annotate(f"Stage 1 range:\n{km(alc)} km", xy=(alc, 0.60),
                xytext=(4, 0), textcoords="offset points", ha="left",
                va="center", color="0.25",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none",
                          alpha=0.9))
    ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel(X_DIST)
    ax.set_ylabel("P(swarm connected)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(title=r"Propagation variability, $\sigma_{\mathrm{prop}}$",
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              framealpha=0.95, handlelength=2.8, columnspacing=1.0)
    ax.invert_xaxis()
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_sigma_sensitivity")


# =============================================================================
# FIGURAS DA VARREDURA (bloco F) — mesmas funções e parâmetros do bloco F
# =============================================================================
def dados_varredura():
    d = {"T": [], "B": []}
    for T in bf.PERIODOS:
        pen, _ = bf.penalidade_analitica(periodo=T)
        d["T"].append({"T": T, "pen": pen,
                       "interacao_bits": bf.tempo_interacao(u.B_INSTANTANEA, T)
                       / bf.T_BIT})
    for B in bf.BANDAS_INST:
        pen, _ = bf.penalidade_analitica(b_inst=B)
        d["B"].append({"b_inst": B, "pen": pen})
    return d


def fig_sweep_period(dv):
    per = np.array([x["T"] for x in dv["T"]]) * 1e3
    # penalidade exibida como perda positiva (-10 log10 rho), como no texto do artigo
    pen = -np.array([x["pen"] for x in dv["T"]])
    cob = np.array([x["interacao_bits"] for x in dv["T"]])
    fin = np.isfinite(pen)
    fig, ax = plt.subplots(figsize=(JMOE, 2.7))
    l1, = ax.plot(per[fin], pen[fin], "o-", color=TERRA, lw=1.4, ms=3.5,
                  label="Sweep penalty (left axis)")
    t_adot = u.T_VARREDURA * 1e3
    p_adot = float(np.interp(t_adot, per[fin], pen[fin]))
    ax.axvline(t_adot, color="0.45", lw=0.7, ls="-.")
    # o período adotado (linha traço-ponto) é identificado na legenda do LaTeX
    t_q = bf.T_QUADRO * 1e3
    ax.axvline(t_q, color=NAVY, lw=0.8, ls=":")
    ax.annotate(f"Frame duration: {t_q:.1f} ms", xy=(t_q, 0.5),
                xycoords=("data", "axes fraction"), xytext=(-3, 0),
                textcoords="offset points", ha="right", va="center",
                rotation=90,
                color=NAVY, bbox=dict(boxstyle="square,pad=0.1", fc="white",
                                      ec="none"))
    ax.set_xlabel("Sweep period, $T$ (ms)")
    ax.set_ylabel("Sweep penalty (dB)")
    ax.set_ylim(2.8, 9.6)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    l2, = ax2.plot(per, cob, "s--", color=NAVY, lw=1.0, ms=3.2, mfc="white",
                   mew=0.8, label="Interaction time (right axis)")
    ax2.axhline(u.BITS_COBERTOS, color=NAVY, lw=0.6, ls=":")
    ax2.annotate("Required coverage: 2 bit times", xy=(0.72, u.BITS_COBERTOS),
                 xycoords=("axes fraction", "data"), xytext=(0, 2),
                 textcoords="offset points", ha="right", va="bottom",
                 color=NAVY)
    ax2.set_ylabel("Interaction time (bit times)")
    ax2.set_ylim(1.6, 4.4)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper left",
              framealpha=0.95)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_sweep_period")


def fig_sweep_band(dv):
    b = np.array([x["b_inst"] for x in dv["B"]]) / 1e3
    # penalidade exibida como perda positiva (-10 log10 rho), como no texto do artigo
    pen = -np.array([x["pen"] for x in dv["B"]])
    fig, ax = plt.subplots(figsize=(JMOE, 2.6))
    adot = np.isclose(b, u.B_INSTANTANEA / 1e3)
    ax.bar(np.arange(len(b))[~adot], pen[~adot], width=0.6, color="#b9c3cf",
           edgecolor="0.35", lw=0.5, label="Alternative values")
    ax.bar(np.arange(len(b))[adot], pen[adot], width=0.6, color=TERRA,
           edgecolor="0.2", lw=0.5, hatch="////", label="Adopted (200 kHz)")
    for i, p_ in enumerate(pen):
        ax.annotate(f"{db(p_)} dB", xy=(i, p_), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom",
                    color="0.15")
    barr = -bf.penalidade_barragem()
    ax.axhline(barr, color=NAVY, lw=0.9, ls="--",
               label=f"Continuous emission over 20 MHz ({barr:.1f} dB)".replace("-", "\u2212"))
    ax.set_xticks(np.arange(len(b)))
    ax.set_xticklabels([f"{x:.0f} kHz" if x < 1000 else f"{x/1000:.0f} MHz"
                        for x in b])
    ax.set_xlabel("Instantaneous bandwidth of the jammer")
    ax.set_ylabel("Sweep penalty (dB)")
    ax.set_ylim(0, barr + 2.5)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="upper left", framealpha=0.95)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_sweep_band")


def fig_passage():
    pen, frac_lim = bf.penalidade_analitica()
    meia = bf._meia_janela_acima(frac_lim, u.B_INSTANTANEA, u.T_VARREDURA)
    t_q = bf.T_QUADRO
    t = np.linspace(0.0, t_q, bf.N_AMOSTRAS)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JMOE, 4.1),
                                   gridspec_kw={"height_ratios": [2, 3]})
    # painel superior: um quadro inteiro (mesma fase ilustrativa do bloco F)
    fase = 0.32 * u.T_VARREDURA
    y = np.zeros_like(t)
    k = 0
    while fase + k * u.T_VARREDURA < t_q:
        y = np.maximum(y, bf.fracao_no_instante(t - (fase + k * u.T_VARREDURA),
                                                u.B_INSTANTANEA, u.T_VARREDURA))
        k += 1
    ax1.plot(t * 1e3, y, lw=1.1, color=TERRA)
    ax1.axhline(frac_lim, color=NAVY, lw=0.8, ls="--")
    ax1.annotate(f"Threshold fraction {frac_lim:.3f} ({db(pen)} dB)",
                 xy=(0.99, frac_lim), xycoords=("axes fraction", "data"),
                 xytext=(0, 2), textcoords="offset points", ha="right",
                 va="bottom", color=NAVY)
    for kk in range(k):
        c = (fase + kk * u.T_VARREDURA) * 1e3
        if c < t_q * 1e3:
            ax1.annotate(f"Passage {kk+1}", xy=(c, 1.0), xytext=(4, -2),
                         textcoords="offset points", ha="left", va="top",
                         color="0.3")
    ax1.set_xlim(0, t_q * 1e3)
    ax1.set_ylim(0, 1.12)
    ax1.set_xlabel("Time within the command frame (ms)")
    ax1.set_ylabel("Fraction of jammer\npower in the channel")
    ax1.grid(alpha=0.3)
    # painel inferior: ampliação de uma passagem, com a grade de bits
    janela = 1.15 * bf.tempo_interacao(u.B_INSTANTANEA, u.T_VARREDURA) / 2.0
    tr = np.linspace(-janela, janela, 4000)
    fr = bf.fracao_no_instante(tr, u.B_INSTANTANEA, u.T_VARREDURA)
    ax2.plot(tr * 1e6, fr, lw=1.4, color=TERRA)
    ax2.axhline(frac_lim, color=NAVY, lw=0.8, ls="--")
    ax2.fill_between(tr * 1e6, 0, fr, where=(fr >= frac_lim), facecolor="none",
                     edgecolor=TERRA, hatch="////", lw=0)
    n_b = int(np.ceil(janela / bf.T_BIT)) + 1
    for i in range(-n_b, n_b + 1):
        ax2.axvline(i * bf.T_BIT * 1e6, color="0.5", lw=0.5, ls=":")
    ax2.annotate("", xy=(-meia * 1e6, 1.05), xytext=(meia * 1e6, 1.05),
                 arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.8,
                                 shrinkA=0, shrinkB=0))
    ax2.text(0, 1.09, f"Above threshold: {2*meia*1e6:.1f} \u00b5s "
                      f"= {2*meia/bf.T_BIT:.2f} bit times",
             ha="center", va="bottom", color=NAVY)
    ax2.text(-0.98 * janela * 1e6, 0.97,
             f"Dotted lines: bit\nboundaries ({bf.T_BIT*1e6:.1f} \u00b5s)",
             ha="left", va="top", color="0.3")
    ax2.set_xlim(-janela * 1e6, janela * 1e6)
    ax2.set_ylim(0, 1.2)
    ax2.set_xlabel("Time relative to the center of the passage (\u00b5s)")
    ax2.set_ylabel("Fraction of jammer\npower in the channel")
    ax2.grid(alpha=0.3)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_passage")
    return frac_lim, 2 * meia


def fig_sharc():
    import bloco_d_validacao_sharc as bd
    from sharc.propagation.propagation_free_space import PropagationFreeSpace
    modelo = PropagationFreeSpace(np.random.RandomState(101))
    freqs = [("2.45 GHz (EL-1, EL-3)", 2.45e9, NAVY, "s"),
             ("5.80 GHz (EL-2)", 5.80e9, TERRA, "o")]
    d_fina = np.linspace(50.0, 35000.0, 20000)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JMOE, 3.9), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    desvios = []
    for nome, f, cor, mk in freqs:
        a = bd.perda_deste_trabalho(d_fina, f)
        b = bd.perda_sharc(d_fina, f, modelo)
        desvios.append(a - b)
        ax1.plot(d_fina / 1000, a, lw=2.6, alpha=0.45, color=cor,
                 label=f"{nome}: this work")
        ax1.plot(d_fina / 1000, b, lw=0.9, ls="--", color=cor,
                 label=f"{nome}: SHARC")
        ax2.plot(d_fina / 1000, np.abs(a - b), lw=1.0, color=cor,
                 ls="-" if mk == "s" else (0, (5, 3)), label=nome)
    ax1.set_ylabel("Free-space loss (dB)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", framealpha=0.95)
    ax2.axhline(bd.TOLERANCIA_DB, color="0.35", ls=":", lw=0.8)
    ax2.annotate(f"Reference tolerance: {bd.TOLERANCIA_DB:.1f} dB",
                 xy=(0.012, bd.TOLERANCIA_DB), xycoords=("axes fraction", "data"),
                 xytext=(0, 1.5), textcoords="offset points", ha="left",
                 va="bottom", color="0.3")
    ax2.set_xlabel("Distance (km)")
    ax2.set_ylabel("Deviation (dB)")
    ax2.set_ylim(0, bd.TOLERANCIA_DB * 1.4)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="center right", framealpha=0.95)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_sharc")
    # conferência contra relatorio_d.txt (tabela nas 12 distâncias)
    dist = np.array([100, 200, 500, 1000, 2000, 5000, 10000, 11910, 15000,
                     20000, 25000, 30000], dtype=float)
    with open(os.path.join(DIR_ORIG, "relatorio_d.txt"), encoding="utf-8") as fh:
        orig = re.findall(r"km\s+([\d.]+) dB\s+([\d.]+) dB\s+([\d.]+) dB", fh.read())
    novo = []
    for _, f, _, _ in freqs:
        a = bd.perda_deste_trabalho(dist, f)
        b = bd.perda_sharc(dist, f, modelo)
        novo += [(f"{x:.3f}", f"{y:.3f}", f"{abs(x-y):.4f}") for x, y in zip(a, b)]
    dv = np.concatenate(desvios)
    ok = (novo == orig) and abs(np.abs(dv).max() - 0.0082) < 5e-5 \
        and (dv.max() - dv.min()) <= bd.VARIACAO_MAX_DB
    txt = ("CONFERÊNCIA DA FIGURA DO SHARC CONTRA relatorio_d.txt\n" + "=" * 70
           + f"\n  24 linhas da tabela idênticas: {novo == orig}"
           + f"\n  desvio máximo: {np.abs(dv).max():.4f} dB; variação: "
           + f"{dv.max() - dv.min():.6f} dB\n\nRESULTADO: "
           + ("APROVADA" if ok else "FALHA") + "\n")
    with open(os.path.join(DIR_SAIDA, "conferencia_sharc_en.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(txt)
    print(txt)


def conferir_varredura(dv):
    tf = {r[1]: r[2] for r in _ler_csv("tabela_f.csv")[1:]}
    linhas, falhas = [], 0
    for x in dv["T"]:
        k = f"T_{x['T']*1e3:.0f}ms_penalidade"
        ok = f"{x['pen']:.4f}" == tf[k]
        falhas += not ok
        linhas.append(f"  [{'OK' if ok else 'FALHA'}] {k}: {x['pen']:.4f} (orig. {tf[k]})")
    for x in dv["B"]:
        k = f"B_{x['b_inst']/1e3:.0f}kHz_penalidade"
        ok = f"{x['pen']:.4f}" == tf[k]
        falhas += not ok
        linhas.append(f"  [{'OK' if ok else 'FALHA'}] {k}: {x['pen']:.4f} (orig. {tf[k]})")
    frac, ext = fig_passage()
    for k, v, fmt in (("fracao_borda", frac, "{:.4f}"),
                      ("extensao_acima_limiar", ext * 1e6, "{:.4f}")):
        ok = fmt.format(v) == tf[k]
        falhas += not ok
        linhas.append(f"  [{'OK' if ok else 'FALHA'}] passagem, {k}: {fmt.format(v)} (orig. {tf[k]})")
    txt = ("CONFERÊNCIA DAS FIGURAS DA VARREDURA (bloco F) CONTRA tabela_f.csv\n"
           + "=" * 70 + "\n" + "\n".join(linhas) + "\n\nRESULTADO: "
           + ("APROVADA" if falhas == 0 else f"{falhas} FALHA(S)") + "\n")
    with open(os.path.join(DIR_SAIDA, "conferencia_varredura_en.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    return falhas == 0


# =============================================================================
# CONFERÊNCIA CONTRA OS RESULTADOS ORIGINAIS DO TCC
# =============================================================================
# Tabela 10 do TCC, J-C (km); None: acima do primeiro nulo
TAB10 = {"EL-2": [3.01, 6.03, 9.04, 12.05, 18.08, 24.11, 30.14, 32.31, None],
         "EL-3": [3.01, 6.03, 9.04, 12.05, 18.08, 24.11, 27.44, 33.70, 34.93]}


def _ler_csv(nome):
    with open(os.path.join(DIR_ORIG, nome), encoding="utf-8") as f:
        return [l.rstrip("\n").split(";") for l in f if l.strip()]


def conferir(dados):
    linhas, falhas = [], 0

    def reg(ok, txt):
        nonlocal falhas
        falhas += 0 if ok else 1
        linhas.append(f"  [{'OK' if ok else 'FALHA'}] {txt}")

    # Fig. 2 — marcos do USV F contra tabela_b.csv
    linhas.append("Fig. 2 — marcos do USV F (tabela_b.csv)")
    tb = {(r[0], r[1]): r for r in _ler_csv("tabela_b.csv")[1:]}
    for c in CENARIOS:
        dd, dl = dados["js_eventos"][c]
        r = tb[(c, "200")]
        reg(km(dd / 1000) == r[8] and km(dl / 1000) == r[10],
            f"{c}: diagonal {km(dd/1000)} (orig. {r[8]}), "
            f"lateral {km(dl/1000)} (orig. {r[10]})")

    # Fig. 3 — alcance contra a Tabela 10 do TCC
    linhas.append("Fig. 3 — alcance de negação (Tabela 10 do TCC, J-C)")
    for c in CENARIOS:
        v = [None if not np.isfinite(x) else float(km(x / 1000))
             for x in dados["sint"][c]]
        reg(v == TAB10[c], f"{c}: {v}")

    # Fig. 4 — P(conexo) ponto a ponto contra tabela_c.csv
    linhas.append("Fig. 4 — P(conexo) a 200 m, ponto a ponto (tabela_c.csv)")
    tc = _ler_csv("tabela_c.csv")[1:]
    for c in CENARIOS:
        orig = [r for r in tc if r[0] == c and r[1] == "200"]
        rg = dados["mc200"][c]
        novo = [[f"{rg['d'][k]/1000:.3f}", f"{rg['p_conexo'][k]:.4f}",
                 f"{rg['ic'][k]:.4f}"] for k in range(len(rg["d"]))]
        dif = sum(1 for o, n in zip(orig, novo) if o[2:5] != n)
        reg(len(orig) == len(novo) == 401 and dif == 0,
            f"{c}: {len(novo)} pontos, {dif} divergentes")

    # Fig. 5 — síntese contra tabela_e_consolidada.csv
    linhas.append("Fig. 5 — síntese (tabela_e_consolidada.csv)")
    te = {(r[0], r[1]): r for r in _ler_csv("tabela_e_consolidada.csv")[1:]}
    for c in CENARIOS:
        d = dados["mc_sint"][c]
        for i in range(d["esp"].size):
            novo = [f"{d[k][i]/1000:.2f}" for k in ("det", "d90", "d50", "d10")]
            o = te[(c, f"{d['esp'][i]:.0f}")][2:6]
            reg(novo == o, f"{c} {d['esp'][i]:.0f} m: {novo} (orig. {o})")

    # Fig. 6 — patamares contra as linhas 'escada' de tabela_c.csv
    linhas.append("Fig. 6 — patamares (tabela_c.csv, precisão completa)")
    esc = dados["escada"]
    for r in (r for r in tc if r[0] == "escada"):
        k = int(r[3].split(">=")[1])
        alvo = float(r[4].split("=")[1])
        v = mc._cruza(esc["d"], esc[f"p_{k}"], alvo)
        reg(repr(v) == r[5] or (v is None and r[5] == "nan"),
            f"maior >= {k}, P = {alvo:.2f}: {v} (orig. {r[5]})")
    with open(os.path.join(DIR_ORIG, "relatorio_c.txt"), encoding="utf-8") as f:
        rel = f.read()
    sil = [mc._cruza(esc["d"], esc["p_silencio"], a) for a in (0.50, 0.90, 0.99)]
    m = re.search(r"todos os USVs isolados\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", rel)
    reg(m and [km(x) for x in sil] == list(m.groups()),
        f"silêncio completo P = 0.50/0.90/0.99: {[km(x) for x in sil]}"
        f" (orig. {list(m.groups()) if m else None})")

    # Fig. 7 — sensibilidade contra relatorio_c.txt
    linhas.append("Fig. 7 — sensibilidade a sigma_prop (relatorio_c.txt)")
    for sg, rg in sorted(dados["sens"].items()):
        v = [mc.distancia_de_probabilidade(rg, p) for p in (0.90, 0.50, 0.10)]
        novo = [km(x) if x is not None else "--" for x in v]
        m = re.search(rf"^\s+{sg:.0f} dB \|\s+(\S+)\s+(\S+)\s+(\S+)\s+\|",
                      rel, re.M)
        o = list(m.groups()) if m else None
        reg(novo == o, f"{sg:.0f} dB: {novo} (orig. {o})")

    linhas.append("")
    linhas.append("RESULTADO: APROVADA — valores plotados idênticos aos do TCC"
                  if falhas == 0 else f"RESULTADO: {falhas} FALHA(S)")
    txt = ("CONFERÊNCIA DAS FIGURAS EM INGLÊS CONTRA OS RESULTADOS DO TCC\n"
           + "=" * 70 + "\n" + "\n".join(linhas) + "\n")
    with open(os.path.join(DIR_SAIDA, "conferencia_en.txt"), "w",
              encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    return falhas == 0


# =============================================================================
# EXECUÇÃO
# =============================================================================
# =============================================================================
# CONVERGÊNCIA (Artigo 2, Seção 5) — recalcula com as funções do bloco C, mesma
# semente; confere os marcos contra a tabela de convergência do TCC.
# =============================================================================
TCC_CONV = {50.0: (4.12, [0.4500, 0.4580, 0.4810, 0.4985, 0.4906, 0.4893, 0.4917, 0.4934]),
            200.0: (16.85, [0.4900, 0.4980, 0.5100, 0.5200, 0.5110, 0.5072, 0.5083, 0.5105]),
            500.0: (32.14, [0.4900, 0.4880, 0.4960, 0.5070, 0.4996, 0.4964, 0.4973, 0.4990])}


def fig_convergence():
    cores = {50.0: NAVY, 200.0: TERRA, 500.0: "#2e7d32"}
    linhas, aprovada = [], True
    fig, ax = plt.subplots(figsize=(COLUNA, 2.5))
    n = np.arange(1, mc.N_RODADAS + 1)
    faixa = 1.96 * np.sqrt(0.25 / n)
    ax.fill_between(n, 0.5 - faixa, 0.5 + faixa, color="0.88", lw=0,
                    label="95% half-width at $P$ = 0.5")
    for esp in (50.0, 200.0, 500.0):
        d = mc.distancia_meia_probabilidade("EL-3", esp)
        curva, marcos = mc.analise_convergencia("EL-3", esp, d)
        d_tcc, p_tcc = TCC_CONV[esp]
        ok_d = f"{d/1000:.2f}" == f"{d_tcc:.2f}"
        ok_p = all(f"{p:.4f}" == f"{q:.4f}" for (k, p, ic), q in zip(marcos, p_tcc))
        aprovada &= ok_d and ok_p
        linhas.append(f"  [{'OK' if ok_d and ok_p else 'FALHA'}] {esp:.0f} m: d = {d/1000:.2f} km "
                      f"(TCC {d_tcc:.2f}); P = {[f'{p:.4f}' for k, p, ic in marcos]}")
        ax.plot(n, curva, color=cores[esp], lw=0.9,
                label=f"{esp:.0f} m, at {d/1000:.2f} km")
    ax.axvline(10000, color="0.45", lw=0.7, ls="--")
    ax.annotate("10 000 runs", xy=(10000, 0.03), xycoords=("data", "axes fraction"),
                xytext=(-3, 0), textcoords="offset points", ha="right", va="bottom",
                color="0.35")
    ax.set_xscale("log")
    ax.set_xlim(10, mc.N_RODADAS)
    ax.set_ylim(0.30, 0.70)
    ax.set_xlabel("Cumulative number of runs")
    ax.set_ylabel("Estimated P(swarm connected)")
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.legend(loc="upper right", framealpha=0.95)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_convergence")
    linhas.append("\nRESULTADO: " + ("APROVADA" if aprovada else "REPROVADA"))
    with open(os.path.join(DIR_SAIDA, "conferencia_convergencia_en.txt"), "w",
              encoding="utf-8") as f:
        f.write("Conferência da convergência (EL-3, J-C) contra o TCC\n" + "\n".join(linhas) + "\n")
    print("\n".join(linhas))


# =============================================================================
# sigma = 0 x sigma = 3 (Artigo 2, Seção 6.3) — a partir do cache (mesmos dados
# da figura de sensibilidade); confere os pontos contra o TCC.
# =============================================================================
def _cruza(d, p, nivel):
    """Distância (m) em que p cai a 'nivel', vindo de longe; interpolação linear."""
    for i in range(len(d) - 1):
        if (p[i] - nivel) * (p[i + 1] - nivel) <= 0 and p[i] != p[i + 1]:
            return d[i] + (nivel - p[i]) * (d[i + 1] - d[i]) / (p[i + 1] - p[i])
    return None


def fig_sigma0_vs_3(dados):
    s0, s3 = dados["sens"][0.0], dados["sens"][u.SIGMA_PROPAGACAO]
    alc = s3["alcance_det"] / 1000.0
    fig, ax = plt.subplots(figsize=(COLUNA, 2.6))
    ax.plot(s0["d"] / 1000.0, s0["p_conexo"], color="#111111", lw=1.0,
            label=r"$\sigma_{\mathrm{prop}}$ = 0 dB")
    ax.plot(s3["d"] / 1000.0, s3["p_conexo"], color=TERRA, lw=1.8,
            label=r"$\sigma_{\mathrm{prop}}$ = 3 dB (adopted)")
    ax.axvline(alc, color="0.45", lw=0.7, ls="-.")
    linhas, ok = [], True
    tcc = {0.90: 23.23, 0.50: 16.76, 0.10: 12.53}
    for nv, off, ha, va in ((0.90, (4, 3), "left", "bottom"), (0.50, (4, 3), "left", "bottom"),
                            (0.10, (-4, -3), "right", "top")):
        x = _cruza(s3["d"], s3["p_conexo"], nv) / 1000.0
        ok &= f"{x:.2f}" == f"{tcc[nv]:.2f}"
        linhas.append(f"  P = {nv:.2f}: {x:.2f} km (TCC {tcc[nv]:.2f}); razão {x/alc:.2f}")
        ax.plot([x], [nv], "o", ms=3.2, color=TERRA, mfc="white", mew=0.9, zorder=5)
        ax.annotate(f"{x:.2f} km (\u00d7{x/alc:.2f})", xy=(x, nv), xytext=off,
                    textcoords="offset points", ha=ha, va=va, color="0.15")
        ax.axhline(nv, color="0.6", lw=0.5, ls=":")
    ax.annotate(f"Stage 1 range:\n{km(alc)} km", xy=(alc, 0.75), xytext=(4, 0),
                textcoords="offset points", ha="left", va="center", color="0.25",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax.set_xlabel(X_DIST)
    ax.set_ylabel("P(swarm connected)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(26, 9)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, framealpha=0.95)
    fig.tight_layout(pad=0.3)
    gravar(fig, "fig_sigma0_vs_3")
    linhas.append("RESULTADO: " + ("APROVADA" if ok else "REPROVADA"))
    print("\n".join(linhas))
    with open(os.path.join(DIR_SAIDA, "conferencia_sigma03_en.txt"), "w", encoding="utf-8") as f:
        f.write("Conferência sigma 0 x 3 (EL-3, 200 m, J-C) contra o TCC\n" + "\n".join(linhas) + "\n")


def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    if "--sharc" in sys.argv:
        fig_sharc()
        return
    dv = dados_varredura()
    if "--sigma03" in sys.argv:
        with open(CACHE, "rb") as f:
            fig_sigma0_vs_3(pickle.load(f))
        return
    if "--convergencia" in sys.argv:
        fig_convergence()
        return
    if "--varredura" in sys.argv:
        fig_sweep_period(dv)
        fig_sweep_band(dv)
        conferir_varredura(dv)
        return
    if "--reusar" in sys.argv and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            dados = pickle.load(f)
        print(f"dados lidos do cache {CACHE}")
    else:
        dados = levantar_dados()
        with open(CACHE, "wb") as f:
            pickle.dump(dados, f)

    print("\nGerando figuras")
    fig_formation()
    fig_js_cascade(dados)
    fig_range_vs_spacing(dados)
    fig_pconnected(dados)
    fig_mc_synthesis(dados)
    fig_denial_levels(dados)
    fig_sigma_sensitivity(dados)
    fig_sweep_period(dv)
    fig_sweep_band(dv)
    print()
    conferir(dados)
    conferir_varredura(dv)


if __name__ == "__main__":
    main()
