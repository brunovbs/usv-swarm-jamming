# -*- coding: utf-8 -*-
"""
bloco_b_deterministico.py — Etapa 1 da simulação (determinística)

Roteiro: um swarm de quatro USVs em formação em losango aproxima-se
radialmente de um interferidor costeiro fixo. Mede-se a razão entre a
interferência e o sinal legítimo à medida que a distância diminui, e
identifica-se a partir de que distância a interferência supera o sinal
no limiar adotado, negando o enlace.

Cenários: J-C contra EL-2 e EL-3, com espaçamentos de 50, 200 e 500 m.

Saídas, gravadas em ./resultados/ :
  - fig_b_espacamento_XXXm.png : razão J/S contra distância
  - fig_b_sintese.png          : alcance de negação contra espaçamento
  - tabela_b.csv               : distâncias e potências
  - relatorio_b.txt            : marcos de degradação do grafo

Execução:  python3 bloco_b_deterministico.py
Requisitos: numpy, matplotlib
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")            # backend sem interface gráfica
import matplotlib.pyplot as plt

import usv_ew as u
from estilo_figuras import SWARM, num, virgula_nos_eixos

# =============================================================================
# CONFIGURAÇÃO DESTE BLOCO
# =============================================================================
INTERFERIDOR  = "J-C"                    # costeiro fixo
CENARIOS_RODAR = ["EL-2", "EL-3"]        # comparação de frequências
ESPACAMENTOS  = [50.0, 200.0, 500.0]     # m — extremo inferior, referência, extremo superior
PASSO_VARREDURA = 25.0                   # m — resolução da aproximação
DIR_SAIDA = "resultados"

CORES = {"EL-2": "#b5451f", "EL-3": "#1f3864"}


# =============================================================================
# NÚCLEO DA VARREDURA
# =============================================================================
def varrer_aproximacao(cenario, espacamento, interferidor=INTERFERIDOR,
                       passo=PASSO_VARREDURA):
    """
    Percorre a aproximação do swarm e devolve, para cada distância:
    distância ao interferidor, interferência recebida no USV mais exposto,
    razão J/S do enlace lateral e do diagonal, e o número de enlaces ativos.
    """
    cen = u.CENARIOS[cenario]
    jam = u.INTERFERIDORES[interferidor]
    freq, h_usv = cen["freq"], cen["h_usv"]
    h_jam, eirp = jam["h_jam"], jam["eirp"]

    d_max = u.horizonte_radio(h_jam, h_usv)
    distancias = np.arange(passo, d_max, passo)[::-1]   # do horizonte para perto

    # Comprimentos dos dois tipos de enlace na formação em losango
    d_lateral  = espacamento
    d_diagonal = espacamento * np.sqrt(2.0)

    # Sinal legítimo: constante, pois o espaçamento não muda na aproximação
    s_lateral  = float(u.potencia_recebida_usv(d_lateral,  freq))
    s_diagonal = float(u.potencia_recebida_usv(d_diagonal, freq))

    reg = {"d": [], "j_frente": [], "js_lateral": [], "js_diagonal": [],
           "n_ativos": [], "conexo": []}

    for d in distancias:
        pos = u.formacao_diamante(d, espacamento)
        ativos, j_no = u.estado_enlaces(pos, freq, h_jam, h_usv, eirp)
        j_frente = j_no["F"]                       # USV mais exposto
        reg["d"].append(d)
        reg["j_frente"].append(j_frente)
        reg["js_lateral"].append(j_frente - s_lateral)
        reg["js_diagonal"].append(j_frente - s_diagonal)
        reg["n_ativos"].append(len(ativos))
        reg["conexo"].append(u.esta_conexo(ativos))

    for k in reg:
        reg[k] = np.array(reg[k])
    reg["s_lateral"] = s_lateral
    reg["s_diagonal"] = s_diagonal
    reg["d_lateral"] = d_lateral
    reg["d_diagonal"] = d_diagonal
    return reg


def marcos_degradacao(reg):
    """
    Localiza os três marcos de degradação ao longo da aproximação:
      - primeira diagonal negada  (6 enlaces -> 5)
      - apenas o anel remanescente (4 enlaces)
      - todos os enlaces negados   (0 enlaces)
    Devolve dicionário com as distâncias [m], ou None quando não ocorre.
    """
    n = reg["n_ativos"]
    d = reg["d"]
    marcos = {"primeira_diagonal": None, "so_anel": None,
              "fragmenta": None, "colapso_total": None}
    for i in range(1, len(n)):
        if marcos["primeira_diagonal"] is None and n[i] < 6:
            marcos["primeira_diagonal"] = d[i]
        if marcos["so_anel"] is None and n[i] <= 4:
            marcos["so_anel"] = d[i]
        if marcos["fragmenta"] is None and not reg["conexo"][i]:
            marcos["fragmenta"] = d[i]
        if marcos["colapso_total"] is None and n[i] == 0:
            marcos["colapso_total"] = d[i]
    return marcos


# =============================================================================
# FIGURAS
# =============================================================================
def figura_por_espacamento(espacamento, dados, caminho):
    """
    Razão J/S contra a distância ao interferidor, para os dois cenários.
    A linha horizontal marca o limiar de negação.

    Nota: nos espaçamentos em que os dois cenários coincidem, as curvas se
    sobrepõem. EL-2 é traçado mais espesso e por baixo, de modo que a
    coincidência fique visível em vez de uma curva ocultar a outra.
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    ordem = ["EL-2", "EL-3"]
    larguras = {"EL-2": 4.0, "EL-3": 1.8}
    alphas = {"EL-2": 0.55, "EL-3": 1.0}

    for cen in ordem:
        if cen not in dados:
            continue
        reg = dados[cen]
        ax.plot(reg["d"] / 1000.0, reg["js_lateral"], color=CORES[cen],
                lw=larguras[cen], alpha=alphas[cen], solid_capstyle="round",
                label=f"{cen}: enlace lateral ({reg['d_lateral']:.0f} m)")
        ax.plot(reg["d"] / 1000.0, reg["js_diagonal"], color=CORES[cen],
                lw=larguras[cen] * 0.55, ls="--", alpha=alphas[cen] * 0.8,
                label=f"{cen}: enlace diagonal ({reg['d_diagonal']:.0f} m)")

    ax.axhline(u.LIMIAR_JS, color="0.2", lw=1.6, ls=":")
    ax.annotate(f"Limiar de negação: J/S = {u.LIMIAR_JS:.0f} dB",
                xy=(0.985, u.LIMIAR_JS), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=9, color="0.2",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none",
                          alpha=0.85))

    # Distâncias em que caem os enlaces do USV F, o mais exposto. As curvas
    # usam a interferência recebida em F, e o eixo mede a distância ao CENTRO
    # da formação; por isso a queda dos laterais de F ocorre meia diagonal
    # antes do alcance de referência calculado para um USV isolado.
    # Os valores vêm da mesma função exata que produz as tabelas do trabalho.
    linhas = []
    for cen in ordem:
        if cen not in dados:
            continue
        dd = u.distancia_evento(espacamento, cen, INTERFERIDOR,
                                "primeira_diagonal") / 1000.0
        dl = u.distancia_evento(espacamento, cen, INTERFERIDOR,
                                "conectividade") / 1000.0
        ax.axvline(dl, color=CORES[cen], lw=1.1, ls="-.", alpha=0.5)
        ax.axvline(dd, color=CORES[cen], lw=1.1, ls=":", alpha=0.5)
        linhas.append((cen, dd, dl))

    if linhas:
        txt = "Queda dos enlaces do USV F\n" + "\n".join(
            f"{c}: diagonal a {num(dd, 2)} km; laterais a {num(dl, 2)} km"
            for c, dd, dl in linhas)
        ax.text(0.015, 0.96, txt, transform=ax.transAxes, fontsize=9,
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.45", fc="white",
                          ec="0.7", alpha=0.92))

    ax.set_xlabel(f"Distância do {SWARM} ao interferidor (km)")
    ax.set_ylabel("Razão interferência/sinal, J/S (dB)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
    ax.set_ylim(-20, 30)
    ax.invert_xaxis()
    ax.annotate("Sentido da aproximação  →", xy=(0.985, 0.03),
                xycoords="axes fraction", ha="right", fontsize=9,
                color="0.4", style="italic")
    virgula_nos_eixos(ax)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


def figura_sintese(resumo, caminho):
    """Alcance de negação contra espaçamento, para os dois cenários."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    esp = np.array([50, 100, 150, 200, 300, 400, 500, 750, 1000], dtype=float)
    for cen in CENARIOS_RODAR:
        y = [u.alcance_conectividade(s, cen, INTERFERIDOR) / 1000.0 for s in esp]
        y = np.array(y, dtype=float)
        ax.plot(esp, y, "o-", color=CORES[cen], lw=2.0, ms=5, label=cen)
    for cen in CENARIOS_RODAR:
        hz = u.horizonte_radio(u.INTERFERIDORES[INTERFERIDOR]["h_jam"],
                               u.CENARIOS[cen]["h_usv"]) / 1000.0
        # Limite imposto pelo horizonte: o swarm não pode ser negado antes que
        # o USV F, meia diagonal à frente do centro, ingresse no horizonte.
        # Medido até o centro, esse limite vale horizonte + meia diagonal.
        nulo = u.primeiro_nulo(u.CENARIOS[cen]["h_usv"], u.CENARIOS[cen]["h_usv"],
                               u.CENARIOS[cen]["freq"])
        s_fino = np.linspace(esp.min(), min(esp.max(), nulo), 200)
        lim = hz + s_fino / np.sqrt(2.0) / 1000.0
        ax.plot(s_fino, lim, color=CORES[cen], lw=1.0, ls=":", alpha=0.7)
        ax.annotate(f"Limite do horizonte de rádio, {cen}", xy=(s_fino[3], lim[3]),
                    ha="left", va="bottom", fontsize=8, color=CORES[cen])
    ax.set_xlabel(f"Espaçamento entre os USVs do {SWARM} (m)")
    ax.set_ylabel("Alcance de negação (km)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=9, loc="lower right")
    virgula_nos_eixos(ax)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


# =============================================================================
# EXECUÇÃO
# =============================================================================
def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    u.resumo_configuracao()
    print()
    if not u.verifica_hervagault():
        print("\nATENÇÃO: a verificação do modelo falhou. Interrompendo.")
        return
    print()

    linhas_csv = ["cenario;espacamento_m;d_enlace_lateral_m;d_enlace_diagonal_m;"
                  "P_rx_lateral_dBm;P_rx_diagonal_dBm;limiar_lateral_dBm;"
                  "alcance_negacao_km;primeira_diagonal_km;so_anel_km;"
                  "fragmenta_km;colapso_total_km"]
    relatorio = []
    resumo = {}

    for esp in ESPACAMENTOS:
        dados = {}
        for cen in CENARIOS_RODAR:
            nulo = u.primeiro_nulo(u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["freq"])
            if esp > nulo:
                relatorio.append(f"{cen} / {esp:.0f} m : IGNORADO — espaçamento "
                                 f"acima do primeiro nulo ({nulo:.0f} m)")
                continue
            reg = varrer_aproximacao(cen, esp)
            dados[cen] = reg
            # marcos exatos, pela mesma função que produz as tabelas
            mk = {"primeira_diagonal": u.distancia_evento(esp, cen, INTERFERIDOR, "primeira_diagonal"),
                  "so_anel": u.distancia_evento(esp, cen, INTERFERIDOR, "so_anel"),
                  "fragmenta": u.distancia_evento(esp, cen, INTERFERIDOR, "conectividade"),
                  "colapso_total": u.distancia_evento(esp, cen, INTERFERIDOR, "colapso")}
            hz_mk = {k: u.limitado_pelo_horizonte(esp, cen, INTERFERIDOR, ev)
                     for k, ev in (("primeira_diagonal", "primeira_diagonal"),
                                   ("so_anel", "so_anel"),
                                   ("fragmenta", "conectividade"),
                                   ("colapso_total", "colapso"))}
            # alcance de negação: centro da formação, perda de conectividade
            alc = u.alcance_conectividade(esp, cen, INTERFERIDOR) / 1000.0

            def km(v):
                return f"{v/1000.0:.2f}" if v is not None else ""

            def kmh(k):
                return km(mk[k]) + (" (H)" if hz_mk[k] else "")

            linhas_csv.append(
                f"{cen};{esp:.0f};{reg['d_lateral']:.1f};{reg['d_diagonal']:.1f};"
                f"{reg['s_lateral']:.2f};{reg['s_diagonal']:.2f};"
                f"{reg['s_lateral']+u.LIMIAR_JS:.2f};{alc:.2f};"
                f"{km(mk['primeira_diagonal'])};{km(mk['so_anel'])};"
                f"{km(mk['fragmenta'])};{km(mk['colapso_total'])}")

            relatorio.append(
                f"\n{cen} / espaçamento {esp:.0f} m\n"
                f"  sinal recebido : lateral {reg['s_lateral']:7.1f} dBm  |  "
                f"diagonal {reg['s_diagonal']:7.1f} dBm\n"
                f"  limiar (P_rx+{u.LIMIAR_JS:.0f}) : lateral "
                f"{reg['s_lateral']+u.LIMIAR_JS:7.1f} dBm  |  diagonal "
                f"{reg['s_diagonal']+u.LIMIAR_JS:7.1f} dBm\n"
                f"  MARCOS DA APROXIMAÇÃO\n"
                f"    primeira diagonal negada .. {kmh('primeira_diagonal'):>6} km\n"
                f"    apenas o anel remanescente  {kmh('so_anel'):>6} km\n"
                f"    grafo fragmenta ........... {kmh('fragmenta'):>6} km\n"
                f"    colapso total ............. {kmh('colapso_total'):>6} km\n"
                f"  (distâncias ao centro da formação; H: etapa limitada pelo horizonte)\n"
                f"  alcance de negação (perda de conectividade, centro) : {alc:.2f} km")
            resumo[(cen, esp)] = alc

        if dados:
            cam = os.path.join(DIR_SAIDA, f"fig_b_espacamento_{esp:.0f}m.png")
            figura_por_espacamento(esp, dados, cam)
            print(f"  figura gravada: {cam}")

    figura_sintese(resumo, os.path.join(DIR_SAIDA, "fig_b_sintese.png"))
    print(f"  figura gravada: {os.path.join(DIR_SAIDA,'fig_b_sintese.png')}")

    with open(os.path.join(DIR_SAIDA, "tabela_b.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_csv) + "\n")
    with open(os.path.join(DIR_SAIDA, "relatorio_b.txt"), "w", encoding="utf-8") as f:
        f.write("ETAPA 1 — SIMULAÇÃO DETERMINÍSTICA\n")
        f.write("=" * 78 + "\n")
        f.write("\n".join(relatorio) + "\n")

    print("\n" + "=" * 78)
    print("RELATÓRIO")
    print("=" * 78)
    print("\n".join(relatorio))
    print("\nArquivos gravados em ./%s/" % DIR_SAIDA)


if __name__ == "__main__":
    main()
