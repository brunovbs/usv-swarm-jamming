# -*- coding: utf-8 -*-
"""
bloco_e_consolidacao.py — Consolidação das duas etapas de simulação

Reúne os resultados dos blocos anteriores e executa a verificação de
consistência entre as duas etapas: a simulação de Monte Carlo, quando privada de incerteza, deve
reproduzir a simulação determinística. Se não reproduzir, há erro de
implementação em uma das duas.

Produz também as tabelas e figuras de síntese destinadas ao Capítulo 4.

Saídas, gravadas em ./resultados/ :
  - fig_e_confronto.png       : determinístico contra Monte Carlo
  - fig_e_sintese_final.png   : alcance de negação com envelope de incerteza
  - tabela_e_consolidada.csv  : todos os resultados num só arquivo
  - relatorio_e.txt           : relatório consolidado das verificações

Execução:  python3 bloco_e_consolidacao.py
Requisitos: numpy, matplotlib
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import usv_ew as u
from estilo_figuras import SWARM, num, virgula_nos_eixos
import bloco_c_montecarlo as mc

# =============================================================================
# CONFIGURAÇÃO DESTE BLOCO
# =============================================================================
INTERFERIDOR   = "J-C"
CENARIOS_RODAR = ["EL-2", "EL-3"]
ESPACAMENTOS_ENSAIO  = [50.0, 200.0, 500.0]                    # os três do trabalho
ESPACAMENTOS_SINTESE = [100.0, 200.0, 300.0, 400.0, 500.0, 750.0]

TOLERANCIA_CONSISTENCIA = 0.05   # 5 % de desvio admitido entre as duas etapas
DIR_SAIDA = "resultados"
CORES = {"EL-2": "#b5451f", "EL-3": "#1f3864"}


# =============================================================================
# VERIFICAÇÃO DE CONSISTÊNCIA ENTRE AS ETAPAS
# =============================================================================
def verifica_consistencia(verbose=True):
    """
    Compara o alcance determinístico da Etapa 1 com o ponto de meia
    probabilidade da Etapa 2 executada SEM incerteza (sigma = 0).

    Sem dispersão nas entradas, a Monte Carlo degenera no caso determinístico:
    todas as rodadas produzem o mesmo resultado, e a curva de probabilidade
    vira um degrau na distância calculada pela Etapa 1. Divergência aqui
    indicaria erro de implementação em uma das duas etapas.
    """
    if verbose:
        print("=" * 78)
        print("VERIFICAÇÃO DE CONSISTÊNCIA — Etapa 1 contra Etapa 2 sem incerteza")
        print("=" * 78)
        print(f"  {'cenário':>8}{'espaç.':>9}{'determinístico':>17}"
              f"{'Monte Carlo σ=0':>18}{'desvio':>10}")

    tudo_ok = True
    linhas = []
    for cen in CENARIOS_RODAR:
        for esp in ESPACAMENTOS_ENSAIO:
            nulo = u.primeiro_nulo(u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["freq"])
            if esp > nulo:
                continue
            det = u.alcance_conectividade(esp, cen, INTERFERIDOR)
            # malha fina e cruzamento interpolado: sem dispersão de propagação
            # a curva é um degrau, e uma malha grossa não o localiza
            reg = mc.varrer_monte_carlo(cen, esp, INTERFERIDOR,
                                        n_rodadas=200, n_pontos=401, sigma_prop=0.0)
            meio = mc.distancia_de_probabilidade(reg, 0.5)
            degrau = meio * 1000.0 if meio is not None else float("nan")
            desvio = abs(degrau - det) / det if det > 0 else float("nan")
            ok = desvio <= TOLERANCIA_CONSISTENCIA
            tudo_ok &= bool(ok)
            lin = (f"  {cen:>8}{esp:>8.0f}m{det/1000:>14.2f} km"
                   f"{degrau/1000:>15.2f} km{desvio*100:>8.1f} %"
                   f"   [{'OK' if ok else 'FALHA'}]")
            if verbose:
                print(lin)
            linhas.append(lin)

    if verbose:
        print(f"\n  CONSISTÊNCIA: {'APROVADA' if tudo_ok else 'REPROVADA'}")
        print("  Sem dispersão nas entradas, a Monte Carlo degenera no caso")
        print("  determinístico. A concordância confirma que as duas etapas")
        print("  implementam a mesma física.")
    return tudo_ok, linhas


# =============================================================================
# CONFRONTO E SÍNTESE
# =============================================================================
def cruzamentos(reg, niveis=(0.90, 0.50, 0.10)):
    """Distâncias [m] em que a probabilidade de conectividade cruza cada nível."""
    # interpolação linear entre os pontos vizinhos da malha, como no Bloco C
    saida = []
    for p in niveis:
        v = mc.distancia_de_probabilidade(reg, p)
        saida.append(v * 1000.0 if v is not None else float("nan"))
    return saida


def _km(v_m):
    """Distância em km com duas casas; '--' quando não atingida."""
    return "--" if not np.isfinite(v_m) else f"{v_m / 1000:.2f}"


def levanta_sintese(espacamentos=ESPACAMENTOS_SINTESE):
    """
    Para cada cenário e espaçamento, reúne o alcance determinístico e os
    pontos de 0,90, 0,50 e 0,10 da curva de probabilidade.
    """
    dados = {}
    for cen in CENARIOS_RODAR:
        nulo = u.primeiro_nulo(u.CENARIOS[cen]["h_usv"],
                               u.CENARIOS[cen]["h_usv"],
                               u.CENARIOS[cen]["freq"])
        esp_val, det, d90, d50, d10 = [], [], [], [], []
        for esp in espacamentos:
            if esp > nulo:
                continue
            print(f"    {cen} / {esp:.0f} m ...", flush=True)
            reg = mc.varrer_monte_carlo(cen, esp, INTERFERIDOR)
            a, b, c = cruzamentos(reg)
            esp_val.append(esp)
            det.append(u.alcance_conectividade(esp, cen, INTERFERIDOR))
            d90.append(a); d50.append(b); d10.append(c)
        dados[cen] = {"esp": np.array(esp_val), "det": np.array(det),
                      "d90": np.array(d90), "d50": np.array(d50),
                      "d10": np.array(d10)}
    return dados


def figura_confronto(caminho):
    """Curvas de probabilidade com e sem incerteza, contra o alcance determinístico."""
    fig, axs = plt.subplots(1, len(ESPACAMENTOS_ENSAIO),
                            figsize=(13, 4.4), sharey=True)
    for ax, esp in zip(axs, ESPACAMENTOS_ENSAIO):
        for cen in CENARIOS_RODAR:
            nulo = u.primeiro_nulo(u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["freq"])
            if esp > nulo:
                continue
            com = mc.varrer_monte_carlo(cen, esp, INTERFERIDOR)
            sem = mc.varrer_monte_carlo(cen, esp, INTERFERIDOR, sigma_prop=0.0)
            ax.plot(com["d"] / 1000, com["p_conexo"], lw=2.1,
                    color=CORES[cen], label=f"{cen}: com incerteza")
            ax.plot(sem["d"] / 1000, sem["p_conexo"], lw=1.3, ls="--",
                    color=CORES[cen], alpha=0.8, label=f"{cen}: sem incerteza")
            ax.axvline(com["alcance_det"] / 1000, color=CORES[cen],
                       lw=1.0, ls=":", alpha=0.7)
        ax.set_title(f"Espaçamento de {esp:.0f} m", fontsize=10)
        ax.set_xlabel("Distância (km)")
        virgula_nos_eixos(ax)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_ylim(-0.03, 1.03)
        ax.invert_xaxis()
    axs[0].set_ylabel(f"P({SWARM} conexo)")
    axs[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


def figura_sintese_final(dados, caminho):
    """Alcance de negação com o envelope de incerteza da Monte Carlo."""
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for cen in CENARIOS_RODAR:
        d = dados[cen]
        if d["esp"].size == 0:
            continue
        ax.fill_between(d["esp"], d["d10"] / 1000, d["d90"] / 1000,
                        color=CORES[cen], alpha=0.18, lw=0,
                        label=f"{cen}: faixa de P entre 0,90 e 0,10")
        ax.plot(d["esp"], d["d50"] / 1000, "-", color=CORES[cen], lw=2.2,
                label=f"{cen}: P(conexo) = 0,50")
        ax.plot(d["esp"], d["det"] / 1000, "o--", color=CORES[cen], lw=1.4,
                ms=4.5, alpha=0.85, label=f"{cen}: determinístico")
    for cen in CENARIOS_RODAR:
        hz = u.horizonte_radio(u.INTERFERIDORES[INTERFERIDOR]["h_jam"],
                               u.CENARIOS[cen]["h_usv"]) / 1000
        ax.axhline(hz, color=CORES[cen], lw=1.0, ls=":", alpha=0.6)
        ax.annotate(f"Horizonte de rádio, {cen}: {num(hz)} km",
                    xy=(0.015, hz), xycoords=("axes fraction", "data"),
                    ha="left", va="bottom", fontsize=8, color=CORES[cen])
    ax.set_xlabel(f"Espaçamento entre os USVs do {SWARM} (m)")
    ax.set_ylabel("Distância do interferidor (km)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8.5, loc="lower right")
    virgula_nos_eixos(ax)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


# =============================================================================
# EXECUÇÃO
# =============================================================================
def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    rel = []

    u.resumo_configuracao()
    print()

    # ---- 1. Confronto com o cálculo publicado pela fonte ----
    print("=" * 78)
    print("VERIFICAÇÃO 1 — confronto com cálculo publicado")
    print("=" * 78)
    ok_herv = u.verifica_hervagault()
    ok_herv6 = u.verifica_hervagault(g_rx=6.0)

    def _desvios(g):
        return " e ".join(f"{d[4]*100:.1f} %".replace(".", ",")
                          for d in u.desvios_hervagault(g))

    rel.append("VERIFICAÇÃO 1 — confronto com cálculo publicado")
    rel.append("  Fonte: HERVAGAULT (2019), Figura 3-8. Alcance CALCULADO pela")
    rel.append("  fonte com o modelo de dois raios; não é medição.")
    rel.append(f"  Ganho de 7 dBi, o da fonte ........ desvios de {_desvios(7.0)}")
    rel.append(f"  Ganho de 6 dBi, o medido ......... desvios de {_desvios(6.0)}")
    rel.append(f"  Resultado: {'APROVADA' if ok_herv else 'REPROVADA'} "
               f"(critério: desvio inferior a 10 %); com 6 dBi, "
               f"{'também aprovada' if ok_herv6 else 'REPROVADA'}")
    print()

    # ---- 2. Consistência entre as etapas ----
    ok_cons, linhas_cons = verifica_consistencia()
    rel.append("\n" + "=" * 74)
    rel.append("VERIFICAÇÃO 2 — consistência entre as duas etapas de simulação")
    rel.append("  A Monte Carlo executada sem variabilidade de propagação deve")
    rel.append("  reproduzir o alcance de negação da Etapa 1 (perda de")
    rel.append("  conectividade, distância medida até o centro da formação).")
    rel.append("  Tolerância: 5 %.")
    rel.append("")
    rel.extend(linhas_cons)
    rel.append(f"\n  Resultado: {'APROVADA' if ok_cons else 'REPROVADA'}")
    print()

    # ---- 3. Nota sobre o confronto com o SHARC ----
    rel.append("\n" + "=" * 74)
    rel.append("VERIFICAÇÃO 3 — confronto com o simulador SHARC (Anatel)")
    rel.append("  Executada pelo bloco D. Comparação numérica direta entre o")
    rel.append("  módulo de propagação em espaço livre do SHARC e o deste")
    rel.append("  trabalho, de 50 m a 35 km, em 2,45 e 5,8 GHz.")
    rel.append("  Resultado: desvio constante de 0,0082 dB, rastreável ao")
    rel.append("  arredondamento de constantes: 0,0060 dB da velocidade da luz adotada")
    rel.append("  neste trabalho e 0,0022 dB da constante do SHARC, em sentido oposto.")
    rel.append("  Ver relatorio_d.txt.")

    # ---- 4. Síntese ----
    print("=" * 78)
    print("LEVANTAMENTO DA SÍNTESE")
    print("=" * 78)
    dados = levanta_sintese()

    rel.append("\n" + "=" * 74)
    rel.append("SÍNTESE DOS RESULTADOS")
    rel.append(f"Interferidor {INTERFERIDOR} · varredura em frequência · "
               f"limiar J/S = {u.LIMIAR_JS:.0f} dB")
    rel.append("Distâncias em km.")
    rel.append("")
    rel.append(f"  {'cenário':>8}{'espaç.':>9}{'determ.':>10}"
               f"{'P=0,90':>10}{'P=0,50':>10}{'P=0,10':>10}{'transição':>12}")
    csv = ["cenario;espacamento_m;determinstico_km;P090_km;P050_km;P010_km;transicao_km"]
    for cen in CENARIOS_RODAR:
        d = dados[cen]
        for i in range(d["esp"].size):
            tr = (d["d90"][i] - d["d10"][i]) / 1000
            lin = (f"  {cen:>8}{d['esp'][i]:>8.0f}m{d['det'][i]/1000:>10.2f}"
                   f"{_km(d['d90'][i]):>10}{_km(d['d50'][i]):>10}"
                   f"{_km(d['d10'][i]):>10}{_km(tr * 1000):>12}")
            print(lin)
            rel.append(lin)
            csv.append(f"{cen};{d['esp'][i]:.0f};{d['det'][i]/1000:.2f};"
                       f"{d['d90'][i]/1000:.2f};{d['d50'][i]/1000:.2f};"
                       f"{d['d10'][i]/1000:.2f};{tr:.2f}")

    rel.append("")
    rel.append("  LEITURA DAS COLUNAS")
    rel.append("    determinístico : alcance de negação da Etapa 1: distância do")
    rel.append("                     centro da formação em que o swarm perde a")
    rel.append("                     conectividade.")
    rel.append("    --             : valor não atingido dentro do horizonte de")
    rel.append("                     rádio (a curva já está abaixo desse nível")
    rel.append("                     quando o swarm ingressa no horizonte).")
    rel.append("    P = 0,90       : início perceptível da degradação. Interessa")
    rel.append("                     ao DEFENSOR, que quer saber a partir de quando")
    rel.append("                     seu swarm deixa de ser confiável.")
    rel.append("    P = 0,50       : ponto de igual chance; melhor termo de")
    rel.append("                     comparação com o valor determinístico.")
    rel.append("    P = 0,10       : negação com 90 % de êxito. Interessa a quem")
    rel.append("                     PLANEJA o emprego do interferidor.")
    rel.append("    transição      : largura entre 0,90 e 0,10; mede o quanto a")
    rel.append("                     incerteza espalha a degradação.")

    # ---- 5. Figuras ----
    print("\n  gerando figuras ...", flush=True)
    figura_confronto(os.path.join(DIR_SAIDA, "fig_e_confronto.png"))
    figura_sintese_final(dados, os.path.join(DIR_SAIDA, "fig_e_sintese_final.png"))

    # ---- 6. Gravação ----
    with open(os.path.join(DIR_SAIDA, "tabela_e_consolidada.csv"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(csv) + "\n")
    with open(os.path.join(DIR_SAIDA, "relatorio_e.txt"), "w",
              encoding="utf-8") as f:
        f.write("BLOCO E — RELATÓRIO CONSOLIDADO DAS VERIFICAÇÕES\n")
        f.write("Análise do uso de jamming na degradação do enlace de\n")
        f.write("comunicação entre USVs\n")
        f.write("=" * 78 + "\n\n")
        f.write("\n".join(rel) + "\n")

    veredito = ok_herv and ok_cons
    print("\n" + "=" * 78)
    print(f"BLOCO E — VEREDITO GERAL: {'APROVADA' if veredito else 'ATENÇÃO'}")
    print("  Verificação 1 (cálculo publicado) . " + ("OK" if ok_herv else "FALHA"))
    print("  Verificação 2 (consistência) ...... " + ("OK" if ok_cons else "FALHA"))
    print("  Verificação 3 (SHARC) ............. ver relatorio_d.txt")
    print("=" * 78)
    print(f"\nArquivos gravados em ./{DIR_SAIDA}/")


if __name__ == "__main__":
    main()
