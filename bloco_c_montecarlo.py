# -*- coding: utf-8 -*-
"""
bloco_c_montecarlo.py — Etapa 2 da simulação (Monte Carlo estática)

Repete o roteiro da Etapa 1 propagando a incerteza das condições de emprego.
Em cada rodada sorteiam-se o erro de manutenção de posição de cada USV,
a perturbação de proa da formação e a variabilidade de propagação. Do
conjunto de rodadas extraem-se probabilidades, e não valores pontuais.

O que se sorteia é a DISPERSÃO em torno dos valores nominais. A distância
ao interferidor é o eixo da varredura, e o espaçamento é parâmetro de
cenário — nenhum dos dois é sorteado.

Cenários: J-C contra EL-2 e EL-3, com espaçamentos de 50, 200 e 500 m.

Saídas, gravadas em ./resultados/ :
  - fig_c_conexo_XXXm.png   : P(swarm conexo) contra distância
  - fig_c_negacao_XXXm.png  : P(silêncio completo, todos os USVs isolados)
                              contra distância
  - fig_c_escada_criterios.png   : patamares de negação do swarm
  - fig_c_sensibilidade_sigma.png : sensibilidade à variabilidade de propagação
  - fig_c_convergencia.png  : estabilização da estimativa
  - tabela_c.csv            : probabilidades por ponto
  - relatorio_c.txt         : síntese e confronto com a Etapa 1

Execução:  python3 bloco_c_montecarlo.py
Requisitos: numpy, matplotlib
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import usv_ew as u
from estilo_figuras import SWARM, num, virgula_nos_eixos

# =============================================================================
# CONFIGURAÇÃO DESTE BLOCO
# =============================================================================
INTERFERIDOR   = "J-C"
CENARIOS_RODAR = ["EL-2", "EL-3"]
ESPACAMENTOS   = [50.0, 200.0, 500.0]

N_RODADAS      = 60000        # rodadas por ponto de distância
N_PONTOS       = 401          # pontos da varredura de distância
# Uma só configuração para TODAS as curvas de probabilidade: a principal, a
# de sensibilidade e a dos patamares. Com os mesmos argumentos, a mesma curva
# sai idêntica em qualquer análise, e os números coincidem entre as tabelas.
SEMENTE        = 20260901     # semente fixa, para reprodutibilidade

DIR_SAIDA = "resultados"
CORES = {"EL-2": "#b5451f", "EL-3": "#1f3864"}


# =============================================================================
# SORTEIO DE UMA RODADA
# =============================================================================
def _param(cenario, interferidor):
    cen = u.CENARIOS[cenario]
    jam = u.INTERFERIDORES[interferidor]
    return (cen["freq"], cen["h_usv"], jam["h_jam"], jam["eirp"])


def rodadas(rng, d_jammer, espacamento, cenario, interferidor=INTERFERIDOR,
            n=N_RODADAS, sigma_prop=None):
    """
    Executa n sorteios do cenário na distância indicada.

    Variáveis aleatórias, declaradas em usv_ew.py:
      - erro de manutenção de posição : normal, sigma = SIGMA_POSICAO
        (âncora: Hervagault §5.7 mediu erro máximo de 3 m em ensaio de campo)
      - perturbação de proa           : normal, sigma = SIGMA_PROA graus
      - variabilidade de propagação   : normal, sigma = SIGMA_PROPAGACAO dB

    Devolve (conexo, isolado, n_arestas), cada um com n elementos.
    """
    if sigma_prop is None:
        sigma_prop = u.SIGMA_PROPAGACAO
    freq, h_usv, h_jam, eirp = _param(cenario, interferidor)
    return u.rodadas_vetorizadas(rng, d_jammer, espacamento, freq, h_usv,
                                 h_jam, eirp, n, u.SIGMA_POSICAO,
                                 u.SIGMA_PROA, sigma_prop)


_MEMO = {}


def malha_distancias(cenario, espacamento, interferidor=INTERFERIDOR,
                     n_pontos=N_PONTOS):
    """Malha única de distâncias ao centro da formação, do longe para o perto."""
    cen = u.CENARIOS[cenario]
    jam = u.INTERFERIDORES[interferidor]
    hz = u.horizonte_radio(jam["h_jam"], cen["h_usv"])
    alc = u.alcance_negacao(espacamento, cenario, interferidor)
    return np.linspace(min(hz * 0.99, alc * 3.0), max(alc * 0.25, 300.0),
                       n_pontos)


def varrer_monte_carlo(cenario, espacamento, interferidor=INTERFERIDOR,
                       n_rodadas=N_RODADAS, n_pontos=N_PONTOS, semente=SEMENTE,
                       sigma_prop=None):
    """
    Percorre a aproximação e, em cada ponto da malha, executa n_rodadas
    sorteios. De cada sorteio registra o tamanho do maior grupo de USVs
    mutuamente alcançáveis, do qual derivam todas as probabilidades:

      p_conexo  : maior grupo com 4 USVs (swarm conexo, patamar íntegro)
      p_3, p_2  : maior grupo com ao menos 3 / ao menos 2 USVs
      p_isolado : maior grupo com 1 USV (silêncio completo)

    Também devolve a semilargura do intervalo de confiança de 95 % de
    P(conexo). O resultado é guardado em memória: a mesma chamada, em qualquer
    análise, devolve exatamente a mesma curva.
    """
    if sigma_prop is None:
        sigma_prop = u.SIGMA_PROPAGACAO
    chave = (cenario, float(espacamento), interferidor, int(n_rodadas),
             int(n_pontos), int(semente), float(sigma_prop))
    if chave in _MEMO:
        return _MEMO[chave]

    freq, h_usv, h_jam, eirp = _param(cenario, interferidor)
    distancias = malha_distancias(cenario, espacamento, interferidor, n_pontos)
    rng = np.random.default_rng(semente)
    p4, p3, p2, p1, arestas, ic = [], [], [], [], [], []
    for d in distancias:
        maior, na = u.rodadas_estrutura(rng, d, espacamento, freq, h_usv, h_jam,
                                        eirp, n_rodadas, u.SIGMA_POSICAO,
                                        u.SIGMA_PROA, sigma_prop)
        c = float((maior == 4).mean())
        p4.append(c)
        p3.append(float((maior >= 3).mean()))
        p2.append(float((maior >= 2).mean()))
        p1.append(float((maior == 1).mean()))
        arestas.append(float(na.mean()))
        ic.append(1.96 * np.sqrt(max(c * (1.0 - c), 1e-12) / n_rodadas))

    reg = {"d": distancias, "p_conexo": np.array(p4), "p_4": np.array(p4),
           "p_3": np.array(p3), "p_2": np.array(p2),
           "p_isolado": np.array(p1), "p_silencio": np.array(p1),
           "arestas": np.array(arestas), "ic": np.array(ic),
           "horizonte": u.horizonte_radio(h_jam, h_usv),
           # alcance de negação do swarm, medido até o centro da formação
           "alcance_det": u.alcance_conectividade(espacamento, cenario,
                                                  interferidor)}
    _MEMO[chave] = reg
    return reg


def distancia_meia_probabilidade(cenario, espacamento, interferidor=INTERFERIDOR,
                                 n_busca=3000, semente=SEMENTE):
    """
    Localiza, por busca binária, a distância em que P(swarm conexo) vale 0,5.

    É nesse ponto que a variância de uma proporção é máxima e a estimativa
    de Monte Carlo converge mais lentamente. A análise de convergência é
    conduzida ali, por ser a condição mais exigente.

    A busca fica restrita ao horizonte de rádio: além dele não há visada e
    a negação é impossível por geometria, de modo que P(conexo) vale 1.
    """
    cen = u.CENARIOS[cenario]
    jam = u.INTERFERIDORES[interferidor]
    hz = u.horizonte_radio(jam["h_jam"], cen["h_usv"])
    rng = np.random.default_rng(semente)

    lo, hi = 300.0, hz * 0.995          # perto (P baixo) e longe (P alto)
    for _ in range(28):
        meio = 0.5 * (lo + hi)
        con, _, _ = rodadas(rng, meio, espacamento, cenario, interferidor, n_busca)
        if con.mean() < 0.5:
            lo = meio                    # ainda muito perto: afastar
        else:
            hi = meio
    return 0.5 * (lo + hi)


def analise_convergencia(cenario, espacamento, d_jammer, interferidor=INTERFERIDOR,
                         n_max=N_RODADAS, semente=SEMENTE):
    """
    Acompanha a estimativa de P(conexo) à medida que as rodadas se acumulam,
    para demonstrar a partir de quantas repetições ela se estabiliza.
    """
    rng = np.random.default_rng(semente)
    con, _, _ = rodadas(rng, d_jammer, espacamento, cenario, interferidor, n_max)
    curva = np.cumsum(con) / np.arange(1, n_max + 1)
    marcos = []
    for k in (100, 500, 1000, 2000, 5000, 10000, 20000, 60000):
        if k <= n_max:
            p = float(curva[k - 1])
            marcos.append((k, p, 1.96 * np.sqrt(max(p * (1 - p), 1e-12) / k)))
    return curva, marcos


# =============================================================================
# FIGURAS
# =============================================================================
def figura_probabilidade(espacamento, dados, chave, titulo, rotulo_y, caminho):
    """Curva de probabilidade contra distância, com faixa de confiança."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for cen, reg in dados.items():
        y = reg[chave]
        ax.plot(reg["d"] / 1000.0, y, "-", color=CORES[cen], lw=2.2, label=cen)
        if chave == "p_conexo":
            ax.fill_between(reg["d"] / 1000.0, y - reg["ic"], y + reg["ic"],
                            color=CORES[cen], alpha=0.20, lw=0)
        ax.axvline(reg["alcance_det"] / 1000.0, color=CORES[cen],
                   lw=1.1, ls="-.", alpha=0.55)

    txt = "Alcance de negação, primeira etapa\n" + "\n".join(
        f"{c}:  {num(r['alcance_det']/1000.0, 2)} km" for c, r in dados.items())
    ax.text(0.015, 0.06, txt, transform=ax.transAxes, fontsize=9, va="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.7", alpha=0.92))

    ax.axhline(0.5, color="0.6", lw=0.9, ls=":")
    ax.set_xlabel(f"Distância do {SWARM} ao interferidor (km)")
    ax.set_ylabel(rotulo_y)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=9, loc="upper left" if chave == "p_conexo" else "upper right")
    ax.invert_xaxis()
    # a seta de sentido vai para o canto livre: acima, se a curva desce;
    # abaixo, se a curva sobe
    y_seta, va_seta = (0.95, "top") if chave == "p_conexo" else (0.03, "bottom")
    ax.annotate("Sentido da aproximação  →", xy=(0.985, y_seta),
                xycoords="axes fraction", ha="right", va=va_seta, fontsize=9,
                color="0.4", style="italic")
    virgula_nos_eixos(ax)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


def figura_convergencia(curvas, caminho):
    """Estabilização da estimativa com o número de rodadas."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for rotulo, (curva, cor) in curvas.items():
        n = np.arange(1, len(curva) + 1)
        ax.plot(n, curva, color=cor, lw=1.4, label=rotulo)
        ax.axhline(curva[-1], color=cor, lw=0.9, ls=":", alpha=0.6)
    ax.axvline(10000, color="0.45", lw=1.2, ls="--")
    ax.annotate("10.000 rodadas", xy=(10000, 0.02), xytext=(12000, 0.06),
                fontsize=9, color="0.35")
    ax.set_xscale("log")
    ax.set_xlabel("Número de rodadas acumuladas")
    ax.set_ylabel(f"Estimativa de P({SWARM} conexo)")
    ax.grid(alpha=0.25, lw=0.6, which="both")
    ax.legend(fontsize=9)
    virgula_nos_eixos(ax, "y")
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
    print("VARIÁVEIS ALEATÓRIAS DA ETAPA 2")
    print(f"  erro de manutenção de posição : sigma = {u.SIGMA_POSICAO:.1f} m "
          f"(máximo ~{3*u.SIGMA_POSICAO:.0f} m em 3 sigma)")
    print(f"      âncora: Hervagault §5.7 — erro máximo medido de 3 m em campo")
    print(f"  perturbação de proa           : sigma = {u.SIGMA_PROA:.0f} graus")
    print(f"  variabilidade de propagação   : sigma = {u.SIGMA_PROPAGACAO:.1f} dB "
          f"(valor de engenharia, sem fonte)")
    print(f"  estado do mar considerado     : até Beaufort {u.ESTADO_MAR_BEAUFORT}")
    print(f"  rodadas por ponto             : {N_RODADAS}")
    print(f"  semente                       : {SEMENTE} (reprodutível)")
    print()

    if not u.verifica_hervagault():
        print("\nATENÇÃO: a verificação do modelo falhou. Interrompendo.")
        return
    print()

    linhas = ["cenario;espacamento_m;d_km;P_conexo;IC95;P_isolado;arestas_medias"]
    relatorio = []

    for esp in ESPACAMENTOS:
        dados = {}
        for cen in CENARIOS_RODAR:
            nulo = u.primeiro_nulo(u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["h_usv"],
                                   u.CENARIOS[cen]["freq"])
            if esp > nulo:
                relatorio.append(f"{cen} / {esp:.0f} m : IGNORADO — acima do "
                                 f"primeiro nulo ({nulo:.0f} m)")
                continue
            print(f"  rodando {cen} / {esp:.0f} m ...", flush=True)
            reg = varrer_monte_carlo(cen, esp)
            dados[cen] = reg
            for k in range(len(reg["d"])):
                linhas.append(f"{cen};{esp:.0f};{reg['d'][k]/1000:.3f};"
                              f"{reg['p_conexo'][k]:.4f};{reg['ic'][k]:.4f};"
                              f"{reg['p_isolado'][k]:.4f};{reg['arestas'][k]:.3f}")

            # Distâncias notáveis da curva de probabilidade
            def cruza(p_alvo):
                return distancia_de_probabilidade(reg, p_alvo)

            d90, d50, d10 = cruza(0.90), cruza(0.50), cruza(0.10)
            hz_km = u.horizonte_radio(u.INTERFERIDORES[INTERFERIDOR]["h_jam"],
                                      u.CENARIOS[cen]["h_usv"]) / 1000.0
            truncado = (reg["p_conexo"][0] < 0.95)
            def fmt(v):
                return f"{v:.2f} km" if v is not None else "não atingido"
            txt = (f"\n{cen} / espaçamento {esp:.0f} m\n"
                   f"  alcance de negação (Etapa 1) ....... "
                   f"{reg['alcance_det']/1000:.2f} km\n"
                   f"  P(conexo) = 0,90 em ............... {fmt(d90)}\n"
                   f"  P(conexo) = 0,50 em ............... {fmt(d50)}\n"
                   f"  P(conexo) = 0,10 em ............... {fmt(d10)}")
            if d90 is not None and d10 is not None:
                txt += f"\n  largura da transição (0,90 a 0,10)  {(d90-d10):.2f} km"
            if truncado:
                txt += (f"\n  ATENÇÃO: a transição é truncada pelo horizonte de "
                        f"rádio ({hz_km:.1f} km).\n"
                        f"           Além dele não há visada e a negação é "
                        f"impossível por geometria.")
            relatorio.append(txt)

        if dados:
            figura_probabilidade(
                esp, dados, "p_conexo",
                "Probabilidade de o swarm permanecer coordenado",
                f"P({SWARM} conexo)",
                os.path.join(DIR_SAIDA, f"fig_c_conexo_{esp:.0f}m.png"))
            figura_probabilidade(
                esp, dados, "p_isolado",
                "Probabilidade de isolamento total do swarm",
                "P(todos os USVs isolados)",
                os.path.join(DIR_SAIDA, f"fig_c_negacao_{esp:.0f}m.png"))
            print(f"    figuras gravadas para {esp:.0f} m")

    # Convergência, avaliada na distância de meia-probabilidade do caso central
    print("\n  analisando convergência ...", flush=True)
    # Avaliada em EL-3, nos três espaçamentos, na distância em que a
    # probabilidade fica próxima de 0,5 — condição de maior variância e,
    # portanto, de convergência mais lenta.
    curvas = {}
    cores_conv = ["#1f3864", "#b5451f", "#2e7d32"]
    for cor, esp in zip(cores_conv, ESPACAMENTOS):
        # Avaliada na distância de meia-probabilidade, condição de máxima
        # variância e, portanto, de convergência mais lenta.
        d_aval = distancia_meia_probabilidade("EL-3", esp)
        curva, marcos = analise_convergencia("EL-3", esp, d_aval)
        curvas[f"EL-3, espaçamento de {esp:.0f} m, a {num(d_aval/1000, 2)} km (P ≈ 0,5)"] = (curva, cor)
        relatorio.append(f"\nConvergência — EL-3, espaçamento {esp:.0f} m, "
                         f"d = {d_aval/1000:.2f} km")
        for k, p, ic in marcos:
            relatorio.append(f"  {k:>6} rodadas : P = {p:.4f}  ±{ic:.4f}")
    figura_convergencia(curvas, os.path.join(DIR_SAIDA, "fig_c_convergencia.png"))

    # ---- Escada de critérios de negação ----
    print("\n  levantando a escada de critérios de negação ...", flush=True)
    esc = escada_criterios(CENARIO_SENSIB, ESPACAMENTO_SENSIB)
    figura_escada(esc, CENARIO_SENSIB, ESPACAMENTO_SENSIB,
                  os.path.join(DIR_SAIDA, "fig_c_escada_criterios.png"))
    relatorio.append("\n" + "=" * 74)
    relatorio.append("ESCADA DE CRITÉRIOS DE NEGAÇÃO")
    relatorio.append(f"{CENARIO_SENSIB} · espaçamento {ESPACAMENTO_SENSIB:.0f} m · "
                     f"interferidor {INTERFERIDOR}")
    relatorio.append("")
    relatorio.append("Perder a conectividade NÃO equivale a silenciar o swarm. Um USV")
    relatorio.append("destacado, com os outros três ainda coordenados, continua sendo")
    relatorio.append("ameaça para quem emprega o interferidor. Grada-se, por isso, a")
    relatorio.append("negação pelo tamanho do maior grupo mutuamente alcançável.")
    relatorio.append("")
    relatorio.append("Distância (km) em que a estrutura AINDA sobrevive com a")
    relatorio.append("probabilidade indicada:")
    relatorio.append("")
    relatorio.append(f"  {'estrutura remanescente':<34} {'P=0,50':>8} {'P=0,10':>8} "
                     f"{'P=0,01':>8}")
    for k, rot in ESTRUTURAS:
        v = [_cruza(esc["d"], esc[f"p_{k}"], a) for a in (0.50, 0.10, 0.01)]
        f_ = lambda x: f"{x:8.2f}" if x is not None else "      --"
        relatorio.append(f"  {rot:<34} {f_(v[0])} {f_(v[1])} {f_(v[2])}")
    relatorio.append("")
    relatorio.append(f"  {'silêncio completo, com probabilidade':<34} "
                     f"{'P=0,50':>8} {'P=0,90':>8} {'P=0,99':>8}")
    v = [_cruza(esc["d"], esc["p_silencio"], a) for a in (0.50, 0.90, 0.99)]
    f_ = lambda x: f"{x:8.2f}" if x is not None else "      --"
    relatorio.append(f"  {'todos os USVs isolados':<34} {f_(v[0])} {f_(v[1])} "
                     f"{f_(v[2])}")
    relatorio.append("")
    relatorio.append("  LEITURA. O trabalho não pode oferecer um número único de")
    relatorio.append("  alcance de negação sem declarar a qual critério ele responde:")
    relatorio.append("  as distâncias diferem em vários quilômetros. Adota-se a perda")
    relatorio.append("  de conectividade como critério principal, por ser o da fonte")
    relatorio.append("  (posto da matriz de incidência igual a n−1) e por ser o que")
    relatorio.append("  define swarm. Registra-se, porém, que nessa distância ainda")
    relatorio.append("  sobrevive trio coordenado em parcela apreciável dos casos, e")
    relatorio.append("  que o silêncio completo exige aproximação bem maior.")
    for k, rot in ESTRUTURAS:
        for a in (0.50, 0.10, 0.01):
            val = _cruza(esc["d"], esc[f"p_{k}"], a)
            linhas.append(f"escada;{CENARIO_SENSIB};{ESPACAMENTO_SENSIB:.0f};"
                          f"maior>={k};P={a:.2f};"
                          f"{val if val is not None else float('nan')}")

    # ---- Sensibilidade à variabilidade de propagação ----
    print("\n  analisando sensibilidade à variabilidade de propagação ...", flush=True)
    sens = analise_sensibilidade()
    figura_sensibilidade(sens, CENARIO_SENSIB, ESPACAMENTO_SENSIB,
                         os.path.join(DIR_SAIDA, "fig_c_sensibilidade_sigma.png"))
    relatorio.append("\n" + "=" * 74)
    relatorio.append("SENSIBILIDADE À VARIABILIDADE DE PROPAGAÇÃO")
    relatorio.append(f"{CENARIO_SENSIB} · espaçamento {ESPACAMENTO_SENSIB:.0f} m · "
                     f"interferidor {INTERFERIDOR}")
    relatorio.append("A variabilidade é o único parâmetro influente sem fonte documental e o de")
    relatorio.append("maior influência. O caso sigma = 0 reproduz a Etapa 1.")
    relatorio.append(f"Malha de {N_PONTOS_SENSIB} pontos, {N_RODADAS_SENSIB} rodadas por ponto;")
    relatorio.append("cruzamentos obtidos por interpolação linear entre pontos vizinhos.")
    relatorio.append("")
    relatorio.append(f"  {'sigma':>7} | {'P=0,90':>9} {'P=0,50':>9} {'P=0,10':>9} | "
                     f"{'transição':>10}")
    for sg, reg in sorted(sens.items()):
        a, b_, c = (distancia_de_probabilidade(reg, p) for p in (0.90, 0.50, 0.10))
        f_ = lambda v: f"{v:8.2f} " if v is not None else "      -- "
        larg = f"{(a-c):9.2f} " if (a is not None and c is not None) else "      -- "
        marca = "  (adotado)" if sg == u.SIGMA_PROPAGACAO else ""
        relatorio.append(f"  {sg:5.0f} dB | {f_(a)}{f_(b_)}{f_(c)}| {larg}{marca}")
    relatorio.append("")
    relatorio.append("  Distâncias em km. A largura da transição é a diferença entre")
    relatorio.append("  os pontos de 0,90 e 0,10, e mede o quanto a incerteza espalha")
    relatorio.append("  a degradação ao longo da aproximação.")
    relatorio.append("  '--' indica que a curva não atinge o valor dentro do horizonte")
    relatorio.append("  de rádio, isto é, a negação já não é certa em distância alguma.")
    relatorio.append("")
    relatorio.append("  LEITURA. O ponto de P = 0,10 — a distância a partir da qual a")
    relatorio.append("  negação é praticamente certa — é POUCO sensível: varia menos de")
    relatorio.append("  5 % entre 0 e 3 dB. Já o ponto de P = 0,90 quase dobra na mesma")
    relatorio.append("  faixa. A variabilidade, portanto, não desloca o limiar duro da")
    relatorio.append("  negação; ela antecipa o INÍCIO da degradação e alarga a zona de")
    relatorio.append("  incerteza. Sob sigma exagerado (8 dB) até o ponto de 0,10 se move")
    relatorio.append("  de forma perceptível, de modo que a conclusão é de robustez na")
    relatorio.append("  faixa plausível, e não de independência em relação ao parâmetro.")

    with open(os.path.join(DIR_SAIDA, "tabela_c.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    with open(os.path.join(DIR_SAIDA, "relatorio_c.txt"), "w", encoding="utf-8") as f:
        f.write("ETAPA 2 — SIMULAÇÃO DE MONTE CARLO (estática)\n")
        f.write("=" * 78 + "\n")
        f.write("\n".join(relatorio) + "\n")

    print("\n" + "=" * 78)
    print("RELATÓRIO")
    print("=" * 78)
    print("\n".join(relatorio))
    print(f"\nArquivos gravados em ./{DIR_SAIDA}/")



# =============================================================================
# ANÁLISE DE SENSIBILIDADE À VARIABILIDADE DE PROPAGAÇÃO
#
# A variabilidade de propagação é o parâmetro de maior influência sobre o
# resultado e o único influente sem fonte documental. Em vez de fixar
# um valor e apresentá-lo como certo, varre-se a faixa plausível e mostra-se
# explicitamente quanto a conclusão depende da hipótese.
#
# O caso sigma = 0 reproduz a Etapa 1 determinística, servindo de referência.
# =============================================================================
# A faixa vai além dos 3 dB adotados de propósito: 5 e 8 dB são valores
# deliberadamente exagerados, incluídos para verificar até onde a conclusão
# resiste. Não são hipóteses de trabalho.
SIGMAS_SENSIBILIDADE = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]   # dB
CENARIO_SENSIB     = "EL-3"
ESPACAMENTO_SENSIB = 200.0                       # m
N_PONTOS_SENSIB    = N_PONTOS    # mesma malha e mesmas rodadas da curva
N_RODADAS_SENSIB   = N_RODADAS   # principal: o caso de 3 dB é a mesma curva


def analise_sensibilidade(cenario=CENARIO_SENSIB, espacamento=ESPACAMENTO_SENSIB,
                          sigmas=SIGMAS_SENSIBILIDADE):
    """Roda a varredura completa para cada valor de sigma e devolve os resultados."""
    saida = {}
    for sg in sigmas:
        saida[sg] = varrer_monte_carlo(cenario, espacamento, sigma_prop=sg,
                                       n_rodadas=N_RODADAS_SENSIB,
                                       n_pontos=N_PONTOS_SENSIB)
    return saida


def distancia_de_probabilidade(reg, alvo):
    """
    Distância (km) em que P(swarm conexo) cruza o valor alvo, por interpolação
    linear entre os dois pontos vizinhos da malha. Devolve None se a curva não
    atravessa o alvo dentro da faixa varrida.

    A varredura é gravada do mais longe para o mais perto; aqui ela é
    reordenada em distância crescente, sentido em que P é monotônica.
    """
    return _cruza(reg["d"], reg["p_conexo"], alvo)


# =============================================================================
# ESCADA DE CRITÉRIOS DE NEGAÇÃO
#
# Perder a conectividade não equivale a silenciar o swarm. Entre o grafo
# íntegro e o silêncio completo há estados intermediários de interesse
# operativo: uma unidade destacada com as outras três ainda coordenadas
# continua sendo ameaça para quem emprega o interferidor.
#
# Grada-se a negação pelo TAMANHO DA MAIOR COMPONENTE do grafo:
#   4 — swarm íntegro
#   3 — um USV destacado, trio remanescente ainda coordenado
#   2 — apenas uma dupla sobrevivente
#   1 — silêncio completo, todos isolados
#
# Cada critério produz uma distância própria, e a diferença entre elas é
# grande o bastante para que o trabalho não possa oferecer um número único
# sem dizer a qual critério ele corresponde.
# =============================================================================
ESTRUTURAS = [(4, "swarm íntegro (quatro juntos)"),
              (3, "algum trio (três ou mais juntos)"),
              (2, "alguma dupla (dois ou mais juntos)")]
N_PONTOS_ESCADA  = N_PONTOS     # patamares: a mesma curva da análise
N_RODADAS_ESCADA = N_RODADAS    # principal, lida em outros níveis


def escada_criterios(cenario, espacamento, interferidor=INTERFERIDOR,
                     n_rodadas=N_RODADAS_ESCADA, n_pontos=N_PONTOS_ESCADA,
                     semente=SEMENTE):
    """
    Probabilidade de sobrevivência de cada estrutura, contra a distância.

    Devolve dict com 'd' e, para cada k de ESTRUTURAS, 'p_k' = probabilidade
    de o maior grupo mutuamente alcançável ter ao menos k unidades.
    """
    # É a mesma curva da análise principal, lida em outros níveis: os valores
    # do patamar íntegro coincidem com os de P(conexo).
    reg = varrer_monte_carlo(cenario, espacamento, interferidor,
                             n_rodadas=n_rodadas, n_pontos=n_pontos,
                             semente=semente)
    return {"d": reg["d"], "horizonte": reg["horizonte"],
            "alcance_det": reg["alcance_det"], "arestas": reg["arestas"],
            "p_4": reg["p_4"], "p_3": reg["p_3"], "p_2": reg["p_2"],
            "p_silencio": reg["p_silencio"]}


def _cruza(d, p, alvo):
    """
    Distância (km) em que a curva p atravessa o alvo, por interpolação linear
    entre os dois pontos vizinhos da malha. Regra ÚNICA para todas as curvas
    do trabalho: percorre a malha a partir do ponto mais próximo do
    interferidor e toma o primeiro cruzamento. Devolve None se não houver.
    """
    d = np.asarray(d)[::-1] / 1000.0
    p = np.asarray(p)[::-1]
    for i in range(1, len(d)):
        if (p[i - 1] - alvo) * (p[i] - alvo) <= 0 and p[i] != p[i - 1]:
            return float(d[i - 1] + (alvo - p[i - 1]) * (d[i] - d[i - 1])
                         / (p[i] - p[i - 1]))
    return None


def figura_escada(reg, cenario, espacamento, caminho):
    """As três curvas de estrutura, mais o silêncio completo."""
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    cores = {4: "#1f3864", 3: "#b5451f", 2: "#7a8fa6"}
    for k, rot in ESTRUTURAS:
        ax.plot(reg["d"] / 1000.0, reg[f"p_{k}"], lw=2.3, color=cores[k],
                label="Sobrevive " + rot.replace("swarm", SWARM))
    ax.plot(reg["d"] / 1000.0, reg["p_silencio"], lw=1.8, ls="--",
            color="#111111", label="Silêncio completo (todos isolados)")

    alc = reg["alcance_det"] / 1000.0
    # a linha do alcance da primeira etapa entra na legenda, fora das curvas
    ax.axvline(alc, color="0.45", lw=1.2, ls="-.",
               label=f"Alcance de negação, primeira etapa ({num(alc, 2)} km)")
    for y in (0.10, 0.50, 0.90):
        ax.axhline(y, color="0.75", lw=0.7, ls=":")

    ax.set_xlabel(f"Distância do {SWARM} ao interferidor (km); "
                  "a aproximação se dá da esquerda para a direita")
    ax.set_ylabel("Probabilidade")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2, framealpha=0.95)
    ax.invert_xaxis()
    virgula_nos_eixos(ax)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


def figura_sensibilidade(dados, cenario, espacamento, caminho):
    """Curvas de P(conexo) para os diferentes valores de variabilidade."""
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    tons = ["#111111", "#2e5f8a", "#5b86ab", "#b5451f", "#d69a6a", "#c9c0b0"]
    for (sg, reg), cor in zip(sorted(dados.items()), tons):
        rot = f"σ = {sg:.0f} dB"
        if sg == 0:
            rot += "   (reproduz a primeira etapa)"
        elif sg == u.SIGMA_PROPAGACAO:
            rot += "   (adotado)"
        elif sg > u.SIGMA_PROPAGACAO:
            rot += "   (exagero deliberado)"
        larg = 2.6 if sg == u.SIGMA_PROPAGACAO else 1.9
        est = "--" if sg > u.SIGMA_PROPAGACAO else "-"
        ax.plot(reg["d"] / 1000.0, reg["p_conexo"], lw=larg, ls=est,
                color=cor, label=rot)
    alc = list(dados.values())[0]["alcance_det"] / 1000.0
    ax.axvline(alc, color="0.45", lw=1.2, ls="-.")
    ax.text(alc - 0.25, 0.60, f"Alcance de negação,\nprimeira etapa: {num(alc, 2)} km",
            ha="left", va="top", fontsize=9, color="0.3",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none",
                      alpha=0.9))
    ax.axhline(0.5, color="0.6", lw=0.9, ls=":")
    ax.set_xlabel(f"Distância do {SWARM} ao interferidor (km)")
    ax.set_ylabel(f"P({SWARM} conexo)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=9, loc="lower left")
    ax.invert_xaxis()
    ax.annotate("Sentido da aproximação  →", xy=(0.985, 0.95),
                xycoords="axes fraction", ha="right", va="top", fontsize=9,
                color="0.4", style="italic")
    virgula_nos_eixos(ax)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
