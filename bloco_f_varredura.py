# -*- coding: utf-8 -*-
"""
bloco_f_varredura.py — Verificação da penalidade de varredura em frequência

MOTIVO DESTE BLOCO. A penalidade de -3,5 dB atribuída à varredura é o
parâmetro de maior peso obtido por derivação própria deste trabalho, e não por
extração de fonte. Ela amplia o alcance de negação por um fator de cerca de
cinco a seis em relação à emissão contínua: se estiver errada, todos os
resultados das Etapas 1 e 2 se deslocam. Este bloco a reconstrói no domínio do tempo, a partir da
geometria de sobreposição espectral, e confronta o resultado com o valor
adotado.

O QUE ESTE BLOCO VERIFICA, E O QUE NÃO VERIFICA.
  VERIFICA  : a contabilidade tempo-frequência. Dado o período de varredura, a
              banda instantânea e a banda varrida, quanto tempo a emissão
              permanece sobreposta ao canal do enlace, qual a fração de potência
              que efetivamente cai dentro dele, e se isso cobre a extensão
              exigida em tempos de bit.
  VERIFICA  : o efeito da fase aleatória entre o ciclo de varredura e a fronteira
              do quadro — idealização que a derivação analítica supõe resolvida
              ao admitir a janela centrada na passagem.
  NÃO VERIFICA : a eficácia física. Que dois tempos de bit corrompidos invalidem
              o quadro repousa na hipótese de ausência de correção antecipada de
              erros (Hervagault, Tab. 4.5 e 4.6). Nenhuma simulação deste
              trabalho alcança essa hipótese; ela permanece declarada como
              ressalva.
  NÃO VERIFICA : a legitimidade de converter presença intermitente em penalidade
              equivalente de potência contínua. É equivalência de modelagem.

MODELO. A varredura é contínua e linear: o centro de emissão percorre a banda
varrida em rampa, com período T, e recomeça. Interferidor e enlace são tratados
como retângulos espectrais. A fração de potência do interferidor que cai dentro
do canal do enlace é a razão entre a largura de sobreposição dos dois retângulos
e a banda instantânea do interferidor. Durante a passagem essa fração cresce de
zero até o máximo e decresce a zero, descrevendo um triângulo no tempo.

Saídas, gravadas em ./resultados/ :
  - fig_f_passagem.png        : fração de potência sobreposta ao longo de um
                                quadro, com a grade de bits e o limiar
  - fig_f_periodo.png         : penalidade e cobertura em função do período T
  - fig_f_banda_instantanea.png : penalidade em função da banda instantânea
  - tabela_f.csv              : varredura paramétrica de T e da banda
  - relatorio_f.txt           : síntese e confronto com o valor adotado

Execução:  python3 bloco_f_varredura.py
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
N_QUADROS   = 200000      # quadros sorteados na análise de fase aleatória
SEMENTE     = 20260902    # semente fixa, para reprodutibilidade
N_AMOSTRAS  = 200000      # resolução temporal da varredura de um quadro

# Faixas das varreduras paramétricas
PERIODOS    = [40e-3, 50e-3, 60e-3, 70e-3, 75e-3, 80e-3, 83.0e-3]
BANDAS_INST = [50e3, 100e3, 200e3, 400e3, 1e6, 5e6]

DIR_SAIDA = "resultados"

# Grandezas derivadas dos parâmetros já fechados na biblioteca
T_BIT    = 1.0 / u.TAXA_BITS                     # 416,7 us
T_QUADRO = u.QUADRO_BYTES * 8.0 / u.TAXA_BITS    # 83,33 ms
COBERTURA_EXIGIDA = u.BITS_COBERTOS * T_BIT      # 833,3 us


# =============================================================================
# GEOMETRIA ESPECTRAL
# =============================================================================
def fracao_sobreposta(desvio_hz, b_inst, b_enlace=u.B_SINAL):
    """
    Fração da potência do interferidor que cai dentro do canal do enlace,
    para um desvio entre os centros das duas bandas.

    Dois retângulos espectrais de larguras b_inst e b_enlace, com centros
    separados de |desvio|, sobrepõem-se numa largura

        L = min( (b_inst + b_enlace)/2 - |desvio| , min(b_inst, b_enlace) )

    limitada inferiormente a zero. A potência do interferidor é uniforme sobre
    b_inst, de modo que a fração aproveitada é L / b_inst.

    Observe-se que a fração NÃO pode exceder min(1, b_enlace/b_inst): banda
    instantânea mais larga que o canal desperdiça potência mesmo em sintonia
    perfeita. É esse teto que penaliza as bandas largas.
    """
    d = np.abs(desvio_hz)
    largura = np.minimum((b_inst + b_enlace) / 2.0 - d, min(b_inst, b_enlace))
    return np.clip(largura, 0.0, None) / b_inst


def desvio_maximo(b_inst, b_enlace=u.B_SINAL):
    """Desvio de frequência além do qual não há sobreposição alguma."""
    return (b_inst + b_enlace) / 2.0


def tempo_interacao(b_inst, periodo, b_varrida=u.B_VARRIDA, b_enlace=u.B_SINAL):
    """
    Extensão temporal da passagem: intervalo em que existe alguma sobreposição.

    O centro percorre b_varrida em tempo periodo, logo a velocidade de varredura
    é b_varrida/periodo. A passagem dura o tempo de percorrer duas vezes o
    desvio máximo.
    """
    return 2.0 * desvio_maximo(b_inst, b_enlace) / (b_varrida / periodo)


def fracao_no_instante(t_rel, b_inst, periodo, b_varrida=u.B_VARRIDA,
                       b_enlace=u.B_SINAL):
    """
    Fração sobreposta em função do tempo medido a partir do centro da passagem.
    """
    desvio = (b_varrida / periodo) * t_rel
    return fracao_sobreposta(desvio, b_inst, b_enlace)


def penalidade_analitica(b_inst=u.B_INSTANTANEA, periodo=u.T_VARREDURA,
                         cobertura=COBERTURA_EXIGIDA, b_varrida=u.B_VARRIDA,
                         b_enlace=u.B_SINAL):
    """
    Reproduz a derivação que produziu o valor adotado.

    Exige-se que a interferência permaneça acima do limiar durante a cobertura
    pedida. Admitindo a janela CENTRADA na passagem — que é a hipótese da
    derivação analítica —, o instante crítico é a sua borda, a meia cobertura do
    centro. A fração ali disponível é a que define a penalidade: se o
    interferidor for dimensionado para essa fração, o critério é atendido em
    toda a extensão exigida.

    Devolve (penalidade em dB, fração na borda).
    """
    frac = float(fracao_no_instante(cobertura / 2.0, b_inst, periodo,
                                    b_varrida, b_enlace))
    if frac <= 0.0:
        return float("-inf"), 0.0
    return 10.0 * np.log10(frac), frac


def penalidade_barragem(b_varrida=u.B_VARRIDA, b_enlace=u.B_SINAL):
    """Penalidade da emissão contínua sobre a banda inteira, para confronto."""
    return 10.0 * np.log10(b_enlace / b_varrida)


# =============================================================================
# ANÁLISE DE FASE ALEATÓRIA
# =============================================================================
def bits_corrompidos_por_quadro(rng, b_inst=u.B_INSTANTANEA,
                                periodo=u.T_VARREDURA, n=N_QUADROS,
                                limiar_fracao=None):
    """
    Relaxa a idealização central da derivação analítica.

    A derivação admite a janela de cobertura CENTRADA na passagem da varredura.
    Na prática, o interferidor não conhece o instante em que o quadro começa: a
    fase entre o ciclo de varredura e a fronteira do quadro é arbitrária. Aqui
    ela é sorteada uniformemente, e conta-se quantos bits INTEIROS do quadro
    ficam integralmente acima do limiar.

    Um bit só se considera corrompido se o intervalo inteiro que o define
    estiver acima do limiar — critério deliberadamente severo, coerente com a
    exigência de dois tempos de bit adotada no dimensionamento.

    Devolve (bits_por_quadro, passagens_por_quadro), arrays de tamanho n.
    """
    if limiar_fracao is None:
        _, limiar_fracao = penalidade_analitica(b_inst, periodo)

    # Meia-largura temporal da janela acima do limiar, resolvida da geometria
    meia_janela = _meia_janela_acima(limiar_fracao, b_inst, periodo)
    if meia_janela <= 0.0:
        return np.zeros(n, dtype=np.int16), np.zeros(n, dtype=np.int16)

    fase = rng.uniform(0.0, periodo, size=n)   # instante da 1ª passagem no quadro
    n_bits = int(np.floor(T_QUADRO / T_BIT))
    inicio_bit = np.arange(n_bits) * T_BIT
    fim_bit = inicio_bit + T_BIT

    bits = np.zeros(n, dtype=np.int16)
    passagens = np.zeros(n, dtype=np.int16)

    # Passagens dentro do quadro: fase, fase + T, fase + 2T, ...
    k_max = int(np.ceil(T_QUADRO / periodo)) + 1
    for k in range(k_max):
        centro = fase + k * periodo                       # (n,)
        dentro = centro < T_QUADRO
        passagens += dentro.astype(np.int16)
        # Bit inteiro contido na janela [centro - meia, centro + meia]
        ini = centro[:, None] - meia_janela
        fim = centro[:, None] + meia_janela
        coberto = (inicio_bit[None, :] >= ini) & (fim_bit[None, :] <= fim)
        bits += (coberto & dentro[:, None]).sum(axis=1).astype(np.int16)

    return bits, passagens


def _meia_janela_acima(limiar_fracao, b_inst, periodo, b_varrida=u.B_VARRIDA,
                       b_enlace=u.B_SINAL):
    """
    Metade da extensão temporal em que a fração sobreposta supera o limiar.

    Inverte a geometria: a fração vale limiar quando a largura de sobreposição
    vale limiar*b_inst, isto é, quando o desvio de frequência vale
    (b_inst + b_enlace)/2 - limiar*b_inst. Convertido em tempo pela velocidade
    de varredura.
    """
    desvio = desvio_maximo(b_inst, b_enlace) - limiar_fracao * b_inst
    if desvio <= 0.0:
        return 0.0
    return desvio / (b_varrida / periodo)


# =============================================================================
# FIGURAS
# =============================================================================
def figura_passagem(caminho):
    """Fração sobreposta ao longo de um quadro, com a grade de bits."""
    pen, frac_lim = penalidade_analitica()
    meia = _meia_janela_acima(frac_lim, u.B_INSTANTANEA, u.T_VARREDURA)
    t = np.linspace(0.0, T_QUADRO, N_AMOSTRAS)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 6.6),
                                   gridspec_kw={"height_ratios": [2, 3]})

    # ---- painel de cima: o quadro inteiro ----
    fase = 0.32 * u.T_VARREDURA
    y = np.zeros_like(t)
    k = 0
    while fase + k * u.T_VARREDURA < T_QUADRO:
        y = np.maximum(y, fracao_no_instante(t - (fase + k * u.T_VARREDURA),
                                             u.B_INSTANTANEA, u.T_VARREDURA))
        k += 1
    ax1.plot(t * 1e3, y, lw=1.6, color="#b5451f")
    ax1.axhline(frac_lim, color="#1f3864", lw=1.1, ls="--")
    ax1.text(T_QUADRO * 1e3 * 0.99, frac_lim + 0.04,
             f"Limiar de potência ({num(pen, 2)} dB)", ha="right", fontsize=8.5,
             color="#1f3864")
    ax1.set_xlim(0, T_QUADRO * 1e3)
    ax1.set_ylim(0, 1.12)
    ax1.set_xlabel("Tempo dentro do quadro de comando (ms)")
    ax1.set_ylabel("Fração de potência\nsobreposta ao enlace")
    ax1.grid(alpha=0.25, lw=0.6)
    for kk in range(k):
        c = (fase + kk * u.T_VARREDURA) * 1e3
        if c < T_QUADRO * 1e3:
            ax1.annotate(f"Passagem {kk+1}", xy=(c, 1.0), xytext=(c, 1.06),
                         ha="center", fontsize=8, color="0.35")

    # ---- painel de baixo: ampliação de uma passagem ----
    janela = 1.15 * tempo_interacao(u.B_INSTANTANEA, u.T_VARREDURA) / 2.0
    tr = np.linspace(-janela, janela, 4000)
    fr = fracao_no_instante(tr, u.B_INSTANTANEA, u.T_VARREDURA)
    ax2.plot(tr * 1e6, fr, lw=2.2, color="#b5451f", label="Fração sobreposta")
    ax2.axhline(frac_lim, color="#1f3864", lw=1.2, ls="--")
    ax2.fill_between(tr * 1e6, 0, fr, where=(fr >= frac_lim),
                     color="#b5451f", alpha=0.16)
    ax2.axvspan(-meia * 1e6, meia * 1e6, color="#1f3864", alpha=0.07)
    ax2.annotate("", xy=(-meia * 1e6, 1.04), xytext=(meia * 1e6, 1.04),
                 arrowprops=dict(arrowstyle="<->", color="#1f3864", lw=1.2))
    ax2.text(0, 1.07, f"Acima do limiar: {2*meia*1e6:.0f} µs "
                      f"= {num(2*meia/T_BIT, 2)} tempos de bit",
             ha="center", fontsize=9, color="#1f3864")
    # grade de bits
    n_b = int(np.ceil(janela / T_BIT)) + 1
    for i in range(-n_b, n_b + 1):
        ax2.axvline(i * T_BIT * 1e6, color="0.55", lw=0.7, ls=":")
    ax2.text(-0.97 * janela * 1e6, 1.02, "Fronteiras de bit\n(417 µs)", fontsize=8,
             color="0.4", ha="left", va="top")
    ax2.set_xlim(-janela * 1e6, janela * 1e6)
    ax2.set_ylim(0, 1.16)
    ax2.set_xlabel("Tempo relativo ao centro da passagem (µs)")
    ax2.set_ylabel("Fração de potência\nsobreposta ao enlace")
    ax2.grid(alpha=0.25, lw=0.6)
    virgula_nos_eixos(ax1)
    virgula_nos_eixos(ax2)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


def figura_periodo(dados, caminho):
    """Penalidade e cobertura em função do período de varredura."""
    per = np.array([d["T"] for d in dados]) * 1e3
    pen = np.array([d["pen"] for d in dados])
    cob = np.array([d["interacao_bits"] for d in dados])
    fin = np.isfinite(pen)          # períodos em que o critério é atendível

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(per[fin], pen[fin], "o-", lw=2.0, color="#b5451f",
            label="Penalidade (dB)")
    ax.axvline(u.T_VARREDURA * 1e3, color="0.45", lw=1.2, ls="-.")
    pen_adot = float(np.interp(u.T_VARREDURA * 1e3, per[fin], pen[fin]))
    ax.annotate(f"Adotado: {u.T_VARREDURA*1e3:.0f} ms ({num(pen_adot, 2)} dB)",
                xy=(u.T_VARREDURA * 1e3, pen_adot),
                xytext=(u.T_VARREDURA * 1e3 - 14, pen_adot + 0.28),
                fontsize=9, color="0.3",
                arrowprops=dict(arrowstyle="->", color="0.5", lw=1.0))
    ax.axvline(T_QUADRO * 1e3, color="#1f3864", lw=1.4, ls=":")
    ax.text(T_QUADRO * 1e3 - 1.0, pen[fin].min() + 1.2,
            f"Duração do quadro\n{num(T_QUADRO*1e3)} ms", ha="right", fontsize=8.5,
            color="#1f3864")
    ax.set_xlabel("Período de varredura, T (ms)")
    ax.set_ylabel("Penalidade (dB)")
    ax.grid(alpha=0.25, lw=0.6)

    ax2 = ax.twinx()
    ax2.plot(per, cob, "s--", lw=1.6, color="#1f3864", ms=5,
             label="Tempo de interação (tempos de bit)")
    ax2.set_ylabel("Tempo de interação (tempos de bit)")
    ax2.axhline(u.BITS_COBERTOS, color="#1f3864", lw=1.0, ls=":")
    ax2.text(per.min() + 13.0, u.BITS_COBERTOS + 0.08,
             "Cobertura exigida: 2 tempos de bit; abaixo disso, inviável a qualquer potência",
             fontsize=8, color="#1f3864")

    linhas = ax.get_lines()[:1] + ax2.get_lines()[:1]
    ax.legend(linhas, [l.get_label() for l in linhas], fontsize=9,
              loc="upper left")
    virgula_nos_eixos(ax)
    virgula_nos_eixos(ax2)
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


def figura_banda(dados, caminho):
    """Penalidade em função da banda instantânea."""
    b = np.array([d["b_inst"] for d in dados]) / 1e3
    pen = np.array([d["pen"] for d in dados])

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    cores = ["#b5451f" if abs(x - u.B_INSTANTANEA / 1e3) < 1e-6 else "#7a8fa6"
             for x in b]
    ax.bar(np.arange(len(b)), pen, color=cores, width=0.62)
    for i, (x, p) in enumerate(zip(b, pen)):
        ax.text(i, p - 0.45, num(p, 2), ha="center", fontsize=9,
                color="0.25")
    ax.set_xticks(np.arange(len(b)))
    ax.set_xticklabels([f"{x:.0f} kHz" if x < 1000 else f"{x/1000:.0f} MHz"
                        for x in b])
    ax.axhline(penalidade_barragem(), color="#1f3864", lw=1.3, ls="--")
    ax.text(len(b) - 0.6, penalidade_barragem() + 0.6,
            f"Emissão contínua sobre 20 MHz ({num(penalidade_barragem())} dB)",
            ha="right", fontsize=9, color="#1f3864")
    ax.set_ylabel("Penalidade (dB)")
    ax.set_xlabel("Banda instantânea do interferidor")
    ax.grid(alpha=0.25, lw=0.6, axis="y")
    virgula_nos_eixos(ax, "y")
    fig.tight_layout()
    fig.savefig(caminho, dpi=160)
    plt.close(fig)


# =============================================================================
# EXECUÇÃO
# =============================================================================
def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    rel, linhas = [], ["grandeza;parametro;valor;unidade"]

    # ---- 1. Escalas de tempo ----
    t_int = tempo_interacao(u.B_INSTANTANEA, u.T_VARREDURA)
    rel.append("ESCALAS DE TEMPO RECONSTRUÍDAS")
    rel.append(f"  duração do quadro        : {T_QUADRO*1e3:8.2f} ms   "
               f"({u.QUADRO_BYTES} bytes a {u.TAXA_BITS:.0f} bps)")
    rel.append(f"  período de varredura T   : {u.T_VARREDURA*1e3:8.2f} ms")
    rel.append(f"  varreduras por quadro    : {T_QUADRO/u.T_VARREDURA:8.2f}")
    rel.append(f"  tempo de interação       : {t_int*1e6:8.1f} µs   "
               f"({t_int/T_BIT:.2f} tempos de bit)")
    rel.append(f"  cobertura exigida        : {COBERTURA_EXIGIDA*1e6:8.1f} µs   "
               f"({u.BITS_COBERTOS} tempos de bit)")
    rel.append(f"  duração de um bit        : {T_BIT*1e6:8.1f} µs")
    for nome, val, un in [("duracao_quadro", T_QUADRO * 1e3, "ms"),
                          ("periodo_varredura", u.T_VARREDURA * 1e3, "ms"),
                          ("varreduras_por_quadro", T_QUADRO / u.T_VARREDURA, "-"),
                          ("tempo_interacao", t_int * 1e6, "us"),
                          ("cobertura_exigida", COBERTURA_EXIGIDA * 1e6, "us"),
                          ("duracao_bit", T_BIT * 1e6, "us")]:
        linhas.append(f"escalas de tempo;{nome};{val:.4f};{un}")

    # ---- 2. Confronto com o valor adotado ----
    pen, frac = penalidade_analitica()
    meia = _meia_janela_acima(frac, u.B_INSTANTANEA, u.T_VARREDURA)
    desvio = pen - u.PENALIDADE_VARREDURA
    rel.append("\n" + "=" * 74)
    rel.append("CONFRONTO COM O VALOR ADOTADO")
    rel.append(f"  penalidade reconstruída  : {pen:+8.3f} dB")
    rel.append(f"  penalidade adotada       : {u.PENALIDADE_VARREDURA:+8.3f} dB")
    rel.append(f"  desvio                   : {desvio:+8.3f} dB")
    rel.append(f"  fração sobreposta na borda da janela : {frac:.4f}")
    rel.append(f"  extensão acima do limiar : {2*meia*1e6:8.1f} µs   "
               f"({2*meia/T_BIT:.3f} tempos de bit)")
    rel.append(f"  penalidade da emissão contínua       : "
               f"{penalidade_barragem():+.2f} dB")
    rel.append(f"  ganho da varredura sobre a contínua  : "
               f"{pen - penalidade_barragem():+.2f} dB")
    veredito = ("CONFIRMA o valor adotado" if abs(desvio) <= 0.1
                else "DIVERGE do valor adotado — revisar")
    rel.append(f"  VEREDITO: {veredito}")
    for nome, val, un in [("penalidade_reconstruida", pen, "dB"),
                          ("penalidade_adotada", u.PENALIDADE_VARREDURA, "dB"),
                          ("desvio", desvio, "dB"),
                          ("fracao_borda", frac, "-"),
                          ("extensao_acima_limiar", 2 * meia * 1e6, "us"),
                          ("penalidade_barragem", penalidade_barragem(), "dB")]:
        linhas.append(f"confronto;{nome};{val:.4f};{un}")

    # ---- 3. Fase aleatória ----
    rng = np.random.default_rng(SEMENTE)
    bits, passagens = bits_corrompidos_por_quadro(rng)
    p_corrompido = float((bits >= 1).mean())
    rel.append("\n" + "=" * 74)
    rel.append("EFEITO DA FASE ALEATÓRIA ENTRE VARREDURA E QUADRO")
    rel.append("A derivação analítica admite a janela de cobertura CENTRADA na")
    rel.append("passagem. O interferidor, porém, não conhece o instante em que o")
    rel.append("quadro começa. Sorteando a fase uniformemente:")
    rel.append("")
    rel.append(f"  quadros sorteados                     : {N_QUADROS}")
    rel.append(f"  passagens por quadro (média)          : {passagens.mean():.3f}")
    for v in sorted(set(passagens.tolist())):
        rel.append(f"    com {v} passagem(ns) : "
                   f"{100.0*(passagens==v).mean():5.2f} %")
    rel.append(f"  bits inteiros corrompidos por quadro  : {bits.mean():.3f}")
    for v in sorted(set(bits.tolist())):
        rel.append(f"    com {v} bit(s) inteiro(s) : "
                   f"{100.0*(bits==v).mean():5.2f} %")
    rel.append(f"  P(ao menos um bit inteiro corrompido) : {p_corrompido:.4f}")
    rel.append("")
    if p_corrompido >= 0.999:
        rel.append("  A cobertura de dois tempos de bit cumpre o que dela se")
        rel.append("  esperava: qualquer que seja a fase, ao menos um bit inteiro")
        rel.append("  fica integralmente sob interferência.")
    else:
        rel.append("  ATENÇÃO: a garantia NÃO é integral. Em parte dos quadros a")
        rel.append("  passagem cai sobre a fronteira do quadro e nenhum bit inteiro")
        rel.append("  é coberto. O critério de negação, que a Etapa 2 aplica como")
        rel.append("  certeza, vale de fato com esta probabilidade.")
    linhas.append(f"fase aleatoria;p_quadro_corrompido;{p_corrompido:.6f};-")
    linhas.append(f"fase aleatoria;bits_por_quadro;{bits.mean():.6f};-")
    linhas.append(f"fase aleatoria;passagens_por_quadro;{passagens.mean():.6f};-")

    # ---- 4. Varredura do período ----
    dados_T = []
    for T in PERIODOS:
        p, f_ = penalidade_analitica(periodo=T)
        m = _meia_janela_acima(f_, u.B_INSTANTANEA, T)
        dados_T.append({"T": T, "pen": p,
                        "interacao_bits": tempo_interacao(u.B_INSTANTANEA, T) / T_BIT,
                        "varreduras": T_QUADRO / T,
                        "folga_ms": (T_QUADRO - T) * 1e3})
    rel.append("\n" + "=" * 74)
    rel.append("COMPROMISSO DO PERÍODO DE VARREDURA")
    rel.append(f"  {'T (ms)':>8} {'penalidade':>12} {'interação':>11} "
               f"{'varreduras':>11} {'folga (ms)':>11}")
    for d in dados_T:
        marca = "  <- adotado" if abs(d["T"] - u.T_VARREDURA) < 1e-9 else ""
        viavel = "" if d["interacao_bits"] >= u.BITS_COBERTOS else "  INVIÁVEL"
        rel.append(f"  {d['T']*1e3:8.1f} {d['pen']:+11.2f} dB "
                   f"{d['interacao_bits']:8.2f} bit {d['varreduras']:11.2f} "
                   f"{d['folga_ms']:11.1f}{marca}{viavel}")
        linhas.append(f"periodo;T_{d['T']*1e3:.0f}ms_penalidade;{d['pen']:.4f};dB")
    rel.append("")
    rel.append("  A cobertura exigida é sempre a mesma, por definição do critério;")
    rel.append("  o que varia é a POTÊNCIA necessária para sustentá-la. Períodos")
    rel.append("  longos varrem devagar, permanecem mais tempo sobre o canal e")
    rel.append("  exigem menos potência — mas encurtam a folga sobre a duração do")
    rel.append("  quadro, da qual depende a garantia de varrer todo quadro.")
    rel.append("  Abaixo de cerca de 42 ms o tempo de interação não alcança os dois")
    rel.append("  tempos de bit exigidos, e o critério torna-se INVIÁVEL a qualquer")
    rel.append("  potência. É o limite geométrico da permanência, aqui confirmado.")

    # ---- 5. Varredura da banda instantânea ----
    dados_B = []
    for B in BANDAS_INST:
        p, f_ = penalidade_analitica(b_inst=B)
        dados_B.append({"b_inst": B, "pen": p, "frac": f_,
                        "t_int": tempo_interacao(B, u.T_VARREDURA)})
    rel.append("\n" + "=" * 74)
    rel.append("ESCOLHA DA BANDA INSTANTÂNEA")
    rel.append(f"  {'banda':>10} {'penalidade':>12} {'interação':>12} "
               f"{'fração na borda':>16}")
    for d in dados_B:
        rot = (f"{d['b_inst']/1e3:.0f} kHz" if d["b_inst"] < 1e6
               else f"{d['b_inst']/1e6:.0f} MHz")
        marca = "  <- adotada" if abs(d["b_inst"] - u.B_INSTANTANEA) < 1e-9 else ""
        rel.append(f"  {rot:>10} {d['pen']:+11.2f} dB "
                   f"{d['t_int']*1e6:9.0f} µs {d['frac']:16.4f}{marca}")
        linhas.append(f"banda instantanea;B_{d['b_inst']/1e3:.0f}kHz_penalidade;"
                      f"{d['pen']:.4f};dB")
    rel.append("")
    rel.append("  Duas forças opostas. Alargar a banda instantânea prolonga a")
    rel.append("  passagem, mas dilui a potência: a fração aproveitada não pode")
    rel.append("  exceder a razão entre o canal e a banda instantânea. Estreitá-la")
    rel.append("  abaixo do canal concentra a potência, porém encurta a passagem")
    rel.append("  na mesma medida.")

    # Localização do ótimo, por varredura fina
    bb = np.linspace(50e3, 1.2e6, 4000)
    pp = np.array([penalidade_analitica(b_inst=x)[0] for x in bb])
    i_ot = int(np.nanargmax(pp))
    p200 = penalidade_analitica(b_inst=200e3)[0]
    p200_1bit, p400_1bit = (penalidade_analitica(b_inst=b, cobertura=T_BIT)[0]
                            for b in (200e3, 400e3))
    rel.append("")
    rel.append("  ACHADO QUE CONTRARIA A JUSTIFICATIVA ANTERIOR. Sob o critério de")
    rel.append("  DOIS tempos de bit, que é o adotado, o ótimo não está na")
    rel.append(f"  igualdade com o canal: fica em {bb[i_ot]/1e3:.0f} kHz, com "
               f"{pp[i_ot]:+.2f} dB, contra")
    rel.append(f"  {p200:+.2f} dB dos 200 kHz adotados. A diferença é de apenas "
               f"{pp[i_ot]-p200:.2f} dB.")
    rel.append("  A justificativa registrada no documento — de que banda mais larga")
    rel.append(f"  é sempre pior — foi levantada sob o critério de UM tempo de bit,")
    rel.append(f"  em que 200 kHz de fato vence com folga ({p200_1bit:+.2f} dB contra")
    rel.append(f"  {p400_1bit:+.2f} dB dos 400 kHz). A passagem para dois tempos de bit")
    rel.append("  inverteu a ordem, e a escolha da banda não foi reexaminada.")
    rel.append("")
    rel.append("  RECOMENDAÇÃO: manter os 200 kHz e corrigir a justificativa. Os")
    rel.append("  0,3 dB de vantagem dos 400 kHz são desprezíveis diante da margem")
    rel.append("  de projeto de 10 dB, e os 200 kHz conservam duas qualidades que a")
    rel.append("  banda larga perde: a fração de potência aproveitada atinge a")
    rel.append("  unidade em sintonia perfeita, ao passo que com 400 kHz ela se")
    rel.append("  limita a 0,5; e a igualdade com o canal é hipótese de projeto")
    rel.append("  simples de enunciar e de defender. O que não se sustenta é a")
    rel.append("  afirmação de que a banda larga seja pior sob o critério vigente.")
    linhas.append(f"banda instantanea;otimo_banda;{bb[i_ot]/1e3:.1f};kHz")
    linhas.append(f"banda instantanea;otimo_penalidade;{pp[i_ot]:.4f};dB")

    # ---- 6. Ressalvas ----
    rel.append("\n" + "=" * 74)
    rel.append("ALCANCE DESTA VERIFICAÇÃO")
    rel.append("  VERIFICA a contabilidade tempo-frequência da varredura e o")
    rel.append("  efeito da fase aleatória, que a derivação analítica supunha")
    rel.append("  resolvido.")
    rel.append("  NÃO VERIFICA que dois tempos de bit corrompidos invalidem o")
    rel.append("  quadro: isso repousa na hipótese de ausência de correção")
    rel.append("  antecipada de erros, que nenhuma simulação deste trabalho")
    rel.append("  alcança.")
    rel.append("  NÃO VERIFICA a equivalência entre presença intermitente e")
    rel.append("  penalidade de potência contínua, que é hipótese de modelagem.")
    rel.append("  NÃO VERIFICA a probabilidade de erro de bit dada a relação")
    rel.append("  interferência/sinal de 3 dB, que depende da modulação.")

    # ---- Figuras e arquivos ----
    figura_passagem(os.path.join(DIR_SAIDA, "fig_f_passagem.png"))
    figura_periodo(dados_T, os.path.join(DIR_SAIDA, "fig_f_periodo.png"))
    figura_banda(dados_B, os.path.join(DIR_SAIDA, "fig_f_banda_instantanea.png"))

    with open(os.path.join(DIR_SAIDA, "tabela_f.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    with open(os.path.join(DIR_SAIDA, "relatorio_f.txt"), "w", encoding="utf-8") as f:
        f.write("BLOCO F — VERIFICAÇÃO DA PENALIDADE DE VARREDURA\n")
        f.write("=" * 78 + "\n")
        f.write("\n".join(rel) + "\n")

    print("\n".join(rel))
    print(f"\nArquivos gravados em ./{DIR_SAIDA}/")


if __name__ == "__main__":
    main()
