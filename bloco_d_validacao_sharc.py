# -*- coding: utf-8 -*-
"""
bloco_d_validacao_sharc.py — Confronto com o simulador SHARC
(verificação da propagação em espaço livre)

Confronta a implementação de propagação em espaço livre deste trabalho com
a do SHARC, simulador de estudos de compartilhamento e compatibilidade
desenvolvido sob liderança da Anatel, aderente à Recomendação ITU-R M.2101.

A comparação é feita chamando diretamente o módulo de propagação do SHARC
e o deste trabalho para o mesmo conjunto de distâncias e frequências, de
modo que qualquer divergência apareça como diferença numérica em decibéis.

COMO EXECUTAR
    Este script precisa enxergar tanto a biblioteca deste trabalho quanto o
    pacote SHARC. Execute-o com o interpretador do ambiente virtual do SHARC,
    a partir desta pasta:

        <pasta do SHARC>/.venv/bin/python bloco_d_validacao_sharc.py

    substituindo <pasta do SHARC> pelo diretório em que o simulador foi
    instalado.

SAÍDAS (em ./resultados/)
    fig_d_validacao_sharc.png : comparação e desvio contra a distância
    relatorio_d.txt           : tabela de conferência e veredito
"""

import os
import sys
import numpy as np

# --- Importação da biblioteca deste trabalho -------------------------------
try:
    import usv_ew as u
except ImportError:
    sys.exit("ERRO: usv_ew.py não encontrado. Execute a partir da pasta 'simulacao'.")

# --- Importação do SHARC ---------------------------------------------------
try:
    from sharc.propagation.propagation_free_space import PropagationFreeSpace
except ImportError as erro:
    sys.exit(
        "ERRO: não foi possível importar o SHARC.\n"
        f"       Detalhe: {erro}\n\n"
        "       Execute este script com o Python do ambiente virtual do SHARC:\n"
        "       <pasta do SHARC>/.venv/bin/python "
        "bloco_d_validacao_sharc.py"
    )

DIR_SAIDA = "resultados"
TOLERANCIA_DB = 0.10        # dB — desvio de referência entre as implementações
VARIACAO_MAX_DB = 0.0001    # dB — variação máxima para considerar o desvio
                            #      constante (critério de aprovação)


def perda_deste_trabalho(distancia_m, frequencia_hz):
    """Perda de espaço livre [dB] pela formulação deste trabalho.

    Obtida como o simétrico do ganho de canal: 20*log10(4*pi*d/lambda).
    """
    return -u.perda_espaco_livre(distancia_m, frequencia_hz)


def perda_sharc(distancia_m, frequencia_hz, modelo):
    """Perda de espaço livre [dB] pelo módulo do SHARC.

    O SHARC recebe a frequência em MHz e a distância em metros.
    """
    freq_mhz = np.full_like(np.asarray(distancia_m, dtype=float),
                            frequencia_hz / 1e6)
    return modelo.get_free_space_loss(freq_mhz, np.asarray(distancia_m, dtype=float))


def main():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    modelo = PropagationFreeSpace(np.random.RandomState(101))

    print("=" * 78)
    print("BLOCO D — CONFRONTO COM O SIMULADOR SHARC")
    print("=" * 78)
    print("  Referência: SHARC, simulador da Anatel aderente à ITU-R M.2101")
    print(f"  Critério: desvio constante (variação até {VARIACAO_MAX_DB} dB)")
    print(f"  Tolerância de referência: {TOLERANCIA_DB:.2f} dB\n")

    linhas = []
    desvio_max = 0.0

    # Frequências dos cenários do trabalho
    frequencias = [("EL-1 e EL-3", 2.45e9), ("EL-2", 5.80e9)]
    distancias = np.array([100, 200, 500, 1000, 2000, 5000, 10000,
                           11910, 15000, 20000, 25000, 30000], dtype=float)

    for nome, freq in frequencias:
        p_nosso = perda_deste_trabalho(distancias, freq)
        p_sharc = perda_sharc(distancias, freq, modelo)
        desvio = np.abs(p_nosso - p_sharc)
        desvio_max = max(desvio_max, float(desvio.max()))

        cab = (f"\n{nome} — {freq/1e6:.0f} MHz\n"
               f"  {'distância':>12}{'este trabalho':>16}{'SHARC':>12}{'desvio':>11}")
        print(cab)
        linhas.append(cab)
        for d, a, b, dv in zip(distancias, p_nosso, p_sharc, desvio):
            lin = f"  {d/1000:>9.2f} km{a:>14.3f} dB{b:>10.3f} dB{dv:>9.4f} dB"
            print(lin)
            linhas.append(lin)

    # Varredura fina: desvio máximo e variação do desvio em toda a faixa.
    # O critério de aprovação é a CONSTÂNCIA do desvio: divergência de
    # formulação produziria desvio variável com a distância, ao passo que
    # desvio constante indica apenas diferença de constante numérica.
    d_fina = np.linspace(50.0, 35000.0, 20000)
    desvios_fina = []
    for _, freq in frequencias:
        dv = perda_deste_trabalho(d_fina, freq) - perda_sharc(d_fina, freq, modelo)
        desvios_fina.append(dv)
        desvio_max = max(desvio_max, float(np.abs(dv).max()))
    desvios_fina = np.concatenate(desvios_fina)
    variacao = float(desvios_fina.max() - desvios_fina.min())

    constante = variacao <= VARIACAO_MAX_DB
    aprovado = constante and desvio_max <= TOLERANCIA_DB
    veredito = (f"\n{'=' * 78}\n"
                f"Desvio máximo em toda a faixa de 50 m a 35 km: {desvio_max:.4f} dB\n"
                f"Variação do desvio em toda a faixa: {variacao:.6f} dB "
                f"(limite para desvio constante: {VARIACAO_MAX_DB} dB)\n"
                f"Tolerância de referência: {TOLERANCIA_DB:.2f} dB\n"
                f"VERIFICAÇÃO: {'APROVADA' if aprovado else 'REPROVADA'}\n"
                f"{'=' * 78}")
    print(veredito)
    linhas.append(veredito)

    linhas.append(
        "\nNOTA SOBRE A EQUIVALÊNCIA DAS FORMULAÇÕES\n"
        "  O SHARC calcula a perda como 20*log10(d) + 20*log10(f) - 27,55, com\n"
        "  distância em metros e frequência em MHz. Este trabalho a calcula como\n"
        "  20*log10(4*pi*d/lambda). Reescrevendo a segunda nas mesmas unidades da\n"
        "  primeira, com c = 3,0e8 m/s, a constante resulta em -27,5582 dB.\n"
        "  Com o valor exato da velocidade da luz, seria de -27,5522 dB.\n"
        "  As formulações são, portanto, a mesma equação de Friis. A diferença\n"
        "  observada tem duas parcelas: 0,0060 dB do arredondamento da velocidade\n"
        "  da luz adotado neste trabalho e 0,0022 dB do arredondamento da\n"
        "  constante no SHARC, em sentido oposto."
    )

    # ---- Figura ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from estilo_figuras import num, virgula_nos_eixos

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]})
        cores = {"EL-1 e EL-3": "#1f3864", "EL-2": "#b5451f"}
        for nome, freq in frequencias:
            a = perda_deste_trabalho(d_fina, freq)
            b = perda_sharc(d_fina, freq, modelo)
            ax1.plot(d_fina / 1000, a, lw=3.0, alpha=0.45, color=cores[nome],
                     label=f"{nome}: este trabalho")
            ax1.plot(d_fina / 1000, b, lw=1.3, ls="--", color=cores[nome],
                     label=f"{nome}: SHARC")
            ax2.plot(d_fina / 1000, np.abs(a - b), lw=1.6,
                     color=cores[nome], label=nome)
        ax1.set_ylabel("Perda de propagação (dB)")
        ax1.grid(alpha=0.25, lw=0.6)
        ax1.legend(fontsize=8.5, loc="lower right")
        ax2.axhline(TOLERANCIA_DB, color="0.35", ls=":", lw=1.2)
        ax2.annotate(f"Tolerância: {num(TOLERANCIA_DB)} dB",
                     xy=(0.015, TOLERANCIA_DB), xycoords=("axes fraction", "data"),
                     ha="left", va="bottom", fontsize=8.5, color="0.35")
        ax2.set_xlabel("Distância (km)")
        ax2.set_ylabel("Desvio (dB)")
        ax2.set_ylim(0, TOLERANCIA_DB * 1.4)
        ax2.grid(alpha=0.25, lw=0.6)
        ax2.legend(fontsize=8.5, loc="center right")
        virgula_nos_eixos(ax1)
        virgula_nos_eixos(ax2)
        fig.tight_layout()
        cam = os.path.join(DIR_SAIDA, "fig_d_validacao_sharc.png")
        fig.savefig(cam, dpi=160)
        plt.close(fig)
        print(f"\nFigura gravada: {cam}")
    except Exception as e:
        print(f"\n(figura não gerada: {e})")

    with open(os.path.join(DIR_SAIDA, "relatorio_d.txt"), "w", encoding="utf-8") as f:
        f.write("BLOCO D — CONFRONTO COM O SIMULADOR SHARC\n")
        f.write("=" * 78 + "\n")
        f.write("Referência: SHARC, simulador de estudos de compartilhamento e\n")
        f.write("compatibilidade desenvolvido sob liderança da Anatel, aderente\n")
        f.write("à Recomendação ITU-R M.2101.\n")
        f.write("\n".join(linhas) + "\n")
    print(f"Relatório gravado: {os.path.join(DIR_SAIDA, 'relatorio_d.txt')}")


if __name__ == "__main__":
    main()
