# -*- coding: utf-8 -*-
"""
estilo_figuras.py — Convenções gráficas comuns às figuras do trabalho

Reúne, num só lugar, as regras de apresentação que todas as figuras seguem,
para que o texto do trabalho e as imagens falem a mesma língua:

  - vírgula como separador decimal, nos eixos e nos rótulos;
  - termos estrangeiros em itálico, como no corpo do texto (swarm);
  - nenhum título dentro da imagem: o título é a legenda do LaTeX.

Não contém cálculo algum. Alterar este arquivo muda a aparência das figuras,
nunca os números que elas representam.
"""

import matplotlib.ticker as mticker

# Termo estrangeiro em itálico, como no corpo do texto
SWARM = r"$\it{swarm}$"


def num(x, casas=1):
    """
    Número formatado com vírgula decimal e sinal de menos tipográfico, o mesmo
    que os eixos empregam: num(11.91) -> '11,9'; num(-3.522, 2) -> '−3,52'.
    """
    return f"{x:.{casas}f}".replace(".", ",").replace("-", "−")


class _FormatadorVirgula(mticker.ScalarFormatter):
    """Formatador de eixo idêntico ao padrão, trocando ponto por vírgula."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def virgula_nos_eixos(ax, eixos="xy"):
    """Aplica a vírgula decimal aos eixos lineares indicados."""
    if "x" in eixos and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(_FormatadorVirgula())
    if "y" in eixos and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(_FormatadorVirgula())
