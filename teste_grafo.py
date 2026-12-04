# -*- coding: utf-8 -*-
"""
teste_grafo.py — Verificação formal da análise de conectividade do grafo

MOTIVO DESTE TESTE. A análise de conectividade do grafo de comunicação não é
modelo físico e não se confronta com medição: é matemática discreta, e
verifica-se por confronto com resultados combinatórios publicados e por
inspeção exaustiva das configurações possíveis. O teste completa, com os
confrontos do modelo de propagação (cálculo publicado pela fonte principal e
simulador SHARC) e a reconstrução da penalidade de varredura, o conjunto de
verificações do trabalho.

O QUE SE VERIFICA. Quatro USVs em formação em losango admitem seis enlaces,
logo 2^6 = 64 configurações distintas de grafo. O número é pequeno o bastante
para que TODAS sejam examinadas, sem amostragem. Verifica-se:

  A. a tabela pré-computada de conectividade, contra resultados combinatórios
     publicados (número de grafos rotulados conexos de quatro vértices, e
     fórmula de Cayley para o número de árvores geradoras);
  B. casos nomeados, cuja resposta se confere à mão;
  C. a EQUIVALÊNCIA entre as duas implementações do trabalho — a tabela
     vetorizada, usada pela Etapa 2, e as funções de percurso em grafo, usadas
     pela Etapa 1. Duas implementações do mesmo conceito é exatamente onde
     divergência silenciosa costuma alojar-se;
  D. a correspondência entre as duas ordenações de pares de nós;
  E. a coincidência geométrica entre a formação nomeada e a formação vetorizada,
     incluindo rotação de proa, e as propriedades métricas do losango;
  F. a contagem do silêncio completo, que deve exigir a ausência de qualquer
     enlace, e não apenas um USV isolado.

Saídas, gravadas em ./resultados/ :
  - relatorio_teste_grafo.txt

Execução:  python3 teste_grafo.py
Código de saída: 0 se todas as asserções passam, 1 se alguma falha.
"""

import sys
import itertools
import numpy as np

import usv_ew as u

DIR_SAIDA = "resultados"

_rel = []
_falhas = [0]


def _reg(txt=""):
    _rel.append(txt)
    print(txt)


def checa(nome, condicao, detalhe=""):
    """Registra o resultado de uma asserção."""
    ok = bool(condicao)
    if not ok:
        _falhas[0] += 1
    marca = "OK  " if ok else "FALHA"
    linha = f"  [{marca}] {nome}"
    if detalhe:
        linha += f"\n           {detalhe}"
    _reg(linha)
    return ok


def secao(titulo):
    _reg("")
    _reg("=" * 74)
    _reg(titulo)
    _reg("=" * 74)


# =============================================================================
# Utilitários locais — reimplementação independente, para confronto
# =============================================================================
def _conexo_referencia(arestas_idx, n=4):
    """
    Determina conectividade por caminhamento em largura, escrito aqui de forma
    deliberadamente independente das funções da biblioteca. Serve de terceira
    opinião: se as duas implementações do trabalho concordarem entre si mas
    ambas divergirem desta, o defeito é conceitual e não de transcrição.
    """
    adj = [[] for _ in range(n)]
    for a, b in arestas_idx:
        adj[a].append(b)
        adj[b].append(a)
    vistos = [False] * n
    fila = [0]
    vistos[0] = True
    while fila:
        x = fila.pop(0)
        for y in adj[x]:
            if not vistos[y]:
                vistos[y] = True
                fila.append(y)
    return all(vistos)


def _arestas_de_cfg(cfg):
    """Arestas, em índices, da configuração de seis bits."""
    return [u.IDX_PARES[b] for b in range(6) if cfg & (1 << b)]


def _arestas_nomeadas(cfg):
    """As mesmas arestas, em nomes de nó."""
    return [(u.NOS[a], u.NOS[b]) for a, b in _arestas_de_cfg(cfg)]


def _cfg_de_nomes(pares):
    """Configuração de seis bits a partir de uma lista de pares nomeados."""
    idx = {frozenset(p): b for b, p in enumerate(u.PARES)}
    cfg = 0
    for p in pares:
        cfg |= 1 << idx[frozenset(p)]
    return cfg


# =============================================================================
# A. Confronto com resultados combinatórios conhecidos
# =============================================================================
def teste_combinatorio():
    secao("A. CONFRONTO COM RESULTADOS COMBINATÓRIOS CONHECIDOS")
    _reg("Quatro nós e seis arestas possíveis produzem 64 configurações. Os")
    _reg("números abaixo são resultados clássicos de teoria dos grafos, e não")
    _reg("valores produzidos por este trabalho.")
    _reg("")

    checa("A tabela cobre exatamente 64 configurações",
          len(u.TAB_CONEXO) == 64 and len(u.TAB_ISOLADO) == 64,
          f"tamanhos: {len(u.TAB_CONEXO)} e {len(u.TAB_ISOLADO)}")

    n_conexos = int(u.TAB_CONEXO.sum())
    checa("Grafos rotulados conexos de 4 vértices = 38",
          n_conexos == 38,
          f"contados {n_conexos}; sequência A001187 (1, 1, 1, 4, 38, 728, ...)")

    # Fórmula de Cayley: árvores geradoras de K_n = n^(n-2) = 16 para n = 4
    arv = sum(1 for cfg in range(64)
              if u.TAB_CONEXO[cfg] and bin(cfg).count("1") == 3)
    checa("Árvores geradoras de K4 = 16 (fórmula de Cayley, n^(n−2))",
          arv == 16, f"contadas {arv}")

    # Distribuição por número de arestas, conferível à mão
    esperado = {0: 0, 1: 0, 2: 0, 3: 16, 4: 15, 5: 6, 6: 1}
    obtido = {}
    for k in range(7):
        obtido[k] = sum(1 for cfg in range(64)
                        if u.TAB_CONEXO[cfg] and bin(cfg).count("1") == k)
    checa("Distribuição de conexos por número de arestas",
          obtido == esperado, f"obtido {obtido}")
    _reg("           Justificativa dos valores: com 2 arestas ou menos não há")
    _reg("           como alcançar 4 nós. Com 3, os conexos são exatamente as")
    _reg("           árvores geradoras. Com 4 ou mais, nenhum grafo de 4 nós")
    _reg("           pode ser desconexo: nó isolado deixaria no máximo 3 arestas")
    _reg("           entre os outros três, e partição 2-2 deixaria no máximo 2.")

    n_isolados = int(u.TAB_ISOLADO.sum())
    checa("Exatamente uma configuração sem enlace algum",
          n_isolados == 1 and bool(u.TAB_ISOLADO[0]),
          f"contadas {n_isolados}, e a de índice 0 é {bool(u.TAB_ISOLADO[0])}")

    checa("Grafo completo é conexo", bool(u.TAB_CONEXO[63]))
    checa("Grafo vazio não é conexo", not bool(u.TAB_CONEXO[0]))

    # Monotonicidade: acrescentar aresta nunca desconecta
    mono = all(not u.TAB_CONEXO[cfg] or u.TAB_CONEXO[cfg | (1 << b)]
               for cfg in range(64) for b in range(6))
    checa("Monotonicidade: acrescentar aresta nunca desconecta", mono)

    # E o recíproco, que é o que interessa ao trabalho
    mono2 = all(u.TAB_CONEXO[cfg] or not u.TAB_CONEXO[cfg & ~(1 << b)]
                for cfg in range(64) for b in range(6))
    checa("Recíproca: retirar aresta nunca conecta", mono2)


# =============================================================================
# B. Casos nomeados, conferíveis à mão
# =============================================================================
def teste_casos_nomeados():
    secao("B. CASOS NOMEADOS, CONFERÍVEIS À MÃO")
    _reg("Nós: F (frente), L (bombordo), R (boreste), B (retaguarda).")
    _reg("As duas DIAGONAIS do losango são F-B e L-R; as outras quatro arestas")
    _reg("formam o ANEL. Os três primeiros casos são os marcos de grafo que a")
    _reg("Etapa 1 reporta.")
    _reg("")

    casos = [
        ("Formação íntegra (seis enlaces)",
         [("F", "L"), ("F", "R"), ("F", "B"), ("L", "R"), ("L", "B"), ("R", "B")],
         True, 1, False),
        ("Perdida uma diagonal (F-B)",
         [("F", "L"), ("F", "R"), ("L", "R"), ("L", "B"), ("R", "B")],
         True, 1, False),
        ("Só o anel — perdidas as duas diagonais",
         [("F", "L"), ("F", "R"), ("L", "B"), ("R", "B")],
         True, 1, False),
        ("Estrela centrada em F (árvore geradora)",
         [("F", "L"), ("F", "R"), ("F", "B")],
         True, 1, False),
        ("Caminho F-L-B-R (árvore geradora)",
         [("F", "L"), ("L", "B"), ("B", "R")],
         True, 1, False),
        ("Triângulo F-L-R, com B isolado",
         [("F", "L"), ("F", "R"), ("L", "R")],
         False, 2, False),
        ("Dois pares desligados entre si: F-L e R-B",
         [("F", "L"), ("R", "B")],
         False, 2, False),
        ("Um único enlace sobrevivente: F-L",
         [("F", "L")],
         False, 3, False),
        ("Nenhum enlace — todos os USVs isolados",
         [],
         False, 4, True),
    ]

    for nome, arestas, esp_conexo, esp_comps, esp_isolado in casos:
        comps = u.componentes_conexas(arestas)
        conexo = u.esta_conexo(arestas)
        isolado = u.totalmente_isolado(arestas)
        ok = (conexo == esp_conexo and len(comps) == esp_comps
              and isolado == esp_isolado)
        checa(nome, ok,
              f"conexo={conexo} (esperado {esp_conexo}) · "
              f"componentes={len(comps)} (esperado {esp_comps}) · "
              f"todos isolados={isolado} (esperado {esp_isolado}) · "
              f"partição={comps}")

    _reg("")
    _reg("  Observação sobre o anel: a formação em losango tolera a perda das")
    _reg("  DUAS diagonais e permanece coordenada, porque o anel de quatro")
    _reg("  arestas ainda liga todos os nós. É o marco de grafo mais relevante")
    _reg("  do trabalho, e a tabela o confirma.")

    # Partições devem ser partições legítimas de NOS
    ok_part = True
    for cfg in range(64):
        comps = u.componentes_conexas(_arestas_nomeadas(cfg))
        planos = [x for c in comps for x in c]
        if sorted(planos) != sorted(u.NOS) or len(planos) != len(set(planos)):
            ok_part = False
            break
    checa("As componentes formam sempre uma partição legítima dos quatro nós",
          ok_part)


# =============================================================================
# C. Equivalência entre as duas implementações
# =============================================================================
def teste_equivalencia():
    secao("C. EQUIVALÊNCIA ENTRE AS DUAS IMPLEMENTAÇÕES")
    _reg("A Etapa 1 percorre o grafo por nomes de nó; a Etapa 2 consulta a")
    _reg("tabela pré-computada de 64 posições, por razão de desempenho. São")
    _reg("duas implementações do mesmo conceito, e é entre elas que divergência")
    _reg("silenciosa se alojaria. Confrontam-se as 64 configurações, uma a uma,")
    _reg("e ainda contra uma terceira implementação escrita neste arquivo.")
    _reg("")

    div_conexo, div_isolado, div_ref = [], [], []
    for cfg in range(64):
        nomeadas = _arestas_nomeadas(cfg)
        c_tab = bool(u.TAB_CONEXO[cfg])
        c_fun = u.esta_conexo(nomeadas)
        c_ref = _conexo_referencia(_arestas_de_cfg(cfg))
        i_tab = bool(u.TAB_ISOLADO[cfg])
        i_fun = u.totalmente_isolado(nomeadas)
        if c_tab != c_fun:
            div_conexo.append(cfg)
        if i_tab != i_fun:
            div_isolado.append(cfg)
        if c_tab != c_ref:
            div_ref.append(cfg)

    checa("Conectividade: tabela vetorizada == funções de grafo, nas 64",
          not div_conexo, f"divergências em {div_conexo}")
    checa("Isolamento total: tabela vetorizada == funções de grafo, nas 64",
          not div_isolado, f"divergências em {div_isolado}")
    checa("Conectividade: tabela vetorizada == implementação independente",
          not div_ref, f"divergências em {div_ref}")

    # Reconstrução do índice de configuração a partir dos nomes
    ok_idx = all(_cfg_de_nomes(_arestas_nomeadas(cfg)) == cfg for cfg in range(64))
    checa("Ida e volta entre índice de configuração e lista de arestas", ok_idx)


# =============================================================================
# D. Ordenação de pares
# =============================================================================
def teste_ordenacao():
    secao("D. CORRESPONDÊNCIA ENTRE AS DUAS ORDENAÇÕES DE PARES")
    _reg("A Etapa 1 usa PARES, combinações dos nomes; a Etapa 2 usa IDX_PARES,")
    _reg("combinações dos índices. Se as ordens divergissem, o bit b da")
    _reg("configuração designaria enlaces diferentes nas duas etapas, e o erro")
    _reg("não produziria exceção alguma — apenas resultados errados.")
    _reg("")

    esperado = list(itertools.combinations(range(4), 2))
    checa("IDX_PARES é a combinação canônica de 4 índices dois a dois",
          list(u.IDX_PARES) == esperado,
          f"IDX_PARES={list(u.IDX_PARES)}")
    checa("São seis pares, o número de arestas de K4",
          len(u.IDX_PARES) == 6 and len(u.PARES) == 6)

    traduzido = [(u.NOS[a], u.NOS[b]) for a, b in u.IDX_PARES]
    checa("IDX_PARES traduzido por NOS reproduz PARES, na mesma ordem",
          traduzido == list(u.PARES),
          f"traduzido={traduzido}")
    _reg(f"           correspondência bit a bit: " +
         " · ".join(f"b{b}={a}-{c}" for b, (a, c) in enumerate(traduzido)))


# =============================================================================
# E. Geometria da formação
# =============================================================================
def teste_geometria():
    secao("E. COINCIDÊNCIA GEOMÉTRICA ENTRE AS DUAS FORMAÇÕES")
    _reg("A Etapa 1 constrói o losango por formacao_diamante; a Etapa 2 o")
    _reg("reconstrói dentro de rodadas_vetorizadas. Ambas devem produzir as")
    _reg("mesmas posições, inclusive sob rotação de proa.")
    _reg("")

    esp, d_j = 200.0, 12000.0
    for proa_g in (0.0, 10.0, -25.0, 90.0):
        proa = np.radians(proa_g)
        pos_nom = u.formacao_diamante(d_j, esp, proa)
        nom = np.array([pos_nom[n] for n in u.NOS])

        # Reconstrução idêntica à de rodadas_vetorizadas
        a = esp / np.sqrt(2.0)
        base = np.array([[-a, 0.0], [0.0, -a], [0.0, a], [a, 0.0]])
        cs, sn = np.cos(proa), np.sin(proa)
        x0, y0 = base[:, 0], base[:, 1]
        vet = np.stack([cs * x0 - sn * y0 + d_j, sn * x0 + cs * y0], axis=-1)

        checa(f"Posições coincidem sob proa de {proa_g:+.0f}°",
              np.allclose(nom, vet, atol=1e-9),
              f"desvio máximo {np.abs(nom-vet).max():.3e} m")

    # Propriedades métricas do losango
    pos = u.formacao_diamante(d_j, esp, 0.0)
    lados = [("F", "L"), ("F", "R"), ("L", "B"), ("R", "B")]
    diags = [("F", "B"), ("L", "R")]
    d_lados = [float(np.linalg.norm(pos[x] - pos[y])) for x, y in lados]
    d_diags = [float(np.linalg.norm(pos[x] - pos[y])) for x, y in diags]
    checa("Os quatro lados do losango medem o espaçamento",
          np.allclose(d_lados, esp, atol=1e-9),
          f"lados = {[f'{x:.3f}' for x in d_lados]} m, esperado {esp:.1f} m")
    checa("As duas diagonais medem espaçamento × √2",
          np.allclose(d_diags, esp * np.sqrt(2.0), atol=1e-9),
          f"diagonais = {[f'{x:.3f}' for x in d_diags]} m, "
          f"esperado {esp*np.sqrt(2):.3f} m")
    checa("O centro do losango está à distância declarada do interferidor",
          abs(float(np.linalg.norm(sum(pos[n] for n in u.NOS) / 4.0)) - d_j) < 1e-9)
    checa("O vértice F é o mais próximo do interferidor",
          float(np.linalg.norm(pos["F"])) < min(float(np.linalg.norm(pos[n]))
                                                for n in ("L", "R", "B")),
          f"F a {np.linalg.norm(pos['F'])/1000:.4f} km, "
          f"B a {np.linalg.norm(pos['B'])/1000:.4f} km")


# =============================================================================
# F. Ressalva de nomenclatura
# =============================================================================
def teste_nomenclatura():
    secao("F. RESSALVA DE NOMENCLATURA APURADA PELO TESTE")
    _reg("A função totalmente_isolado devolve verdadeiro quando NENHUM enlace")
    _reg("sobrevive, isto é, quando TODOS os quatro USVs estão isolados — e não")
    _reg("quando ALGUM deles está. Verificado abaixo. A métrica reportada pela")
    _reg("Etapa 2 deve, portanto, ser lida como P(todos os USVs isolados).")
    _reg("")

    tri = [("F", "L"), ("F", "R"), ("L", "R")]     # B isolado, os outros não
    checa("Com um único nó isolado, totalmente_isolado é FALSO",
          not u.totalmente_isolado(tri),
          "configuração: triângulo F-L-R com B isolado")
    checa("Sem enlace algum, totalmente_isolado é VERDADEIRO",
          u.totalmente_isolado([]))

    # Quantas configurações têm ALGUM nó isolado, para efeito de registro
    algum = sum(1 for cfg in range(64)
                if any(len(c) == 1
                       for c in u.componentes_conexas(_arestas_nomeadas(cfg))))
    _reg(f"           Para registro: das 64 configurações, {algum} têm ao menos")
    _reg("           um nó isolado, contra 1 em que todos estão. São métricas")
    _reg("           distintas, e o documento não deve confundi-las.")


# =============================================================================
def main():
    import os
    os.makedirs(DIR_SAIDA, exist_ok=True)

    _reg("TESTE UNITÁRIO DA ANÁLISE DE CONECTIVIDADE DO GRAFO")
    _reg("=" * 74)
    _reg("Verificação exaustiva: as 64 configurações possíveis são examinadas")
    _reg("uma a uma, sem amostragem. Não há aleatoriedade neste arquivo.")

    teste_combinatorio()
    teste_casos_nomeados()
    teste_equivalencia()
    teste_ordenacao()
    teste_geometria()
    teste_nomenclatura()

    secao("RESULTADO")
    total = sum(1 for l in _rel if l.lstrip().startswith("[OK") or
                l.lstrip().startswith("[FALHA"))
    if _falhas[0] == 0:
        _reg(f"  {total} asserções executadas, TODAS APROVADAS.")
        _reg("")
        _reg("  A análise de conectividade do grafo fica verificada por")
        _reg("  procedimento independente. Registre-se a natureza: é verificação")
        _reg("  de matemática discreta contra resultados combinatórios")
        _reg("  publicados, e não validação física — categoria à qual a análise")
        _reg("  de grafo não pertence.")
    else:
        _reg(f"  {total} asserções executadas, {_falhas[0]} FALHARAM.")

    with open(os.path.join(DIR_SAIDA, "relatorio_teste_grafo.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(_rel) + "\n")
    print(f"\nRelatório gravado em ./{DIR_SAIDA}/relatorio_teste_grafo.txt")
    return 1 if _falhas[0] else 0


if __name__ == "__main__":
    sys.exit(main())
