# -*- coding: utf-8 -*-
"""
usv_ew.py — Biblioteca de cálculo para o TCC
"Análise do uso de jamming na degradação do enlace de comunicação entre USVs"
1T BRUNO Vieira Borges da Silva

Reúne a física compartilhada pelos dois estágios da simulação:
propagação, balanço de enlace, interferência, critério de negação e
funções de grafo. Ambos os scripts (determinístico e Monte Carlo)
importam este módulo, de modo que a física exista em um só lugar.

Requisitos: numpy
"""

import numpy as np
import itertools

# =============================================================================
# BLOCO DE CONFIGURAÇÃO
# Todo parâmetro do trabalho está declarado aqui, com unidade e origem.
# Alterar um valor exige mudar uma única linha.
# =============================================================================

C_LUZ = 3.0e8            # m/s   — velocidade da luz

# ---------------- ENLACE INTRA-SWARM (a vítima) ----------------
P_TX_USV   = 22.0        # dBm   — potência de transmissão (158 mW). Hervagault §3.5
G_TX_USV   = 6.0         # dBi   — ganho de antena, transmissão. Hervagault §4.2 (medido)
G_RX_USV   = 6.0         # dBi   — ganho de antena, recepção. Idem
SENS_USV   = -107.0      # dBm   — sensibilidade do receptor. Hervagault §3.5
B_SINAL    = 200e3       # Hz    — largura de banda do sinal. Derivada da sensibilidade
TAXA_BITS  = 2400.0      # bps   — taxa de transmissão. Hervagault §4.2.1
QUADRO_BYTES = 25        # bytes — quadro de comando. Hervagault Tab. 4.5
L_CABO     = 1.0         # dB    — perdas de cabos/conectores, TOTAL da cadeia. Hervagault §3.5
MARGEM_PROJ = 10.0       # dB    — margem de projeto do enlace. Hervagault §3.5

EIRP_USV = P_TX_USV + G_TX_USV   # dBm — EIRP resultante (28 dBm)

# ---------------- CENÁRIOS DE ENLACE ----------------
# freq [Hz], altura de antena [m]
CENARIOS = {
    "EL-1": {"freq": 2.45e9, "h_usv": 5.0},
    "EL-2": {"freq": 5.80e9, "h_usv": 5.0},
    "EL-3": {"freq": 2.45e9, "h_usv": 8.0},
}

# ---------------- INTERFERIDORES ----------------
# EIRP [dBm], altura de antena [m], ganho [dBi]
INTERFERIDORES = {
    "J-B": {"eirp": 60.0, "h_jam": 15.0, "ganho": 10.0},   # navio.    Entre Wu (500 W) e Luo (5 kW)
    "J-C": {"eirp": 70.0, "h_jam": 30.0, "ganho": 15.0},   # costeiro. Limite superior de Luo (10 kW)
}

# ---------------- VARREDURA EM FREQUÊNCIA ----------------
B_VARRIDA     = 20e6     # Hz  — banda varrida pelo interferidor
B_INSTANTANEA = 200e3    # Hz  — banda instantânea (igual à do enlace)
T_VARREDURA   = 75e-3    # s   — período de varredura
BITS_COBERTOS = 2        # —   — cobertura exigida, em tempos de bit
PENALIDADE_VARREDURA = -3.5   # dB — eficiência espectral efetiva resultante

# ---------------- CRITÉRIO DE NEGAÇÃO ----------------
LIMIAR_JS = 3.0          # dB — nega-se o enlace quando J_rx >= P_rx + LIMIAR_JS
                         #      Razão J/S (Pelechrinis et al. 2011). Ganho de
                         #      processamento nulo: enlace sem espalhamento.

# ---------------- VARIÁVEIS ALEATÓRIAS (Etapa 2) ----------------
SIGMA_POSICAO   = 1.0    # m   — erro de manutenção de posição. Máx ~3 m em 3σ.
                         #      Hervagault §5.7: erro máximo medido de 3 m
SIGMA_PROA      = 10.0   # graus — perturbação de proa (erro de governo)
SIGMA_PROPAGACAO = 3.0   # dB  — variabilidade de propagação. Valor de engenharia,
                         #      sem fonte — declarado como hipótese
ESTADO_MAR_BEAUFORT = 5  # —   — limite superior de operação considerado

# =============================================================================
# PROPAGAÇÃO
# =============================================================================

def comprimento_onda(freq):
    """Comprimento de onda [m] para uma frequência [Hz]."""
    return C_LUZ / freq


def dist_cruzamento(h_a, h_b, freq):
    """
    Distância de cruzamento entre os domínios de espaço livre e dois raios [m].
    d_c = 4*pi*h_a*h_b/lambda — escolhida por assegurar continuidade exata
    entre os dois trechos.
    """
    return 4.0 * np.pi * h_a * h_b / comprimento_onda(freq)


def perda_espaco_livre(d, freq):
    """Ganho de canal em espaço livre [dB] (valor negativo). Equação de Friis."""
    return 20.0 * np.log10(comprimento_onda(freq) / (4.0 * np.pi * d))


def perda_dois_raios(d, h_a, h_b):
    """Ganho de canal no domínio de dois raios [dB]. Independe da frequência."""
    return 20.0 * np.log10(h_a * h_b / d**2)


def ganho_canal(d, freq, h_a, h_b, modelo="dois_dominios"):
    """
    Ganho de canal [dB] pelo modelo em dois domínios (Hervagault §3.4):
    espaço livre na região próxima, dois raios além da distância de cruzamento.

    modelo: "espaco_livre" | "dois_raios" | "dois_dominios"
    """
    d = np.asarray(d, dtype=float)
    if modelo == "espaco_livre":
        return perda_espaco_livre(d, freq)
    if modelo == "dois_raios":
        return perda_dois_raios(d, h_a, h_b)
    d_c = dist_cruzamento(h_a, h_b, freq)
    return np.where(d <= d_c,
                    perda_espaco_livre(d, freq),
                    perda_dois_raios(d, h_a, h_b))


def horizonte_radio(h_a, h_b):
    """Horizonte de rádio [m] com refração padrão (fator 4/3)."""
    return 4.12 * (np.sqrt(h_a) + np.sqrt(h_b)) * 1000.0


def primeiro_nulo(h_a, h_b, freq):
    """
    Distância do primeiro nulo de multipercurso [m]: o mais afastado dos
    cancelamentos previstos pelo modelo de dois raios. Adotado como
    espaçamento máximo entre os USVs do swarm: abaixo dele, o espaço livre
    corresponde ao nível em torno do qual o sinal oscila; acima, subestimaria
    o sinal legítimo, o que favoreceria o interferidor.
    """
    return 2.0 * h_a * h_b / comprimento_onda(freq)


# =============================================================================
# BALANÇO DE ENLACE E INTERFERÊNCIA
# =============================================================================

def potencia_recebida_usv(d, freq):
    """
    Potência do sinal legítimo recebida de outro USV [dBm].

        P_rx = EIRP + G_rx - L_c + 20*log10(lambda / (4*pi*d))

    O enlace intra-swarm é modelado em ESPAÇO LIVRE: os espaçamentos ficam
    muito abaixo da distância de cruzamento entre duas antenas de USV, e o
    espaçamento é ainda limitado ao primeiro nulo. A altura de antena não
    aparece na equação, porque o modelo de espaço livre não considera o raio
    refletido.
    """
    return EIRP_USV + G_RX_USV - L_CABO + perda_espaco_livre(d, freq)


def potencia_recebida_jammer(d, freq, h_jam, h_usv, eirp_jam,
                             penalidade=PENALIDADE_VARREDURA):
    """
    Potência de interferência recebida no USV [dBm].

        J_rx = EIRP_j + G_rx - L_c + ganho_de_canal + penalidade_de_varredura

    O percurso do interferidor usa o modelo em dois domínios, por ser longo
    o bastante para atravessar a fronteira em parte dos cenários.

    A penalidade representa a eficiência espectral efetiva do interferidor
    por varredura em frequência (-3,5 dB), contra -20 dB que a emissão
    contínua sobre toda a banda varrida imporia.
    """
    g = ganho_canal(d, freq, h_jam, h_usv, modelo="dois_dominios")
    return eirp_jam + G_RX_USV - L_CABO + g + penalidade


def margem_enlace(d, freq):
    """Margem do enlace [dB]: potência recebida menos a sensibilidade."""
    return potencia_recebida_usv(d, freq) - SENS_USV


def limiar_negacao(d_enlace, freq):
    """
    Limiar de negação [dBm] para um enlace de comprimento d_enlace [m].
    Nega-se o enlace quando a interferência recebida atinge P_rx + LIMIAR_JS.
    """
    return potencia_recebida_usv(d_enlace, freq) + LIMIAR_JS


# =============================================================================
# GEOMETRIA DA FORMAÇÃO
# =============================================================================

NOS = ["F", "L", "R", "B"]   # proa, bombordo, boreste, popa
# O swarm ruma para o interferidor no sentido -x. Para quem segue esse rumo,
# bombordo fica em -y e boreste em +y: daí a ordem das linhas de "base".
PARES = list(itertools.combinations(NOS, 2))


def formacao_diamante(d_jammer, espacamento, proa_rad=0.0, erro_pos=None):
    """
    Posições dos quatro USVs em formação em losango [m].

    O interferidor está na origem. O swarm aproxima-se radialmente ao longo
    do eixo x, com o vértice F à frente. O losango tem lado igual a
    'espacamento'; as duas diagonais medem espacamento*sqrt(2).

    d_jammer    : distância do CENTRO da formação ao interferidor [m]
    espacamento : comprimento do lado do losango [m]
    proa_rad    : perturbação de proa [rad]
    erro_pos    : array (4,2) com erro de manutenção de posição [m], ou None

    Retorna dict {nome: array([x, y])}
    """
    a = espacamento / np.sqrt(2.0)          # meia-diagonal
    base = np.array([[-a, 0.0],             # F — proa, mais próximo do interferidor
                     [0.0, -a],             # L — bombordo
                     [0.0,  a],             # R — boreste
                     [ a, 0.0]])            # B — popa
    if proa_rad:
        cs, sn = np.cos(proa_rad), np.sin(proa_rad)
        base = base @ np.array([[cs, -sn], [sn, cs]]).T
    pos = base + np.array([d_jammer, 0.0])
    if erro_pos is not None:
        pos = pos + erro_pos
    return {n: pos[i] for i, n in enumerate(NOS)}


# =============================================================================
# ESTADO DOS ENLACES E DO GRAFO
# =============================================================================

def estado_enlaces(posicoes, freq, h_jam, h_usv, eirp_jam,
                   desvio_prop=None, penalidade=PENALIDADE_VARREDURA):
    """
    Avalia cada um dos seis enlaces possíveis entre os quatro USVs.

    Um enlace i-j é considerado ATIVO quando a interferência recebida é
    inferior ao limiar em AMBAS as extremidades. Basta uma das pontas estar
    negada para que o enlace bidirecional deixe de funcionar.

    desvio_prop : dict {nó: desvio de propagação em dB} ou None

    Retorna (lista_de_arestas_ativas, dict_de_J_por_nó)
    """
    j_por_no = {}
    for n, p in posicoes.items():
        d_j = np.linalg.norm(p)
        j = float(potencia_recebida_jammer(d_j, freq, h_jam, h_usv,
                                           eirp_jam, penalidade))
        if desvio_prop is not None:
            j += desvio_prop[n]
        j_por_no[n] = j

    ativas = []
    for u, v in PARES:
        d_enlace = float(np.linalg.norm(posicoes[u] - posicoes[v]))
        lim = limiar_negacao(d_enlace, freq)
        if max(j_por_no[u], j_por_no[v]) < lim:
            ativas.append((u, v))
    return ativas, j_por_no


def componentes_conexas(arestas, nos=None):
    """Lista de componentes conexas do grafo, cada uma como lista ordenada."""
    nos = nos if nos is not None else NOS
    adj = {n: set() for n in nos}
    for u, v in arestas:
        adj[u].add(v)
        adj[v].add(u)
    visitados, comps = set(), []
    for n in nos:
        if n in visitados:
            continue
        pilha, atual = [n], set()
        while pilha:
            x = pilha.pop()
            if x in visitados:
                continue
            visitados.add(x)
            atual.add(x)
            pilha.extend(adj[x] - visitados)
        comps.append(sorted(atual))
    return comps


def esta_conexo(arestas, nos=None):
    """True se o grafo do swarm permanece conexo (uma única componente)."""
    return len(componentes_conexas(arestas, nos)) == 1


def totalmente_isolado(arestas, nos=None):
    """True se nenhum enlace sobrevive (todos os USVs isolados)."""
    nos = nos if nos is not None else NOS
    return len(componentes_conexas(arestas, nos)) == len(nos)


# =============================================================================
# ALCANCE DE NEGAÇÃO
# =============================================================================

def alcance_negacao(espacamento, cenario, interferidor,
                    penalidade=PENALIDADE_VARREDURA, passo=10.0):
    """
    Maior distância [m] em que o interferidor ainda nega um enlace de
    comprimento 'espacamento'. Truncada pelo horizonte de rádio.

    cenario      : chave de CENARIOS ("EL-1", "EL-2", "EL-3")
    interferidor : chave de INTERFERIDORES ("J-B", "J-C")
    """
    cen, jam = CENARIOS[cenario], INTERFERIDORES[interferidor]
    freq, h_usv = cen["freq"], cen["h_usv"]
    h_jam, eirp = jam["h_jam"], jam["eirp"]

    # Verificação de validade: o espaçamento deve ficar abaixo do primeiro
    # nulo, limite adotado para o enlace modelado em espaço livre.
    nulo = primeiro_nulo(h_usv, h_usv, freq)
    if espacamento > nulo:
        return float("nan")

    hz = horizonte_radio(h_jam, h_usv)
    d = np.arange(passo, hz, passo)
    j = potencia_recebida_jammer(d, freq, h_jam, h_usv, eirp, penalidade)
    lim = limiar_negacao(espacamento, freq)
    ok = j >= lim
    return float(d[ok].max()) if ok.any() else 0.0


def _enlaces_ativos_com_horizonte(d, espacamento, freq, h_jam, h_usv, eirp,
                                  penalidade, hz):
    """
    Enlaces ativos da formação nominal com o centro a d metros do interferidor.
    Diferentemente de estado_enlaces, aplica o horizonte de rádio a cada USV:
    o USV que ainda não ingressou no horizonte não recebe interferência.
    hz=None dispensa o horizonte.
    """
    pos = formacao_diamante(d, espacamento)
    j = {}
    for n, p in pos.items():
        dist = float(np.linalg.norm(p))
        if hz is not None and dist > hz:
            j[n] = -np.inf
        else:
            j[n] = float(potencia_recebida_jammer(dist, freq, h_jam, h_usv,
                                                  eirp, penalidade))
    ativos = []
    for a, b in PARES:
        lim = limiar_negacao(float(np.linalg.norm(pos[a] - pos[b])), freq)
        if max(j[a], j[b]) < lim:
            ativos.append((a, b))
    return ativos


# Etapas da degradação da formação, na ordem em que ocorrem na aproximação
EVENTOS = {
    "primeira_diagonal": lambda at: len(at) < 6,      # cai a diagonal F-B
    "so_anel":           lambda at: len(at) <= 4,     # cai a diagonal L-R
    "conectividade":     lambda at: not esta_conexo(at),   # F isolado
    "colapso":           lambda at: len(at) == 0,     # caem os últimos enlaces
}


def distancia_evento(espacamento, cenario, interferidor, evento,
                     penalidade=PENALIDADE_VARREDURA, tol=1.0, horizonte=True):
    """
    Maior distância [m] entre o interferidor e o CENTRO da formação em que a
    etapa de degradação indicada já ocorreu. Geometria nominal, sem dispersão.
    Busca binária com resolução 'tol'.

    evento: "primeira_diagonal" | "so_anel" | "conectividade" | "colapso"

    Com horizonte=True, cada USV só recebe interferência depois de ingressar
    no horizonte de rádio. A busca começa com o USV F, meia diagonal à frente
    do centro, exatamente no horizonte.
    """
    cen, jam = CENARIOS[cenario], INTERFERIDORES[interferidor]
    freq, h_usv = cen["freq"], cen["h_usv"]
    h_jam, eirp = jam["h_jam"], jam["eirp"]
    if espacamento > primeiro_nulo(h_usv, h_usv, freq):
        return float("nan")
    meia_diag = espacamento / np.sqrt(2.0)
    hz = horizonte_radio(h_jam, h_usv) if horizonte else None
    predicado = EVENTOS[evento]

    def ocorre(d):
        return predicado(_enlaces_ativos_com_horizonte(
            d, espacamento, freq, h_jam, h_usv, eirp, penalidade, hz))

    hi = (hz + meia_diag) if horizonte else 1.0e6
    if ocorre(hi):
        return float(hi)
    lo = meia_diag + 1.0
    if not ocorre(lo):
        return 0.0
    while hi - lo > tol:            # a etapa ocorreu em lo e não em hi
        meio = 0.5 * (lo + hi)
        if ocorre(meio):
            lo = meio
        else:
            hi = meio
    return float(lo)


def limitado_pelo_horizonte(espacamento, cenario, interferidor, evento,
                            penalidade=PENALIDADE_VARREDURA):
    """True se a etapa só não ocorre mais longe por falta de visada direta."""
    com = distancia_evento(espacamento, cenario, interferidor, evento, penalidade)
    sem = distancia_evento(espacamento, cenario, interferidor, evento, penalidade,
                           horizonte=False)
    return bool(sem > com + 2.0)


def alcance_conectividade(espacamento, cenario, interferidor,
                          penalidade=PENALIDADE_VARREDURA, tol=1.0):
    """
    ALCANCE DE NEGAÇÃO DO SWARM [m]: maior distância entre o interferidor e o
    CENTRO da formação em que o swarm perde a conectividade — critério
    principal de negação do trabalho. Geometria nominal, sem dispersão.
    Ocorre quando o USV F, o mais próximo do interferidor, fica isolado.
    Em espaço livre, vale alcance_negacao somado à meia diagonal do losango.
    """
    return distancia_evento(espacamento, cenario, interferidor, "conectividade",
                            penalidade, tol)


# =============================================================================
# VERIFICAÇÃO — confronto com cálculo publicado pela fonte principal
# =============================================================================

def desvios_hervagault(g_rx=7.0):
    """
    Reproduz o cálculo de alcance da Figura 3-8 da tese de Hervagault (2019).

    A figura é CÁLCULO da fonte, feito com o modelo de dois raios, e não
    medição. Condições do cálculo: 2,45 GHz, sensibilidade de -107 dBm,
    perdas de 1 dB, margem de 10 dB e potência radiada limitada a 100 mW
    (20 dBm) pelo teto regulatório da banda ISM na Europa.

    O ganho de antena não é declarado no exemplo. O padrão de 7 dBi é o que a
    fonte associa ao seu balanço de enlace (p. 4 da tese). Passar g_rx=6.0
    refaz o cálculo com o ganho medido, como verificação de robustez.

    Valores publicados: cerca de 1100 m com ambas as antenas a 1 m, e 530 m
    com uma delas a 0,2 m.

    Devolve lista de (h_t, h_r, publicado, calculado, desvio_relativo).
    """
    eirp_erp, sens, lc, marg = 20.0, -107.0, 1.0, 10.0
    casos = [(1.0, 1.0, 1100.0), (1.0, 0.2, 530.0)]
    orcamento = eirp_erp + g_rx - lc - (sens + marg)
    saida = []
    for h_t, h_r, publicado in casos:
        calculado = float(np.sqrt(h_t * h_r * 10 ** (orcamento / 20.0)))
        saida.append((h_t, h_r, publicado, calculado,
                      abs(calculado - publicado) / publicado))
    return saida


def verifica_hervagault(verbose=True, g_rx=7.0):
    """
    Confronto com o cálculo publicado da Figura 3-8 de Hervagault (2019).
    Ver desvios_hervagault para as condições.

    Retorna True se ambos os casos ficarem dentro de 10% do publicado.
    """
    ok_total = True
    if verbose:
        print(f"Confronto com o cálculo de Hervagault (2019), Fig. 3-8 "
              f"— ganho de {g_rx:.0f} dBi")
    for h_t, h_r, publicado, calculado, erro in desvios_hervagault(g_rx):
        ok = erro <= 0.10
        ok_total &= ok
        if verbose:
            print(f"  h_t={h_t:.1f} m, h_r={h_r:.1f} m : "
                  f"calculado {calculado:7.1f} m | publicado {publicado:6.1f} m "
                  f"| desvio {erro*100:4.1f} %  [{'OK' if ok else 'FALHA'}]")
    return bool(ok_total)


def resumo_configuracao():
    """Imprime a configuração vigente — usada como cabeçalho dos relatórios."""
    print("=" * 78)
    print("CONFIGURAÇÃO DA SIMULAÇÃO")
    print("=" * 78)
    print(f"  Enlace : P_tx {P_TX_USV:.0f} dBm | G {G_TX_USV:.0f} dBi | "
          f"EIRP {EIRP_USV:.0f} dBm | S {SENS_USV:.0f} dBm | B {B_SINAL/1e3:.0f} kHz")
    print(f"           L_c {L_CABO:.0f} dB | taxa {TAXA_BITS:.0f} bps | "
          f"quadro {QUADRO_BYTES} bytes ({QUADRO_BYTES*8/TAXA_BITS*1e3:.1f} ms)")
    print(f"  Varredura : {B_VARRIDA/1e6:.0f} MHz varridos | "
          f"{B_INSTANTANEA/1e3:.0f} kHz instantâneos | T {T_VARREDURA*1e3:.0f} ms | "
          f"penalidade {PENALIDADE_VARREDURA:+.1f} dB")
    print(f"  Critério : negação quando J_rx >= P_rx + {LIMIAR_JS:.0f} dB")
    for k, v in CENARIOS.items():
        print(f"  {k} : {v['freq']/1e9:.2f} GHz, antena a {v['h_usv']:.0f} m, "
              f"1º nulo em {primeiro_nulo(v['h_usv'], v['h_usv'], v['freq']):.0f} m")
    for k, v in INTERFERIDORES.items():
        print(f"  {k} : EIRP {v['eirp']:.0f} dBm, antena a {v['h_jam']:.0f} m, "
              f"horizonte {horizonte_radio(v['h_jam'], 5.0)/1000:.1f} km")
    print("=" * 78)


# =============================================================================
# AVALIAÇÃO VETORIZADA (usada pela Monte Carlo)
#
# Para quatro USVs existem seis enlaces possíveis e, portanto, 64 configurações
# distintas de grafo. Pré-computar a conectividade das 64 permite avaliar
# milhares de rodadas de uma só vez, sem laço em Python.
# =============================================================================

IDX_PARES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]   # F-L F-R F-B L-R L-B R-B


def _componentes_idx(arestas_idx, n=4):
    """Componentes conexas, em índices, de um grafo de n nós."""
    adj = {i: set() for i in range(n)}
    for a, b in arestas_idx:
        adj[a].add(b)
        adj[b].add(a)
    vistos, comps = set(), []
    for raiz in range(n):
        if raiz in vistos:
            continue
        pilha, atual = [raiz], set()
        while pilha:
            x = pilha.pop()
            if x in vistos:
                continue
            vistos.add(x)
            atual.add(x)
            pilha.extend(adj[x] - vistos)
        comps.append(atual)
    return comps


def _tabela_conectividade():
    """
    Pré-computa, para cada uma das 64 configurações: se o grafo é conexo, se
    está totalmente isolado, e o TAMANHO DA MAIOR COMPONENTE.

    O tamanho da maior componente é o que permite graduar a negação. Perder a
    conectividade não equivale a silenciar o swarm: um sub-swarm de três
    unidades que continue coordenado permanece operativo, ainda que o grafo
    completo já esteja partido. A tabela de maior componente dá acesso a essa
    gradação sem custo adicional em tempo de execução.
    """
    conexo = np.zeros(64, dtype=bool)
    isolado = np.zeros(64, dtype=bool)
    maior = np.zeros(64, dtype=np.int8)
    for cfg in range(64):
        arestas = [IDX_PARES[b] for b in range(6) if cfg & (1 << b)]
        comps = _componentes_idx(arestas)
        conexo[cfg] = (len(comps) == 1)
        isolado[cfg] = (len(arestas) == 0)
        maior[cfg] = max(len(c) for c in comps)
    return conexo, isolado, maior


TAB_CONEXO, TAB_ISOLADO, TAB_MAIOR = _tabela_conectividade()


def maior_componente(arestas, nos=None):
    """
    Número de USVs do maior grupo que permanece mutuamente alcançável.

    Vale 4 quando o swarm está íntegro, 3 quando uma unidade se destacou e as
    outras três seguem coordenadas, e 1 quando não resta enlace algum. É a
    métrica que gradua a negação entre a perda de conectividade e o silêncio
    completo.
    """
    return max(len(c) for c in componentes_conexas(arestas, nos))


def configuracoes_vetorizadas(rng, d_jammer, espacamento, freq, h_usv, h_jam,
                              eirp_jam, n, sigma_pos, sigma_proa_graus,
                              sigma_prop, penalidade=PENALIDADE_VARREDURA):
    """
    Executa n rodadas de uma vez e devolve (cfg, n_arestas).

    'cfg' é o índice de configuração de seis bits de cada rodada, com o qual se
    consultam TAB_CONEXO, TAB_ISOLADO e TAB_MAIOR. Concentrar aqui toda a
    física evita que as métricas de grafo dupliquem cálculo: quem quiser uma
    métrica nova consulta uma tabela, e não reimplementa o sorteio.

    Sorteia, por rodada: perturbação de proa, erro de manutenção de posição
    de cada USV e desvio de propagação em cada receptor.
    """
    a = espacamento / np.sqrt(2.0)
    base = np.array([[-a, 0.0], [0.0, -a], [0.0, a], [a, 0.0]])   # F, L, R, B

    proa = np.radians(rng.normal(0.0, sigma_proa_graus, size=n))
    cs, sn = np.cos(proa), np.sin(proa)
    # rotação de cada formação: (n,4,2)
    x0, y0 = base[:, 0], base[:, 1]
    px = np.outer(cs, x0) - np.outer(sn, y0)
    py = np.outer(sn, x0) + np.outer(cs, y0)
    pos = np.stack([px + d_jammer, py], axis=-1)
    pos = pos + rng.normal(0.0, sigma_pos, size=(n, 4, 2))

    # Interferência em cada USV
    d_j = np.linalg.norm(pos, axis=2)                      # (n,4)
    d_c = dist_cruzamento(h_jam, h_usv, freq)
    g = np.where(d_j <= d_c,
                 perda_espaco_livre(d_j, freq),
                 perda_dois_raios(d_j, h_jam, h_usv))
    j = eirp_jam + G_RX_USV - L_CABO + g + penalidade
    j = j + rng.normal(0.0, sigma_prop, size=(n, 4))

    # Estado de cada um dos seis enlaces
    cfg = np.zeros(n, dtype=np.int64)
    n_arestas = np.zeros(n, dtype=np.int16)
    for b, (i, k) in enumerate(IDX_PARES):
        d_enlace = np.linalg.norm(pos[:, i, :] - pos[:, k, :], axis=1)
        limiar = potencia_recebida_usv(d_enlace, freq) + LIMIAR_JS
        ativo = np.maximum(j[:, i], j[:, k]) < limiar
        cfg |= (ativo.astype(np.int64) << b)
        n_arestas += ativo.astype(np.int16)

    return cfg, n_arestas


def rodadas_vetorizadas(rng, d_jammer, espacamento, freq, h_usv, h_jam, eirp_jam,
                        n, sigma_pos, sigma_proa_graus, sigma_prop,
                        penalidade=PENALIDADE_VARREDURA):
    """
    Executa n rodadas e devolve (conexo, isolado, n_arestas), cada um como
    array de tamanho n. Envoltório de configuracoes_vetorizadas, mantido pela
    conveniência das chamadas já existentes.
    """
    cfg, n_arestas = configuracoes_vetorizadas(
        rng, d_jammer, espacamento, freq, h_usv, h_jam, eirp_jam, n,
        sigma_pos, sigma_proa_graus, sigma_prop, penalidade)
    return TAB_CONEXO[cfg], TAB_ISOLADO[cfg], n_arestas


def rodadas_estrutura(rng, d_jammer, espacamento, freq, h_usv, h_jam, eirp_jam,
                      n, sigma_pos, sigma_proa_graus, sigma_prop,
                      penalidade=PENALIDADE_VARREDURA):
    """
    Executa n rodadas e devolve (maior_componente, n_arestas).

    O tamanho da maior componente gradua a negação: 4 significa swarm íntegro,
    3 significa uma unidade destacada com as outras três ainda coordenadas,
    2 significa apenas uma dupla sobrevivente e 1 significa silêncio completo.
    """
    cfg, n_arestas = configuracoes_vetorizadas(
        rng, d_jammer, espacamento, freq, h_usv, h_jam, eirp_jam, n,
        sigma_pos, sigma_proa_graus, sigma_prop, penalidade)
    return TAB_MAIOR[cfg], n_arestas


if __name__ == "__main__":
    resumo_configuracao()
    print()
    ok = verifica_hervagault()
    print(f"\nVerificação: {'APROVADA' if ok else 'REPROVADA'}")
