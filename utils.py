import pandas as pd
import math

def sugerir_caminho(g, origem_id, destino_id, pesos=None, algoritmo="dijkstra"):
    """
    Busca o caminho de menor custo e retorna a lista de IDs das ARESTAS (epath).
    - Se 'pesos' não for passado, usa o atributo 'custo' direto do grafo.
    """
    algoritmo = algoritmo.lower()
    if algoritmo not in ["dijkstra", "bellman_ford", "auto"]:
        raise ValueError("Escolha entre 'dijkstra', 'bellman_ford' ou 'auto'")

    # Se não passarmos uma lista externa de pesos, ele lê o atributo 'custo' do grafo
    pesos_usados = "custo" if pesos is None else pesos

    caminho_arestas = g.get_shortest_paths(
        v=str(origem_id),
        to=str(destino_id),
        weights=pesos_usados if algoritmo != "auto" else None,
        mode="out",
        algorithm=algoritmo,
        output="epath"  # Retorna os IDs das arestas escolhidas!
    )[0]

    return caminho_arestas


def validar_caminho_no_tempo(g, caminho_arestas, horario_inicial):
    """
    Valida o caminho no tempo sem limites arbitrários:
    Para cada salto (u -> v) do caminho sugerido, avalia as arestas paralelas 
    disponíveis entre u e v e escolhe a que resulta na chegada mais cedo 
    (minimizando espera + tempo de viagem).
    """
    relogio_atual = pd.to_timedelta(horario_inicial)
    tolerancia = pd.to_timedelta(5, unit='s') # Apenas para arredondamento de float em segundos
    itinerario = []

    for passo, eid_sugerida in enumerate(caminho_arestas, 1):
        aresta_sugerida = g.es[eid_sugerida]
        u_idx = aresta_sugerida.source
        v_idx = aresta_sugerida.target

        # Pega todas as arestas paralelas que ligam u_idx -> v_idx no multigrafo
        arestas_uv = g.es.select(_source=u_idx, _target=v_idx)

        melhor_chegada = pd.Timedelta.max
        melhor_embarque = None
        melhor_custo = None
        melhor_espera = None
        melhor_eid = None

        # Testa qual das arestas entre u e v faz o passageiro chegar MAIS CEDO em v
        for aresta in arestas_uv:
            horarios_td = pd.to_timedelta(aresta['horarios'])
            horarios_possiveis = horarios_td[horarios_td >= (relogio_atual - tolerancia)]

            if len(horarios_possiveis) > 0:
                embarque = horarios_possiveis.min()
                # Se a tolerância de segundos pegou um horário exato, garante espera >= 0
                embarque_efetivo = max(relogio_atual, embarque)
                custo_min = float(aresta['custo'])
                chegada = embarque_efetivo + pd.to_timedelta(custo_min, unit='m')

                if chegada < melhor_chegada:
                    melhor_chegada = chegada
                    melhor_embarque = embarque
                    melhor_custo = custo_min
                    melhor_espera = max(0.0, (embarque - relogio_atual).total_seconds() / 60.0)
                    melhor_eid = aresta.index

        # Se NENHUMA aresta entre u e v tiver horário disponível daqui para frente -> Falhou!
        if melhor_eid is None:
            return False, eid_sugerida, None

        itinerario.append({
            'passo': passo,
            'aresta_id': melhor_eid,
            'de': g.vs[u_idx]['name'],
            'para': g.vs[v_idx]['name'],
            'chegada_parada': str(relogio_atual).split()[-1][:8],
            'embarque': str(melhor_embarque).split()[-1][:8],
            'espera_min': round(melhor_espera, 2),
            'custo_min': round(melhor_custo, 2),
            'chegada_proxima': str(melhor_chegada).split()[-1][:8]
        })

        relogio_atual = melhor_chegada

    tempo_total = relogio_atual - pd.to_timedelta(horario_inicial)
    return True, itinerario, tempo_total

def buscar_rota_iterativa(
    g, 
    origem_id, 
    destino_id, 
    horario_inicial, 
    algoritmo="dijkstra", 
    max_tentativas=30
    ):
    """
    Busca rotas de forma iterativa, penalizando no vetor de pesos as arestas 
    que geram tempo de espera ocioso, forçando o Dijkstra a buscar caminhos melhores.
    """
    # Inicializa os pesos com o custo físico base (trip_duration) de cada aresta
    pesos = list(g.es['custo'])
    
    melhor_itinerario = None
    menor_tempo_total = pd.Timedelta.max
    melhor_tentativa = 0

    for tentativa in range(1, max_tentativas + 1):
        # 1. Pede o caminho ao igraph usando os pesos correntes (com penalidades acumuladas)
        caminho_arestas = sugerir_caminho(
            g, origem_id, destino_id, pesos=pesos, algoritmo=algoritmo
        )

        # Se não houver caminho físico ou se todas as rotas viáveis foram bloqueadas
        if not caminho_arestas or any(math.isinf(pesos[eid]) for eid in caminho_arestas):
            break

        # 2. Valida se o caminho funciona no relógio real
        valido, resultado, tempo_total = validar_caminho_no_tempo(
            g, caminho_arestas, horario_inicial
        )

        if not valido:
            # Se falhou por falta total de horários, bloqueia o salto completo (u -> v)
            eid_falha = resultado
            u_idx = g.es[eid_falha].source
            v_idx = g.es[eid_falha].target
            for e in g.es.select(_source=u_idx, _target=v_idx):
                pesos[e.index] = float('inf')
            continue

        # 3. Guarda a rota se ela for a mais rápida encontrada até o momento
        if tempo_total < menor_tempo_total:
            menor_tempo_total = tempo_total
            melhor_itinerario = resultado
            melhor_tentativa = tentativa
            print(f"[Tentativa {tentativa}] Nova melhor rota encontrada! Tempo total: {tempo_total}")

        # 4. Penaliza de forma inteligente as arestas que geraram espera ociosa
        houve_penalizacao = False
        for trecho in resultado:
            espera = trecho['espera_min']
            
            # Se houve espera superior a 1 minuto, penalizamos a aresta proporcionalmente
            if espera > 1.0:
                eid = trecho['aresta_id']
                custo_fisico = float(g.es[eid]['custo'])
                
                # O novo peso passa a ser o tempo de viagem + o tempo que o passageiro ficou esperando
                novo_peso = custo_fisico + espera
                
                # Descobre os nós de origem e destino deste salto
                u_idx = g.es[eid].source
                v_idx = g.es[eid].target
                
                # Penaliza TODAS as arestas paralelas entre u_idx e v_idx
                for e in g.es.select(_source=u_idx, _target=v_idx):
                    if pesos[e.index] < novo_peso:
                        pesos[e.index] = novo_peso
                        houve_penalizacao = True

        # Se a rota válida passou sem nenhuma espera significativa, atingimos a solução ótima!
        if not houve_penalizacao:
            print(f"Rota ótima sem esperas excessivas consolidada na tentativa {tentativa}!")
            break

    if melhor_itinerario:
        print(f"\n[{algoritmo.upper()}] Melhor rota final na tentativa {melhor_tentativa} com tempo total de {menor_tempo_total}.")
        return melhor_itinerario, menor_tempo_total, melhor_tentativa
    else:
        print(f"[{algoritmo.upper()}] Nenhuma rota válida encontrada.")
        return None, None, max_tentativas