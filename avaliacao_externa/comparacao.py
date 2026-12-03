"""Análise pareada do GenImage e referências descritivas do CIFAKE congelado."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from analise_resultados.incerteza import indices_estratificados, intervalo
from avaliacao_externa.auditar import RELATORIOS, gravar_csv, ler_csv, ler_json
from avaliacao_externa.caracteristicas import COMBINACOES, EXTRATORES, carregar_manifesto
from avaliacao_externa.experimento import (
    GENERALISTAS, MODELOS, RECORTES, SAIDA, carregar_predicoes, mascara, salvar_json,
)
from categorias import sha_arquivo
from categorias.experimento import contagens, f1_reamostrado
from experimentos.transformacoes import CENARIOS


N = 10_000
SEED = 42
CORES = tuple(EXTRATORES)
PARES = (('A', 'B'), ('A', 'C'), ('A', 'D'), ('C', 'D'))
BASES_ATRIBUTOS = ('A', 'C', 'D')
ETAPA_8 = Path('resultados/controle_cor/comparacao/agregados.csv')


def indices_bootstrap(y, particoes=None, *, n=N, seed=SEED):
    if particoes is None:
        return indices_estratificados(y, n=n, seed=seed)
    rng = np.random.default_rng(seed)
    grupos = [np.flatnonzero((particoes == p) & (y == c))
              for p in np.unique(particoes) for c in (0, 1)]
    if not all(g.size for g in grupos) or sum(g.size for g in grupos) != len(y):
        raise ValueError('Estratos de classe e partição inválidos.')
    return np.concatenate([rng.choice(g, size=(n, len(g)), replace=True) for g in grupos], axis=1)


def contrastes():
    for cor in CORES:
        for nome in GENERALISTAS:
            for a, b in PARES:
                yield 'condicao', (cor, nome, a), (cor, nome, b), 'f1_base'
            yield 'condicao', (cor, nome, 'A'), (cor, nome, 'B'), 'f1_medio_transformado'
    for nome in GENERALISTAS:
        for cond in 'ABCD':
            a, b = ('RGB', nome, cond), ('cinza', nome, cond)
            yield 'representacao', a, b, 'f1_base'
            if cond in 'AB':
                yield 'representacao', a, b, 'f1_medio_transformado'


def bootstrap(y, particoes, previstos, *, n=N):
    chaves = [(cor, nome, c, s) for cor in CORES for nome in GENERALISTAS
              for c, s in COMBINACOES]
    tabela = []
    for recorte in RECORTES:
        idx = mascara(recorte, particoes)
        real = y[idx]
        original = np.column_stack([previstos[k][idx] for k in chaves])
        indices = indices_bootstrap(real, particoes[idx] if recorte == 'completa' else None, n=n)
        W = contagens(indices, len(real))
        with threadpool_limits(limits=1, user_api='blas'):
            amostras = dict(zip(chaves, f1_reamostrado(real, original, W).T))
            pontos = dict(zip(chaves, f1_reamostrado(real, original, np.ones((1, len(real)),
                                                                            dtype=np.float32))[0]))
        for tipo, a, b, metrica in contrastes():
            cenarios = ('original',) if metrica == 'f1_base' else CENARIOS[1:]
            va = np.mean([pontos[(*a, s)] for s in cenarios])
            vb = np.mean([pontos[(*b, s)] for s in cenarios])
            delta = np.mean([amostras[(*b, s)] - amostras[(*a, s)] for s in cenarios], axis=0)
            lo, hi = intervalo(delta)
            tabela.append(dict(recorte=recorte, tipo=tipo, modelo=a[1], metrica=metrica,
                               representacao_a=a[0], condicao_a=a[2], representacao_b=b[0],
                               condicao_b=b[2], valor_a=va, valor_b=vb, diferenca=vb - va,
                               ic_inf=lo, ic_sup=hi, n=len(real)))
    return tabela


def comparar_cifake(metricas, robustez):
    fonte = {(r['grupo'], r['metrica']): r for r in ler_csv(ETAPA_8)}
    saida = []
    for tabela, medida, campo in ((metricas, 'f1_original', 'f1'),
                                 (robustez, 'f1_medio_transformados', 'f1_medio_transformado')):
        for r in tabela:
            if r['modelo'] not in GENERALISTAS or r.get('cenario', 'original') != 'original':
                continue
            cor = r['representacao']
            cifake = float(fonte[r['modelo'], medida][cor.lower()])
            genimage = float(r[campo])
            saida.append(dict(recorte=r['recorte'], modelo=r['modelo'], representacao=cor,
                              condicao=r['condicao'], medida=medida, cifake=cifake,
                              genimage=genimage, genimage_menos_cifake=genimage - cifake))
    return saida


def quantis(cor, valores, grupo, fonte, contraste, nomes):
    q1, mediana, q3 = np.quantile(valores, (0.25, 0.5, 0.75), axis=0)
    return [dict(representacao=cor, fonte=fonte, comparacao=contraste, grupo=grupo,
                 atributo=nome, n=len(valores), q1=a, mediana=b, q3=c, iqr=c - a)
            for nome, a, b, c in zip(nomes, q1, mediana, q3)]


def distrib_cifake(cor, nomes):
    caminho = RELATORIOS[cor].parent.parent / 'caracteristicas.json'
    if not caminho.is_file():
        return [], {'estado': 'relatório ausente', 'relatorio': caminho.as_posix()}
    extracao = ler_json(caminho)
    arquivo = Path(extracao['arquivo'])
    relatorio = ler_json(RELATORIOS[cor])
    if (not arquivo.is_file() or sha_arquivo(arquivo) != extracao['arquivo_sha256']
            or extracao['arquivo_sha256'] != relatorio['caracteristicas_sha256']
            or sha_arquivo(caminho) != relatorio['relatorio_extracao_sha256']):
        return [], {'estado': 'arquivo ausente ou hash divergente', 'arquivo': arquivo.as_posix()}
    with np.load(arquivo, allow_pickle=False) as dados:
        if (dados['nomes'].tolist() != list(nomes) or dados['cenarios'].tolist() != list(CENARIOS)
                or list(dados['X'].shape) != relatorio['forma_caracteristicas']):
            raise ValueError(f'Esquema CIFAKE divergente: {arquivo}')
        treino = dados['divisao'] == 'treino'
        classe = dados['classe'][treino]
        base = dados['X'][treino, 0, :]
    linhas = []
    for grupo, idx in (('todas', np.ones(len(classe), dtype=bool)), ('REAL', classe == 0),
                       ('FAKE', classe == 1)):
        linhas.extend(quantis(cor, base[idx], grupo, 'CIFAKE', 'treino_base', nomes))
    return linhas, dict(estado='verificado', arquivo=arquivo.as_posix(), n=len(base),
                        sha256=extracao['arquivo_sha256'])


def atributos(arquivo, linhas):
    tabela, diferencas, referencias = [], [], {}
    y = np.array([r['classe'] for r in linhas])
    with np.load(arquivo, allow_pickle=False) as dados:
        if (dados['image_id'].tolist() != [r['image_id'] for r in linhas]
                or [tuple(a) for a in dados['combinacoes'].tolist()] != list(COMBINACOES)):
            raise ValueError('Matriz de atributos desalinhada.')
        for cor, extrator in EXTRATORES.items():
            nomes = extrator.NOMES
            X = dados[cor]
            coluna_nomes = 'nomes_rgb' if cor == 'RGB' else 'nomes_cinza'
            if (X.shape != (len(y), len(COMBINACOES), len(nomes)) or not np.isfinite(X).all()
                    or dados[coluna_nomes].tolist() != list(nomes)):
                raise ValueError(f'Atributos inválidos: {cor}')
            bases = {c: X[:, COMBINACOES.index((c, 'original'))] for c in BASES_ATRIBUTOS}
            for grupo, idx in (('todas', np.ones(len(y), dtype=bool)), ('REAL', y == 'REAL'),
                               ('FAKE', y == 'FAKE')):
                for c, valores in bases.items():
                    tabela.extend(quantis(cor, valores[idx], grupo, 'GenImage', c, nomes))
                for a, b in (('A', 'C'), ('A', 'D'), ('C', 'D')):
                    diferencas.extend(quantis(cor, (bases[b] - bases[a])[idx], grupo, 'GenImage',
                                             f'{b}-{a}', nomes))
            ref, metadados = distrib_cifake(cor, nomes)
            tabela.extend(ref)
            referencias[cor] = metadados
    return tabela, diferencas, referencias


def transicoes(y, particoes, previstos):
    tabela = []
    for recorte in RECORTES:
        for cor, nome in MODELOS:
            for a, b in PARES:
                x, z = [previstos[cor, nome, c, 'original'] for c in (a, b)]
                for classe, erro in ((0, 'FP'), (1, 'FN')):
                    idx = mascara(recorte, particoes) & (y == classe)
                    antes, depois = x[idx] != classe, z[idx] != classe
                    tabela.append(dict(recorte=recorte, representacao=cor, modelo=nome,
                                       condicao_a=a, condicao_b=b, erro=erro,
                                       mantidos=int((antes & depois).sum()),
                                       corrigidos=int((antes & ~depois).sum()),
                                       novos=int((~antes & depois).sum())))
    return tabela


def executar(origem=SAIDA, destino=None):
    inicio = perf_counter()
    destino = destino or origem / 'analise'
    if destino.exists():
        raise FileExistsError(f'Destino já existe: {destino}')
    relatorio = ler_json(origem / 'relatorio.json')
    if relatorio['smoke']:
        raise ValueError('A análise final exige a execução completa.')
    pacote = Path(relatorio['caracteristicas_arquivo'])
    hashes = relatorio['tabelas_sha256']
    if (sha_arquivo(pacote) != relatorio['caracteristicas_sha256']
            or any(sha_arquivo(origem / p) != h for p, h in hashes.items())):
        raise ValueError('Artefatos da inferência divergentes do relatório.')
    linhas = carregar_manifesto()
    y, particoes, previstos, _ = carregar_predicoes(origem / 'predicoes.csv', linhas)
    t = perf_counter()
    pareadas = bootstrap(y, particoes, previstos)
    tempo_bootstrap = perf_counter() - t
    t = perf_counter()
    distribuicoes, deltas, fontes = atributos(pacote, linhas)
    tempo_atributos = perf_counter() - t
    metricas = ler_csv(origem / 'metricas.csv')
    robustez = ler_csv(origem / 'robustez.csv')
    cifake = comparar_cifake(metricas, robustez)
    tabelas = {'bootstrap.csv': pareadas, 'cifake_genimage.csv': cifake,
               'distribuicoes_atributos.csv': distribuicoes, 'deltas_atributos.csv': deltas,
               'transicoes_erros.csv': transicoes(y, particoes, previstos)}
    destino.mkdir(parents=True)
    for nome, tabela in tabelas.items():
        gravar_csv(destino / nome, tabela, tuple(tabela[0]))
    from avaliacao_externa.figuras import gerar_figuras, escrever_sintese
    t = perf_counter()
    gerar_figuras(destino / 'figuras', metricas, pareadas, cifake, distribuicoes)
    escrever_sintese(destino / 'sintese.md', metricas, robustez, pareadas, cifake, deltas, fontes)
    resumo = dict(
        estado='concluido', relatorio_inferencia_sha256=sha_arquivo(origem / 'relatorio.json'),
        fonte_metricas_cifake=ETAPA_8.as_posix(), fonte_metricas_cifake_sha256=sha_arquivo(ETAPA_8),
        fontes_atributos_cifake=fontes,
        bootstrap=dict(n=N, seed=SEED, intervalo='percentis 2,5% e 97,5% das diferenças',
                       unidade='imagem de origem', completa='partição oficial × classe',
                       por_particao='classe', ajuste_multiplicidade=False),
        contagens={nome: len(tabela) for nome, tabela in tabelas.items()},
        sha256={p.relative_to(destino).as_posix(): sha_arquivo(p)
                for p in sorted(destino.rglob('*')) if p.is_file()},
        tempos_segundos=dict(bootstrap=tempo_bootstrap, atributos=tempo_atributos,
                             figuras_e_sintese=perf_counter() - t, total=perf_counter() - inicio),
        limitacoes=['Comparações exploratórias, condicionais à amostra e aos modelos.',
                    'CIFAKE pondera categorias igualmente e não é pareado ao GenImage.',
                    'C e D estão fora da escala de treinamento.'],
    )
    salvar_json(destino / 'relatorio.json', resumo)
    print(resumo['tempos_segundos'])
    return resumo


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origem', type=Path, default=SAIDA)
    parser.add_argument('--destino', type=Path)
    args = parser.parse_args()
    executar(args.origem, args.destino)
