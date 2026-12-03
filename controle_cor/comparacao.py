"""Compara RGB e cinza com bootstrap de diferenças pareadas no teste."""

import argparse
import hashlib
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from analise_resultados.incerteza import indices_estratificados, intervalo
from categorias import SAIDA, escrever_csv, escrever_json, ler_csv, sha_arquivo, versoes
from categorias.experimento import conjuntos, contagens, f1_reamostrado
from .experimento import (
    CENARIOS, CONFIGURACAO, DESTINO as CINZA_RESULTADOS, DIVISOES_AVALIACAO,
    PREDICOES as CINZA_PREDICOES, _metricas_alvo,
)
from .referencia_rgb import RESULTADOS as RGB_RESULTADOS, carregar_protocolo, conferir_hash, preparar

DESTINO = CINZA_RESULTADOS.parent / 'comparacao'
METRICAS = ('f1', 'precisao', 'recall', 'especificidade', 'auc', 'acuracia')
CONFUSAO = ('vn', 'fp', 'fn', 'vp')
PRINCIPAIS = ('f1_original', 'f1_medio_transformados')
GRUPOS = ('especialistas_propria_categoria', 'especialistas_outra_categoria',
          'generalista', 'generalista_balanceado')
LIMITACOES = (
    'Comparação exploratória motivada pelos resultados anteriores e sem correção para múltiplas comparações.',
    'Os ICs são condicionais aos modelos ajustados e às imagens do teste CIFAKE.',
    'RGB e cinza têm 40 e 13 atributos. A remoção de informação cromática coincide com a mudança de dimensionalidade.',
    'Cenários da mesma imagem são dependentes e são reamostrados em conjunto.',
)


def alinhar_grupo(ids, classes, ids_esperados, classes_esperadas):
    if ids.ndim != 1 or len(ids) != len(set(ids)) or set(ids) != set(ids_esperados):
        raise ValueError('IDs ausentes, duplicados ou incompatíveis com a categoria e a partição')
    por_id = {identificador: i for i, identificador in enumerate(ids)}
    ordem = np.array([por_id[i] for i in ids_esperados])
    if classes is not None and (classes.shape != ids.shape or not np.array_equal(classes[ordem], classes_esperadas)):
        raise ValueError('Classes reais divergem do manifesto')
    return ordem


def carregar_predicoes(caminho, relatorio, metas, nomes):
    if tuple(relatorio['cenarios']) != CENARIOS:
        raise ValueError('Ordem dos cenários divergente no relatório')
    conferir_hash(caminho, relatorio['predicoes_sha256'])
    saida = {}
    with np.load(caminho, allow_pickle=False) as dados:
        if len(dados.files) != len(set(dados.files)):
            raise ValueError('Chaves duplicadas no NPZ')
        if (('cenarios' in dados and tuple(dados['cenarios']) != CENARIOS)
                or ('predicoes_individuais' in relatorio and 'cenarios' not in dados)):
            raise ValueError('Ordem dos cenários divergente no NPZ')
        for (c, d), (ids, y) in metas.items():
            base = f'{c}__{d}'
            if f'{base}__image_id' not in dados:
                raise ValueError(f'IDs ausentes: {base}')
            ids_npz = dados[f'{base}__image_id']
            classes = dados.get(f'{base}__y')
            if classes is None and 'predicoes_individuais' in relatorio:
                raise ValueError(f'Classes reais ausentes: {base}')
            ordem = alinhar_grupo(ids_npz, classes, ids, y)
            for n in nomes:
                chave = f'{n}__{CONFIGURACAO}__{d}__{c}'
                if any(f'{chave}__{sufixo}' not in dados for sufixo in ('p', 'classe')):
                    raise ValueError(f'Predições ausentes: {chave}')
                p, pred = dados[f'{chave}__p'], dados[f'{chave}__classe']
                if p.shape != (len(ordem), len(CENARIOS)) or pred.shape != p.shape:
                    raise ValueError(f'Dimensão divergente em {chave}')
                if (not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
                        or not np.isin(pred, (0, 1)).all()
                        or np.any((np.abs(p - .5) > 1e-12) & (pred != (p > .5)))):
                    raise ValueError(f'Probabilidades ou classes inválidas: {chave}')
                saida[n, c, d] = p[ordem], pred[ordem]
    return saida


def validar_treinos(meta, cfg, params, registros, mascaras, hash_manifesto):
    for rel in registros:
        if (rel['manifesto_sha256'] != hash_manifesto or rel['hiperparametros'] != params
                or rel.get('configuracao_conjuntos', rel['configuracao']) != cfg):
            raise ValueError('Protocolo de treino incompatível')
        for nome, mascara in mascaras.items():
            info = rel['modelos'].get(nome) or rel['modelos'][f'{nome}__{CONFIGURACAO}']
            ids = meta['image_id'][mascara]
            if (len(ids) != info['imagens_treino'] or len(ids) * len(CENARIOS) != info['instancias_treino']
                    or np.any(meta['divisao'][mascara] != 'treino')):
                raise ValueError(f'Composição de treino divergente: {nome}')
            esperado = hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()
            if 'ids_treino_sha256' in info and esperado != info['ids_treino_sha256']:
                raise ValueError(f'IDs de treino divergentes: {nome}')


def diferencas(rgb, cinza, campos):
    return {f'{prefixo}_{k}': valor for k in campos
            for prefixo, valor in (('rgb', rgb[k]), ('cinza', cinza[k]), ('dif', cinza[k] - rgb[k]))}


def bootstrap_f1(y, rgb, cinza, n, seed):
    W = contagens(indices_estratificados(y, n, seed=seed), len(y))
    f1 = f1_reamostrado(y, np.column_stack((rgb, cinza)), W)
    return np.split(f1, 2, axis=1)


def _estimativas(linhas, resumo):
    transformados = linhas[1:]
    return {**{k: resumo[k] for k in (*PRINCIPAIS, 'pior_f1', 'maior_queda_f1')},
            **{f'{k}_medio_transformados': float(np.mean([r[k] for r in transformados])) for k in METRICAS if k != 'f1'},
            **{f'{k}_total_transformados': sum(r[k] for r in transformados) for k in CONFUSAO}}


def _valor_ic(a, b, delta):
    lo, hi = intervalo(delta)
    return {'rgb': a, 'cinza': b, 'diferenca': b - a, 'ic_inf': lo, 'ic_sup': hi}


def medias_agregadas(estimativas, series, categorias):
    propria = [(f'especialista_{c}', c) for c in categorias]
    outras = [(f'especialista_{a}', c) for c in categorias for a in categorias if a != c]
    grupos = dict(zip(GRUPOS, (propria, outras, [('generalista', c) for c in categorias],
                              [('generalista_balanceado', c) for c in categorias])))
    linhas = []
    for metrica in PRINCIPAIS:
        def agregar(chaves):
            return tuple(np.mean([estimativas[n, c][f'{rep}_{metrica}'] for n, c in chaves]).item()
                         for rep in ('rgb', 'cinza')) + (np.mean([series[n, c, metrica] for n, c in chaves], axis=0),)

        medias = {g: agregar(chaves) for g, chaves in grupos.items()}
        medias['perda_transferencia'] = tuple(a - b for a, b in zip(medias[GRUPOS[0]], medias[GRUPOS[1]]))
        linhas.extend(dict(grupo=g, metrica=metrica, **_valor_ic(*valores)) for g, valores in medias.items())
    return linhas


def analisar(metas, rgb, cinza, categorias, nomes, *, n, seed, amostra=None):
    tabelas_cenario, resumos = [], []
    series, teste = {}, {}
    for k, c in enumerate(categorias):
        for d in DIVISOES_AVALIACAO:
            _, y = metas[c, d]
            idx = np.arange(len(y)) if amostra is None else np.sort(np.concatenate(
                [np.flatnonzero(y == classe)[:amostra] for classe in (0, 1)]))
            p_rgb, p_cinza = [], []
            for nome in nomes:
                chave = nome, c, d
                a, b = [(p[idx], pclass[idx]) for p, pclass in (rgb[chave], cinza[chave])]
                info = {'treino': nome, 'categoria': c, 'divisao': d}
                la, sa = _metricas_alvo(info, y[idx], *a)
                lb, sb = _metricas_alvo(info, y[idx], *b)
                tabelas_cenario.extend(dict(info, cenario=r['cenario'], n=r['n'],
                                            **diferencas(r, s, (*METRICAS, *CONFUSAO)))
                                       for r, s in zip(la, lb, strict=True))
                ea, eb = _estimativas(la, sa), _estimativas(lb, sb)
                resumo = dict(info, rgb_pior_cenario=sa['pior_cenario'], cinza_pior_cenario=sb['pior_cenario'],
                              **diferencas(ea, eb, ea))
                resumos.append(resumo)
                if d == 'teste':
                    teste[nome, c] = resumo
                    p_rgb.append(a[1])
                    p_cinza.append(b[1])
            if d == 'teste':
                f_rgb, f_cinza = bootstrap_f1(y[idx], np.column_stack(p_rgb), np.column_stack(p_cinza), n, [seed, k])
                for j, nome in enumerate(nomes):
                    i = j * len(CENARIOS)
                    series[nome, c, PRINCIPAIS[0]] = f_cinza[:, i] - f_rgb[:, i]
                    series[nome, c, PRINCIPAIS[1]] = f_cinza[:, i+1:i+len(CENARIOS)].mean(axis=1) - f_rgb[:, i+1:i+len(CENARIOS)].mean(axis=1)
    pareadas = []
    for (nome, c), r in teste.items():
        linha = {'treino': nome, 'categoria': c}
        for m in PRINCIPAIS:
            linha.update({f'{m}_{k}': v for k, v in
                          _valor_ic(r[f'rgb_{m}'], r[f'cinza_{m}'], series[nome, c, m]).items()})
        pareadas.append(linha)
    matriz = [dict(treino=nome, representacao=rep, **{c: teste[nome, c][f'{rep}_f1_medio_transformados'] for c in categorias})
              for rep in ('rgb', 'cinza', 'dif') for nome in nomes]
    return tabelas_cenario, resumos, pareadas, medias_agregadas(teste, series, categorias), matriz


def reconciliar_rgb(linhas, nomes):
    originais = {}
    for d in DIVISOES_AVALIACAO:
        for r in ler_csv(SAIDA / f'experimento/metricas_{d}.csv'):
            if r['treino'] in nomes and r['configuracao'] == CONFIGURACAO:
                chave = r['treino'], r['categoria_avaliada'], d, r['cenario']
                if chave in originais:
                    raise ValueError('Linha RGB publicada duplicada')
                originais[chave] = r
    comparacao = []
    for r in linhas:
        chave = tuple(r[k] for k in ('treino', 'categoria', 'divisao', 'cenario'))
        original = originais.pop(chave)
        if r['n'] != int(original['n']):
            raise ValueError(f'Tamanho publicado divergente: {chave}')
        a = {k: (int(original[k]) if k in CONFUSAO else float(original[k])) for k in (*METRICAS, *CONFUSAO)}
        b = {k: r[f'rgb_{k}'] for k in a}
        comparacao.append(dict(zip(('treino', 'categoria', 'divisao', 'cenario'), chave),
                              **{f'{rotulo}_{k}': v for k in a for rotulo, v in
                                 (('publicado', a[k]), ('referencia', b[k]), ('dif', b[k] - a[k]))}))
    if originais:
        raise ValueError('Faltam linhas para reconciliar os resultados publicados')
    return comparacao


def _extremos(resumos):
    teste = [r for r in resumos if r['divisao'] == 'teste']
    transferencias = [r for r in teste if r['treino'].startswith('especialista_')
                      and r['treino'] != f"especialista_{r['categoria']}"]
    melhor = max(teste, key=lambda r: r['dif_f1_medio_transformados'])
    pior = min(teste, key=lambda r: r['dif_f1_medio_transformados'])
    maior_transferencia = max(transferencias, key=lambda r: r['dif_f1_medio_transformados'])
    return melhor, pior, maior_transferencia, transferencias


def _sintese(caminho, rel, agregados, extremos):
    melhor, pior, transferencia, pares = extremos
    linhas = ['# Controle de cor e comparação pareada', '',
              f"Referência RGB usada nesta comparação: `{rel['referencia_rgb']['procedencia']}`.", '',
              'F1 médio nos seis cenários transformados. As diferenças seguem cinza menos RGB.',
              '', '| Grupo | RGB | Cinza | Diferença | IC 95% |', '| --- | ---: | ---: | ---: | --- |']
    for r in agregados:
        if r['metrica'] == 'f1_medio_transformados':
            linhas.append(f"| {r['grupo']} | {r['rgb']:.4f} | {r['cinza']:.4f} | {r['diferenca']:+.4f} | "
                          f"[{r['ic_inf']:+.4f}, {r['ic_sup']:+.4f}] |")
    linhas += ['', 'A perda de transferência é o F1 médio dos especialistas na própria categoria menos o F1 médio fora dela.',
               '', '| Caso | Treino | Teste | Δ F1 médio | Δ recall | Δ especificidade | Δ FP | Δ FN |',
               '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    casos = [('Maior ganho', melhor), ('Maior perda', pior)]
    if transferencia is not melhor:
        casos.append(('Maior ganho em transferência', transferencia))
    for rotulo, r in casos:
        linhas.append(f"| {rotulo} | {r['treino']} | {r['categoria']} | {r['dif_f1_medio_transformados']:+.4f} | "
                      f"{r['dif_recall_medio_transformados']:+.4f} | {r['dif_especificidade_medio_transformados']:+.4f} | "
                      f"{r['dif_fp_total_transformados']:+d} | {r['dif_fn_total_transformados']:+d} |")
    ganhos = [r for r in pares if r['dif_f1_medio_transformados'] > 0]
    troca = sum(r['dif_recall_medio_transformados'] > 0 and r['dif_especificidade_medio_transformados'] < 0 for r in ganhos)
    linhas += ['', f'Em {len(ganhos)} de {len(pares)} transferências entre especialistas o F1 aumentou. '
               f'Dessas, {troca} tiveram recall maior e especificidade menor. FP e FN somam ocorrências '
               'por cenário e podem contar a mesma imagem mais de uma vez.', '', '## Limitações', '',
               *[f'- {s}' for s in rel['limitacoes']]]
    if 'reconciliacao_rgb' in rel:
        v = rel['reconciliacao_rgb']
        linhas += ['', f"Nos resultados publicados de RGB, a maior diferença absoluta de F1 por cenário em relação "
                   f"à referência usada foi {v['max_abs_dif_f1_cenario']:.6f}. "
                   f"A maior diferença em F1 médio transformado no teste foi {v['max_abs_dif_f1_medio_teste']:.6f}."]
    caminho.write_text('\n'.join(linhas) + '\n', encoding='utf-8')


def executar(destino=DESTINO, amostra=None):
    from .figuras import gerar_figuras

    if destino.exists():
        raise FileExistsError(f'Saída já existe: {destino}')
    if amostra is not None and amostra < 1:
        raise ValueError('A amostra por classe deve ser positiva')
    inicio = perf_counter()
    meta, cfg, params, origem, publicado, rel_cinza = carregar_protocolo()
    arquivo_rgb, rel_rgb = preparar(meta, cfg, params, origem, publicado, rel_cinza)
    categorias, mascaras, _ = conjuntos(meta, cfg)
    validar_treinos(meta, cfg, params, (rel_cinza, rel_rgb), mascaras, origem['manifesto_sha256'])
    nomes = list(mascaras)
    metas = {}
    for c in categorias:
        for d in DIVISOES_AVALIACAO:
            mascara = (meta['categoria'] == c) & (meta['divisao'] == d)
            metas[c, d] = meta['image_id'][mascara], meta['y'][mascara]
    rgb = carregar_predicoes(arquivo_rgb, rel_rgb, metas, nomes)
    cinza = carregar_predicoes(CINZA_PREDICOES, rel_cinza, metas, nomes)
    total = sum(p.size for p, _ in rgb.values())
    if total != 313950 or total != sum(p.size for p, _ in cinza.values()) or total != rel_cinza['predicoes_individuais']:
        raise ValueError('Total de predições incompatível')
    n = cfg['reamostragens_bootstrap'] if amostra is None else 200
    inicio_analise = perf_counter()
    cenarios, resumos, pareadas, agregados, matriz = analisar(
        metas, rgb, cinza, categorias, nomes, n=n, seed=cfg['seed'], amostra=amostra)
    tempo_analise = perf_counter() - inicio_analise
    extremos = _extremos(resumos)
    tabelas = {'metricas_cenario.csv': cenarios, 'resumo.csv': resumos, 'comparacoes_pareadas.csv': pareadas,
               'agregados.csv': agregados, 'matriz_transferencia.csv': matriz}
    rel = {**origem, 'configuracao': cfg, 'hiperparametros': params, 'cenarios': list(CENARIOS),
           'referencia_rgb': {'procedencia': rel_rgb['procedencia'], 'predicoes': arquivo_rgb.as_posix(),
                              'sha256': rel_rgb['predicoes_sha256'], 'versoes': rel_rgb['versoes'],
                              **{k: rel_rgb[k] for k in ('caracteristicas_rgb', 'versoes_inferencia') if k in rel_rgb}},
           'versoes_rgb_publicado': publicado['versoes'], 'versoes_cinza': rel_cinza['versoes'],
           'predicoes_cinza_sha256': rel_cinza['predicoes_sha256'],
           'relatorio_cinza_sha256': sha_arquivo(CINZA_RESULTADOS / 'relatorio.json'),
           'avaliacao_por_representacao': total, 'combinacoes': len(cenarios),
           'bootstrap': {'n': n, 'seed': cfg['seed'], 'ic': 'percentis 2,5% e 97,5%',
                         'unidade': 'imagem de origem', 'estratos': 'classe, dentro de categoria',
                         'seed_por_categoria': '[seed, índice da categoria em ordem alfabética]'},
           'amostra_por_classe': amostra, 'comparacoes_principais': len(pareadas),
           'metrica_principal': PRINCIPAIS[1], 'sinal': 'cinza menos RGB', 'agregados': agregados,
           'agregacao': 'Média simples dos pares modelo/categoria em cada grupo.',
           'limitacoes': list(LIMITACOES), 'tempo_analise_segundos': tempo_analise, 'versoes': versoes()}
    if rel_rgb['procedencia'] == 'novo_treino_mesmo_ambiente':
        rel['limitacoes'].append('A referência RGB foi ajustada novamente no ambiente da etapa 8.2. '
                                'O RGB publicado foi executado com outras versões de dependências.')
        rel['referencia_rgb']['relatorio_treino_sha256'] = sha_arquivo(RGB_RESULTADOS / 'experimento/relatorio.json')
    else:
        rel['limitacoes'].append('Os IDs de treino do RGB congelado foram inferidos do manifesto, da configuração e das contagens registradas.')
    if amostra is None:
        reconciliacao = reconciliar_rgb(cenarios, nomes)
        if rel_rgb['procedencia'] == 'predicoes_originais' and any(
                abs(r['dif_f1']) > 1e-12 or any(r[f'dif_{k}'] for k in CONFUSAO) for r in reconciliacao):
            raise ValueError('As predições RGB originais divergem do F1 ou da matriz de confusão publicada')
        tabelas['reconciliacao_rgb.csv'] = reconciliacao
        dif_medias = [np.mean([r['dif_f1'] for r in reconciliacao if r['treino'] == t and r['categoria'] == c
                              and r['divisao'] == 'teste' and r['cenario'] != 'original'])
                      for t in nomes for c in categorias]
        rel['reconciliacao_rgb'] = {'max_abs_dif_f1_cenario': max(abs(r['dif_f1']) for r in reconciliacao),
                                   'max_abs_dif_f1_medio_teste': float(max(map(abs, dif_medias))),
                                   'linhas': len(reconciliacao)}
    destino.mkdir(parents=True)
    with ExitStack() as desfazer:
        desfazer.callback(shutil.rmtree, destino)
        for arquivo, linhas in tabelas.items():
            escrever_csv(destino / arquivo, linhas)
        _sintese(destino / 'sintese.md', rel, agregados, extremos)
        gerar_figuras(destino / 'figuras', categorias, nomes, matriz, pareadas, agregados, cenarios, extremos[:3],
                      GRUPOS, PRINCIPAIS)
        rel['artefatos_sha256'] = {p.relative_to(destino).as_posix(): sha_arquivo(p)
                                  for p in sorted(destino.rglob('*')) if p.is_file()}
        rel['tempo_total_segundos'] = perf_counter() - inicio
        escrever_json(destino / 'relatorio.json', rel)
        desfazer.pop_all()
    return rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--amostra-por-classe', type=int)
    args = parser.parse_args()
    destino = DESTINO if args.amostra_por_classe is None else Path('.cache/controle_cor/comparacao_amostra')
    rel = executar(destino, args.amostra_por_classe)
    print(f"{rel['comparacoes_principais']} comparações, {rel['bootstrap']['n']} reamostragens, "
          f"{rel['tempo_total_segundos']:.1f} s", flush=True)


if __name__ == '__main__':
    main()
