"""Especialistas, generalistas e transferência entre categorias no CIFAKE.

Treinos (todos com os hiperparâmetros congelados de ``random_forest`` em config.yaml):
- ``especialista_<categoria>``: 9.000 imagens de treino da categoria;
- ``generalista``: a união dos treinos das três categorias (27.000 imagens);
- ``generalista_balanceado``: 1.500 imagens por classe de cada categoria
  (9.000 no total, o mesmo tamanho de um especialista);
- ``curva_<categoria>_<n>``: subconjuntos aninhados do treino da categoria,
  avaliados só no teste da própria categoria.

Cada treino gera as dez configurações do estudo piloto (cinco representações,
com e sem aumento de dados). Os modelos principais são avaliados na validação
e no teste de cada categoria, nos sete cenários de transformação. O bootstrap
estratificado por classe e pareado por imagem usa o teste de cada categoria;
as categorias recebem reamostragens independentes.
"""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from analise_resultados.incerteza import indices_estratificados, intervalo
from experimentos.transformacoes import CENARIOS
from treinamento.avaliar import metricas
from . import (SAIDA, DERIVADOS, MODELOS, MANIFESTO, carregar_config, escrever_csv, escrever_json,
               ler_csv, sha_arquivo, versoes)
from .caracteristicas import ARQUIVO as CARACTERISTICAS, NOMES

DESTINO = SAIDA / 'experimento'
PREDICOES = DERIVADOS / 'predicoes.npz'
BASES = (('espacial', False), ('espectral', False), ('hibrido', False), ('espectral', True), ('hibrido', True))
ABORDAGENS = (('espacial_aumentado', 'hibrido_aumentado'),
              ('espacial_aumentado', 'hibrido_aumentado_ampliado'),
              ('hibrido_aumentado', 'hibrido_aumentado_ampliado'))


def configuracoes():
    """Os dez nomes do estudo piloto, por exemplo ``hibrido_aumentado_ampliado``."""
    return [f'{base}_{regime}' + ('_ampliado' if ampliado else '')
            for base, ampliado in BASES for regime in ('original', 'aumentado')]


def colunas(config):
    base, ampliado = config.split('_')[0], config.endswith('_ampliado')
    fim = 48 if ampliado else 43
    if base == 'espacial':
        return slice(0, 40)
    return slice(40, fim) if base == 'espectral' else slice(0, fim)


def com_aumento(config):
    return config.split('_')[1] == 'aumentado'


def matriz_treino(X, y, idx, config, *, atributos=None):
    """Linhas de treino: só o cenário original ou os sete cenários de cada imagem."""
    cols = colunas(config) if atributos is None else atributos
    if com_aumento(config):
        return X[idx][:, :, cols].reshape(len(idx) * len(CENARIOS), -1), np.repeat(y[idx], len(CENARIOS))
    return X[idx, 0, cols], y[idx]


def prever(modelo, X, idx, config, *, atributos=None):
    """Probabilidade de FAKE e classe prevista (mesma regra de ``predict``) por imagem e cenário."""
    if list(modelo.classes_) != [0, 1]:
        raise ValueError('Classes inesperadas no modelo')
    cols = colunas(config) if atributos is None else atributos
    proba = modelo.predict_proba(X[idx][:, :, cols].reshape(len(idx) * len(CENARIOS), -1))
    forma = (len(idx), len(CENARIOS))
    return proba[:, 1].reshape(forma), proba.argmax(axis=1).reshape(forma).astype(np.int8)


def contagens(indices, n, bloco=500):
    """Converte índices reamostrados (B x n) em contagens por imagem (B x n)."""
    W = np.zeros((len(indices), n), dtype=np.float32)
    for i in range(0, len(indices), bloco):
        parte = indices[i:i + bloco]
        plano = (np.arange(len(parte))[:, None] * n + parte).ravel()
        W[i:i + len(parte)] = np.bincount(plano, minlength=len(parte) * n).reshape(len(parte), n)
    return W


def f1_reamostrado(y, previsoes, W):
    """F1 de cada reamostragem para previsões (n x K); igual a ``metricas_amostras``.

    As contagens são somas de inteiros pequenos, exatas em float32; a divisão é feita em float64.
    """
    y = np.asarray(y)[:, None]
    p = np.asarray(previsoes)
    tp = (W @ ((y == 1) & (p == 1)).astype(np.float32)).astype(np.float64)
    fp = (W @ ((y == 0) & (p == 1)).astype(np.float32)).astype(np.float64)
    fn = (W @ ((y == 1) & (p == 0)).astype(np.float32)).astype(np.float64)
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(den), where=den != 0)


def carregar_dados():
    selecao = json.loads((SAIDA / 'selecao.json').read_text(encoding='utf-8'))
    extracao = json.loads((SAIDA / 'caracteristicas.json').read_text(encoding='utf-8'))
    sha_manifesto = sha_arquivo(MANIFESTO)
    if sha_manifesto != selecao['manifesto_sha256'] or sha_manifesto != extracao['manifesto_sha256']:
        raise ValueError('Manifesto diferente do usado na seleção ou na extração')
    if sha_arquivo(CARACTERISTICAS) != extracao['arquivo_sha256']:
        raise ValueError('Arquivo de características divergente')
    manifesto = ler_csv(MANIFESTO)
    dados = np.load(CARACTERISTICAS)
    if list(dados['image_id']) != [r['image_id'] for r in manifesto] or list(dados['nomes']) != list(NOMES) \
            or list(dados['cenarios']) != list(CENARIOS):
        raise ValueError('Ordem de imagens, atributos ou cenários divergente')
    X = dados['X']
    meta = {'image_id': np.array([r['image_id'] for r in manifesto]),
            'categoria': np.array([r['categoria'] for r in manifesto]),
            'divisao': np.array([r['divisao'] for r in manifesto]),
            'ordem': np.array([int(r['ordem']) for r in manifesto]),
            'y': np.array([int(r['classe']) for r in manifesto])}
    return X, meta, sha_manifesto, extracao['arquivo_sha256']


def conjuntos(meta, cfg):
    categorias = sorted(cfg['indices_cifar10'])
    treino = meta['divisao'] == 'treino'
    principais = {f'especialista_{c}': treino & (meta['categoria'] == c) for c in categorias}
    principais['generalista'] = treino.copy()
    principais['generalista_balanceado'] = treino & (meta['ordem'] < cfg['generalista_balanceado_por_classe'])
    curvas = {}
    for c in categorias:
        n_max = int((principais[f'especialista_{c}'] & (meta['y'] == 0)).sum())
        for n in cfg['curva_aprendizado_por_classe']:
            if n >= n_max:
                raise ValueError('Tamanho da curva deve ser menor que o treino completo')
            curvas[f'curva_{c}_{2 * n}'] = treino & (meta['categoria'] == c) & (meta['ordem'] < n)
    for nome, mascara in {**principais, **curvas}.items():
        if (mascara & (meta['y'] == 0)).sum() != (mascara & (meta['y'] == 1)).sum():
            raise ValueError(f'Treino desbalanceado: {nome}')
    return categorias, principais, curvas


def descrever_treino(nome):
    if nome.startswith('especialista_'):
        return 'especialista', nome.split('_', 1)[1]
    if nome.startswith('curva_'):
        return 'curva', nome.split('_')[1]
    return nome, 'todas'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sobrescrever', action='store_true', help='permite substituir resultados existentes')
    args = parser.parse_args()
    if DESTINO.exists() and not args.sobrescrever:
        raise FileExistsError(f'{DESTINO} já existe; use --sobrescrever para refazer')
    inicio = time.perf_counter()
    cfg, params = carregar_config()
    X, meta, sha_manifesto, sha_caracteristicas = carregar_dados()
    y = meta['y']
    categorias, principais, curvas = conjuntos(meta, cfg)
    configs = configuracoes()
    avaliacao = {(c, d): np.flatnonzero((meta['categoria'] == c) & (meta['divisao'] == d))
                 for c in categorias for d in ('validacao', 'teste')}
    MODELOS.mkdir(parents=True, exist_ok=True)
    DERIVADOS.mkdir(parents=True, exist_ok=True)

    previsoes, modelos, importancias = {}, {}, []
    for nome, mascara in {**principais, **curvas}.items():
        idx = np.flatnonzero(mascara)
        for config in configs:
            t = time.perf_counter()
            Xt, yt = matriz_treino(X, y, idx, config)
            modelo = RandomForestClassifier(**params).fit(Xt, yt)
            tempo = time.perf_counter() - t
            info = {'imagens_treino': int(len(idx)), 'instancias_treino': int(len(yt)),
                    'caracteristicas': list(NOMES[colunas(config)]), 'tempo_treino_segundos': tempo}
            if nome in principais:
                caminho = MODELOS / f'{nome}__{config}.joblib'
                joblib.dump(modelo, caminho, compress=3)
                info.update(arquivo=caminho.as_posix(), sha256=sha_arquivo(caminho))
                importancias += [{'treino': nome, 'configuracao': config, 'caracteristica': n, 'importancia': float(v)}
                                 for n, v in zip(info['caracteristicas'], modelo.feature_importances_)]
                alvos = [(c, d) for c in categorias for d in ('validacao', 'teste')]
            else:
                alvos = [(descrever_treino(nome)[1], 'teste')]
            for c, d in alvos:
                previsoes[(nome, config, d, c)] = prever(modelo, X, avaliacao[(c, d)], config)
            modelos[f'{nome}__{config}'] = info
            print(f'{nome:<28} {config:<30} {len(yt):>7} linhas  {tempo:6.1f} s', flush=True)

    np.savez_compressed(PREDICOES, **{'__'.join(k) + '__p': v[0] for k, v in previsoes.items()},
                        **{'__'.join(k) + '__classe': v[1] for k, v in previsoes.items()},
                        **{f'{c}__{d}__image_id': meta['image_id'][i] for (c, d), i in avaliacao.items()})

    # Métricas por treino, configuração, divisão, categoria e cenário.
    linhas = []
    for (nome, config, d, c), (p, yp) in previsoes.items():
        yv = y[avaliacao[(c, d)]]
        tipo, categoria_treino = descrever_treino(nome)
        for j, cenario in enumerate(CENARIOS):
            m = metricas(yv, yp[:, j])
            vn, fp, fn, vp = np.array(m.pop('matriz_confusao')).ravel()
            linhas.append({'treino': nome, 'tipo_treino': tipo, 'categoria_treino': categoria_treino,
                           'imagens_treino': modelos[f'{nome}__{config}']['imagens_treino'],
                           'configuracao': config, 'divisao': d, 'categoria_avaliada': c, 'cenario': cenario,
                           'n': len(yv), **m, 'auc': float(roc_auc_score(yv, p[:, j])),
                           'vn': int(vn), 'fp': int(fp), 'fn': int(fn), 'vp': int(vp)})
    DESTINO.mkdir(parents=True, exist_ok=True)
    escrever_csv(DESTINO / 'metricas_teste.csv', [r for r in linhas if r['divisao'] == 'teste'])
    escrever_csv(DESTINO / 'metricas_validacao.csv', [r for r in linhas if r['divisao'] == 'validacao'])
    escrever_csv(DESTINO / 'importancias.csv', importancias)

    # Bootstrap no teste de cada categoria.
    B = cfg['reamostragens_bootstrap']
    serie_orig, serie_media = {}, {}
    for k, c in enumerate(categorias):
        idx = avaliacao[(c, 'teste')]
        chaves = [ch for ch in previsoes if ch[2] == 'teste' and ch[3] == c]
        W = contagens(indices_estratificados(y[idx], B, seed=[cfg['seed'], k]), len(idx))
        f1 = f1_reamostrado(y[idx], np.concatenate([previsoes[ch][1] for ch in chaves], axis=1), W)
        f1 = f1.reshape(B, len(chaves), len(CENARIOS))
        for i, ch in enumerate(chaves):
            serie_orig[(ch[0], ch[1], c)] = f1[:, i, 0]
            serie_media[(ch[0], ch[1], c)] = f1[:, i, 1:].mean(axis=1)
        del W

    teste = {(r['treino'], r['configuracao'], r['categoria_avaliada'], r['cenario']): r
             for r in linhas if r['divisao'] == 'teste'}

    def estimativas(nome, config, c):
        grupo = [teste[(nome, config, c, cen)] for cen in CENARIOS]
        f1s = [g['f1'] for g in grupo]
        return {'f1_original': f1s[0], 'f1_medio_transformados': float(np.mean(f1s[1:])),
                'pior_f1': float(min(f1s[1:])), 'maior_queda_f1': float(max(0.0, f1s[0] - min(f1s[1:]))),
                'auc_original': grupo[0]['auc'], 'auc_medio_transformados': float(np.mean([g['auc'] for g in grupo[1:]])),
                'acuracia_original': grupo[0]['acuracia']}

    resumo = []
    for (nome, config, d, c) in previsoes:
        if d != 'teste':
            continue
        e = estimativas(nome, config, c)
        lo_o, hi_o = intervalo(serie_orig[(nome, config, c)])
        lo_m, hi_m = intervalo(serie_media[(nome, config, c)])
        tipo, categoria_treino = descrever_treino(nome)
        resumo.append({'treino': nome, 'tipo_treino': tipo, 'categoria_treino': categoria_treino,
                       'imagens_treino': modelos[f'{nome}__{config}']['imagens_treino'], 'configuracao': config,
                       'categoria_avaliada': c, 'mesma_categoria': int(categoria_treino in (c, 'todas')),
                       'f1_original': e['f1_original'], 'f1_original_ic_inf': lo_o, 'f1_original_ic_sup': hi_o,
                       'f1_medio_transformados': e['f1_medio_transformados'],
                       'f1_medio_ic_inf': lo_m, 'f1_medio_ic_sup': hi_m,
                       **{k: e[k] for k in ('pior_f1', 'maior_queda_f1', 'auc_original',
                                            'auc_medio_transformados', 'acuracia_original')}})
    escrever_csv(DESTINO / 'resumo_teste.csv', resumo)

    # Diferenças pareadas (comparado menos referência) no teste de cada categoria.
    pares = []
    for c in categorias:
        esp = f'especialista_{c}'
        for config in configs:
            pares += [('generalista_menos_especialista', c, (esp, config), ('generalista', config)),
                      ('balanceado_menos_especialista', c, (esp, config), ('generalista_balanceado', config)),
                      ('generalista_menos_balanceado', c, ('generalista_balanceado', config), ('generalista', config)),
                      ('ampliacao_treino', c, (f'curva_{c}_{2 * cfg["curva_aprendizado_por_classe"][0]}', config),
                       (esp, config))]
            pares += [('transferencia', c, (esp, config), (f'especialista_{a}', config))
                      for a in categorias if a != c]
        for treino in (esp, 'generalista'):
            pares += [('abordagem', c, (treino, a), (treino, b)) for a, b in ABORDAGENS]
        pares += [('aumento', c, (esp, f'{b}_original' + ('_ampliado' if amp else '')),
                   (esp, f'{b}_aumentado' + ('_ampliado' if amp else ''))) for b, amp in BASES]
    diferencas = []
    for efeito, c, ref, comp in pares:
        ea, eb = estimativas(*ref, c), estimativas(*comp, c)
        do = serie_orig[(*comp, c)] - serie_orig[(*ref, c)]
        dm = serie_media[(*comp, c)] - serie_media[(*ref, c)]
        diferencas.append({'efeito': efeito, 'categoria_avaliada': c,
                           'referencia': '/'.join(ref), 'comparado': '/'.join(comp),
                           'dif_f1_original': eb['f1_original'] - ea['f1_original'],
                           'dif_f1_original_ic_inf': intervalo(do)[0], 'dif_f1_original_ic_sup': intervalo(do)[1],
                           'dif_f1_medio': eb['f1_medio_transformados'] - ea['f1_medio_transformados'],
                           'dif_f1_medio_ic_inf': intervalo(dm)[0], 'dif_f1_medio_ic_sup': intervalo(dm)[1]})
    escrever_csv(DESTINO / 'diferencas_pareadas.csv', diferencas)

    # Médias entre as três categorias; bootstraps independentes por categoria.
    def media(grupos, serie):
        return np.mean([serie[g] for g in grupos], axis=0)

    medias = []
    for config in configs:
        grupos = {'especialistas_propria_categoria': [(f'especialista_{c}', config, c) for c in categorias],
                  'generalista': [('generalista', config, c) for c in categorias],
                  'generalista_balanceado': [('generalista_balanceado', config, c) for c in categorias],
                  'especialistas_outra_categoria': [(f'especialista_{a}', config, c)
                                                    for c in categorias for a in categorias if a != c]}
        pontos = {g: (np.mean([estimativas(*x)['f1_original'] for x in gs]),
                      np.mean([estimativas(*x)['f1_medio_transformados'] for x in gs])) for g, gs in grupos.items()}
        for g, gs in grupos.items():
            for rotulo, serie, k in (('f1_original', serie_orig, 0), ('f1_medio_transformados', serie_media, 1)):
                atual = media(gs, serie)
                linha = {'configuracao': config, 'grupo': g, 'metrica': rotulo, 'estimativa': pontos[g][k],
                         'ic_inf': intervalo(atual)[0], 'ic_sup': intervalo(atual)[1]}
                if g != 'especialistas_propria_categoria':
                    d = atual - media(grupos['especialistas_propria_categoria'], serie)
                    linha.update(dif_vs_especialistas=pontos[g][k] - pontos['especialistas_propria_categoria'][k],
                                 dif_ic_inf=intervalo(d)[0], dif_ic_sup=intervalo(d)[1])
                medias.append(linha)
    escrever_csv(DESTINO / 'medias_categorias.csv', medias,
                 ('configuracao', 'grupo', 'metrica', 'estimativa', 'ic_inf', 'ic_sup',
                  'dif_vs_especialistas', 'dif_ic_inf', 'dif_ic_sup'))

    # Tabelas derivadas: matriz de transferência e curva de aprendizado.
    matriz = []
    for config in configs:
        for metrica in ('f1_original', 'f1_medio_transformados', 'auc_original'):
            for nome in principais:
                matriz.append({'configuracao': config, 'metrica': metrica, 'treino': nome,
                               **{c: estimativas(nome, config, c)[metrica] for c in categorias}})
    escrever_csv(DESTINO / 'matriz_transferencia.csv', matriz)
    curva = sorted((r for r in resumo if r['tipo_treino'] in ('curva', 'especialista')
                    and r['categoria_treino'] == r['categoria_avaliada']),
                   key=lambda r: (r['categoria_avaliada'], r['configuracao'], r['imagens_treino']))
    escrever_csv(DESTINO / 'curva_aprendizado.csv', [
        {k: r[k] for k in ('categoria_avaliada', 'configuracao', 'imagens_treino', 'f1_original', 'f1_original_ic_inf',
                           'f1_original_ic_sup', 'f1_medio_transformados', 'f1_medio_ic_inf', 'f1_medio_ic_sup',
                           'auc_original')} for r in curva])

    contagem = {f'{c}/{d}': {'real': int((y[i] == 0).sum()), 'fake': int((y[i] == 1).sum())}
                for (c, d), i in avaliacao.items()}
    escrever_json(DESTINO / 'relatorio.json', {
        'manifesto_sha256': sha_manifesto, 'caracteristicas_sha256': sha_caracteristicas,
        'predicoes': PREDICOES.as_posix(), 'predicoes_sha256': sha_arquivo(PREDICOES),
        'configuracao': cfg, 'hiperparametros': params, 'cenarios': list(CENARIOS),
        'configuracoes': configs, 'treinos_principais': list(principais), 'treinos_curva': list(curvas),
        'avaliacao': contagem, 'modelos': modelos, 'linhas_metricas': len(linhas), 'comparacoes': len(diferencas),
        'interpretacao': ('Comparacoes exploratorias, sem correcao para multiplas comparacoes. Os intervalos sao '
                          'percentis de bootstrap estratificado por classe e pareado por imagem, condicionais aos '
                          'modelos treinados. Versoes transformadas de uma imagem sao dependentes.'),
        'tempo_total_segundos': time.perf_counter() - inicio, 'versoes': versoes()})
    print(f'Concluído em {time.perf_counter() - inicio:.0f} s: {len(modelos)} modelos, '
          f'{len(linhas)} linhas de métricas, {len(diferencas)} comparações')


if __name__ == '__main__':
    main()
