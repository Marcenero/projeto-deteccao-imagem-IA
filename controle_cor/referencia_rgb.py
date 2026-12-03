"""Resolve a referência espacial RGB na ordem de predições, modelos e novo treino."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from categorias import DERIVADOS, SAIDA, escrever_json, sha_arquivo, versoes
from categorias.experimento import conjuntos, prever
from extracao_caracteristicas.espaciais import NOMES as NOMES_RGB, extrair
from .caracteristicas import METADADOS, executar
from .experimento import (
    ATRIBUTOS, CENARIOS, CONFIGURACAO, DESTINO as CINZA_RESULTADOS, DIVISOES_AVALIACAO,
    MODELOS as BASE_MODELOS, PREDICOES as CINZA_PREDICOES, carregar_dados, treinar,
)

DADOS = CINZA_PREDICOES.parent / 'referencia_rgb'
RESULTADOS = CINZA_RESULTADOS.parent / 'referencia_rgb'
MODELOS = BASE_MODELOS / 'referencia_rgb'


def ler_json(caminho):
    return json.loads(caminho.read_text(encoding='utf-8'))


def conferir_hash(caminho, esperado):
    atual = sha_arquivo(caminho)
    if atual != esperado:
        raise ValueError(f'SHA-256 divergente: {caminho}')
    return atual


def carregar_protocolo():
    _, meta, cfg, params, origem, rgb = carregar_dados()
    cinza = ler_json(CINZA_RESULTADOS / 'relatorio.json')
    if (cinza['estado'] != 'concluido' or cinza['amostra_por_grupo'] is not None
            or cinza['configuracao_conjuntos'] != cfg or cinza['hiperparametros'] != params
            or cinza['cenarios'] != list(CENARIOS) or any(cinza[k] != v for k, v in origem.items())):
        raise ValueError('A etapa 8.2 diverge do protocolo ou dos artefatos de entrada')
    conferir_hash(CINZA_PREDICOES, cinza['predicoes_sha256'])
    for nome, esperado in cinza['tabelas_sha256'].items():
        conferir_hash(CINZA_RESULTADOS / nome, esperado)
    for info in cinza['modelos'].values():
        caminho = Path(info['arquivo'])
        if caminho.is_file():
            conferir_hash(caminho, info['sha256'])
    return meta, cfg, params, origem, rgb, cinza


def _extrair(arquivo, relatorio, limite=None):
    return executar(saida=arquivo, relatorio=relatorio, extrator=extrair, nomes=NOMES_RGB,
                    amostra_por_grupo=limite)


def _caracteristicas(meta, origem, *, usar_originais=True):
    antigo = DERIVADOS / 'caracteristicas.npz'
    local = DADOS / 'caracteristicas.npz'
    rel_local = RESULTADOS / 'caracteristicas.json'
    if usar_originais and antigo.is_file():
        caminho = antigo
        rel = ler_json(SAIDA / 'caracteristicas.json')
    else:
        caminho = local
        rel = ler_json(rel_local) if rel_local.is_file() else _extrair(local, rel_local)
        if rel['estado'] != 'concluido' or rel['inconsistencias']:
            raise ValueError('Extração RGB incompleta ou com inconsistências')

    if rel['manifesto_sha256'] != origem['manifesto_sha256']:
        raise ValueError('Características RGB associadas a outro manifesto')
    hash_dados = conferir_hash(caminho, rel['arquivo_sha256'])
    with np.load(caminho, allow_pickle=False) as dados:
        if (not np.array_equal(dados['image_id'], meta['image_id'])
                or tuple(dados['nomes'][:40]) != NOMES_RGB or tuple(dados['cenarios']) != CENARIOS):
            raise ValueError('Ordem de imagens, atributos ou cenários RGB divergente')
        if caminho == local:
            for campo in METADADOS:
                if not np.array_equal(dados[campo], meta[campo]):
                    raise ValueError(f'Metadados RGB divergentes: {campo}')
        X = np.ascontiguousarray(dados['X'][:, :, :40])
    if X.shape != (len(meta['y']), len(CENARIOS), len(NOMES_RGB)) or not np.isfinite(X).all():
        raise ValueError('Dimensão ou valores RGB divergentes')
    return X, {'arquivo': caminho.as_posix(), 'sha256': hash_dados, 'forma': list(X.shape),
               'versoes': rel['versoes'], 'tempo_extracao_segundos': rel['tempo_segundos']}


def _inferir(X, meta, categorias, registros, caminho):
    dados = {'cenarios': np.array(CENARIOS)}
    alvos = {}
    for c in categorias:
        for d in DIVISOES_AVALIACAO:
            idx = np.flatnonzero((meta['categoria'] == c) & (meta['divisao'] == d))
            alvos[c, d] = idx
            dados[f'{c}__{d}__image_id'] = meta['image_id'][idx]
            dados[f'{c}__{d}__y'] = meta['y'][idx]
    for nome, info in registros.items():
        modelo = joblib.load(info['arquivo'])
        for (c, d), idx in alvos.items():
            chave = f'{nome}__{CONFIGURACAO}__{d}__{c}'
            dados[f'{chave}__p'], dados[f'{chave}__classe'] = prever(modelo, X, idx, CONFIGURACAO, atributos=ATRIBUTOS)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    arquivo = caminho.open('xb')
    try:
        with arquivo:
            np.savez_compressed(arquivo, **dados)
    except BaseException:
        caminho.unlink()
        raise


def preparar(meta, cfg, params, origem, rgb, cinza):
    categorias, treinos, _ = conjuntos(meta, cfg)
    registros = {n: rgb['modelos'][f'{n}__{CONFIGURACAO}'] for n in treinos}
    originais = DERIVADOS / 'predicoes.npz'
    if originais.is_file():
        return originais, dict(rgb, procedencia='predicoes_originais',
                               predicoes_sha256=conferir_hash(originais, rgb['predicoes_sha256']))

    presentes = {n for n, v in registros.items() if Path(v['arquivo']).is_file()}
    for n in presentes:
        conferir_hash(Path(registros[n]['arquivo']), registros[n]['sha256'])
    if len(presentes) == len(registros):
        predicoes = DADOS / 'predicoes_modelos_originais.npz'
        relatorio = RESULTADOS / 'modelos_originais.json'
        if relatorio.is_file():
            rel = ler_json(relatorio)
        else:
            X, atributos = _caracteristicas(meta, origem)
            _inferir(X, meta, categorias, registros, predicoes)
            rel = dict(rgb, procedencia='modelos_originais', versoes_inferencia=versoes(),
                       caracteristicas_rgb=atributos, predicoes_sha256=sha_arquivo(predicoes))
            escrever_json(relatorio, rel)
        conferir_hash(predicoes, rel['predicoes_sha256'])
        return predicoes, rel

    if cinza['versoes'] != versoes():
        raise ValueError('A reconstrução deve usar as versões do treino em cinza')
    saida = RESULTADOS / 'experimento'
    predicoes = DADOS / 'predicoes.npz'
    relatorio = saida / 'relatorio.json'
    if relatorio.is_file():
        rel = ler_json(relatorio)
    else:
        X, atributos = _caracteristicas(meta, origem, usar_originais=False)
        entrada = {'manifesto_sha256': origem['manifesto_sha256'], 'caracteristicas_sha256': atributos['sha256'],
                   'forma_caracteristicas': atributos['forma'], 'caracteristicas_rgb': atributos,
                   'relatorio_extracao_sha256': sha_arquivo(RESULTADOS / 'caracteristicas.json'),
                   'procedencia': 'novo_treino_mesmo_ambiente'}
        rel = treinar(X, meta, cfg, params, entrada,
                      destino=saida, modelos=MODELOS, predicoes=predicoes, rgb=rgb,
                      nomes=NOMES_RGB, representacao='espacial_rgb')
    conferir_hash(predicoes, rel['predicoes_sha256'])
    conferir_hash(Path(rel['caracteristicas_rgb']['arquivo']), rel['caracteristicas_rgb']['sha256'])
    for info in rel['modelos'].values():
        conferir_hash(Path(info['arquivo']), info['sha256'])
    return predicoes, rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--amostra-extracao', action='store_true')
    args = parser.parse_args()
    protocolo = carregar_protocolo()
    if args.amostra_extracao:
        pasta = Path('.cache/controle_cor/extracao_rgb_amostra')
        arquivo = pasta / 'caracteristicas.npz'
        rel = _extrair(arquivo, pasta / 'caracteristicas.json', 2)
        assert rel['forma'] == [36, 7, 40] and not rel['inconsistencias']
        conferir_hash(arquivo, rel['arquivo_sha256'])
        print(f"Amostra RGB {rel['forma']} em {rel['tempo_segundos']:.1f} s", flush=True)
    else:
        caminho, rel = preparar(*protocolo)
        print(rel['procedencia'], caminho, rel['predicoes_sha256'], flush=True)


if __name__ == '__main__':
    main()
