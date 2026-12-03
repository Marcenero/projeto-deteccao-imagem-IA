"""Treina e avalia os cinco classificadores espaciais aumentados em cinza."""

import argparse
import hashlib
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from categorias import MANIFESTO, SAIDA, carregar_config, escrever_csv, escrever_json, ler_csv, sha_arquivo, versoes
from categorias.experimento import conjuntos, descrever_treino, matriz_treino, prever
from experimentos.transformacoes import CENARIOS
from treinamento.avaliar import metricas
from .caracteristicas import ARQUIVO, METADADOS, RELATORIO
from .espaciais import NOMES

CONFIGURACAO = 'espacial_aumentado'
ATRIBUTOS = slice(None)
DIVISOES_AVALIACAO = ('validacao', 'teste')
DESTINO = RELATORIO.parent / 'experimento'
MODELOS = Path('models/controle_cor')
PREDICOES = ARQUIVO.with_name('predicoes.npz')


def carregar_dados():
    def ler_json(caminho):
        return json.loads(caminho.read_text(encoding='utf-8'))

    selecao = ler_json(SAIDA / 'selecao.json')
    rgb = ler_json(SAIDA / 'experimento/relatorio.json')
    cinza = ler_json(RELATORIO)
    sha_manifesto = sha_arquivo(MANIFESTO)
    if any(r['manifesto_sha256'] != sha_manifesto for r in (selecao, rgb, cinza)):
        raise ValueError('SHA-256 do manifesto diverge dos relatórios')
    sha_caracteristicas = sha_arquivo(ARQUIVO)
    if cinza['estado'] != 'concluido' or cinza['inconsistencias'] or cinza['arquivo_sha256'] != sha_caracteristicas:
        raise ValueError('Extração em cinza incompleta, com inconsistências ou SHA-256 divergente')
    cfg, params = carregar_config()
    if cfg != rgb['configuracao'] or params != rgb['hiperparametros']:
        raise ValueError('Configuração ou hiperparâmetros divergentes do experimento RGB')

    linhas = ler_csv(MANIFESTO)
    forma = (selecao['imagens_no_manifesto'], len(CENARIOS), len(NOMES))
    with np.load(ARQUIVO, allow_pickle=False) as dados:
        X = dados['X']
        if X.shape != forma or list(forma) != cinza['forma'] or X.dtype != np.float64 or not np.isfinite(X).all():
            raise ValueError('Dimensão, precisão ou valores das características divergentes')
        if list(dados['nomes']) != list(NOMES) or cinza['nomes'] != list(NOMES):
            raise ValueError('Nomes ou ordem das características divergentes')
        if list(dados['cenarios']) != list(CENARIOS) or cinza['cenarios'] != list(CENARIOS) or rgb['cenarios'] != list(CENARIOS):
            raise ValueError('Ordem dos cenários divergente')
        meta = {campo: dados[campo] for campo in METADADOS}
        for campo, valores in meta.items():
            if valores.astype(str).tolist() != [r[campo] for r in linhas]:
                raise ValueError(f'Metadados divergem do manifesto: {campo}')
    meta['y'] = meta['classe']
    return X, meta, cfg, params, {
        'manifesto_sha256': sha_manifesto,
        'caracteristicas_sha256': sha_caracteristicas,
        'relatorio_extracao_sha256': sha_arquivo(RELATORIO),
        'forma_caracteristicas': list(forma),
    }, rgb


def _amostrar(indices, meta, limite):
    grupos = np.unique(meta['categoria'][indices])
    cotas = []
    for categoria in grupos:
        for classe in (0, 1):
            grupo = indices[(meta['categoria'][indices] == categoria) & (meta['y'][indices] == classe)]
            posicoes = np.linspace(0, len(grupo) - 1, min(limite, len(grupo)), dtype=int)
            cotas.append(grupo[posicoes])
    return np.sort(np.concatenate(cotas))


def _metricas_alvo(info, y, p, classes):
    linhas = []
    for j, cenario in enumerate(CENARIOS):
        valores = metricas(y, classes[:, j])
        (vn, fp), (fn, vp) = valores.pop('matriz_confusao')
        linhas.append(dict(info, cenario=cenario, n=len(y), **valores, auc=float(roc_auc_score(y, p[:, j])),
                           vn=vn, fp=fp, fn=fn, vp=vp))
    f1 = [r['f1'] for r in linhas]
    pior = min(range(1, len(CENARIOS)), key=f1.__getitem__)
    resumo = dict(info, f1_original=f1[0], f1_medio_transformados=float(np.mean(f1[1:])),
                  pior_f1=f1[pior], pior_cenario=CENARIOS[pior], maior_queda_f1=max(0.0, f1[0] - f1[pior]),
                  auc_original=linhas[0]['auc'], auc_medio_transformados=float(np.mean([r['auc'] for r in linhas[1:]])),
                  acuracia_original=linhas[0]['acuracia'])
    return linhas, resumo


def treinar(X, meta, cfg, params, origem, *, destino, modelos, predicoes, amostra_por_grupo=None, rgb=None,
            nomes=NOMES, representacao='espacial_cinza'):
    inicio = perf_counter()
    for caminho in (destino, modelos, predicoes):
        if caminho.exists():
            raise FileExistsError(f'Saída já existe: {caminho}')
    if amostra_por_grupo is not None and amostra_por_grupo < 1:
        raise ValueError('A amostra por grupo deve ser positiva')

    categorias, mascaras, _ = conjuntos(meta, cfg)
    if amostra_por_grupo is None and rgb is not None:
        for nome, mascara in mascaras.items():
            esperado = rgb['modelos'][f'{nome}__{CONFIGURACAO}']
            if mascara.sum() != esperado['imagens_treino'] or mascara.sum() * len(CENARIOS) != esperado['instancias_treino']:
                raise ValueError(f'Tamanho de treino divergente do RGB: {nome}')
    treinos = {nome: np.flatnonzero(m) for nome, m in mascaras.items()}
    avaliacao = {(c, d): np.flatnonzero((meta['categoria'] == c) & (meta['divisao'] == d))
                 for c in categorias for d in DIVISOES_AVALIACAO}
    if amostra_por_grupo is not None:
        treinos = {k: _amostrar(v, meta, amostra_por_grupo) for k, v in treinos.items()}
        avaliacao = {k: _amostrar(v, meta, amostra_por_grupo) for k, v in avaliacao.items()}

    y = meta['y']
    npz = {'cenarios': np.array(CENARIOS), 'treinos': np.array(list(treinos)), 'categorias': np.array(categorias),
           'divisoes': np.array(DIVISOES_AVALIACAO), 'configuracao': np.array(CONFIGURACAO)}
    contagem = {}
    for (c, d), indices in avaliacao.items():
        npz[f'{c}__{d}__image_id'] = meta['image_id'][indices]
        npz[f'{c}__{d}__y'] = y[indices]
        contagem[f'{c}/{d}'] = {'real': int((y[indices] == 0).sum()), 'fake': int((y[indices] == 1).sum())}
    if amostra_por_grupo is None and rgb is not None and contagem != rgb['avaliacao']:
        raise ValueError('Tamanho dos conjuntos de avaliação divergente do RGB')

    registros, importancias, linhas, resumos = {}, [], [], []
    total_predicoes = 0
    with ExitStack() as desfazer:
        for pasta in (destino, modelos):
            pasta.mkdir(parents=True)
            desfazer.callback(shutil.rmtree, pasta)
        predicoes.parent.mkdir(parents=True, exist_ok=True)
        with predicoes.open('xb') as arquivo_npz:
            desfazer.callback(predicoes.unlink)
            for nome, indices in treinos.items():
                Xt, yt = matriz_treino(X, y, indices, CONFIGURACAO, atributos=ATRIBUTOS)
                t = perf_counter()
                modelo = RandomForestClassifier(**params).fit(Xt, yt)
                tempo = perf_counter() - t
                caminho = modelos / f'{nome}__{CONFIGURACAO}.joblib'
                joblib.dump(modelo, caminho, compress=3)
                ids = meta['image_id'][indices]
                registros[nome] = {
                    'arquivo': caminho.as_posix(), 'sha256': sha_arquivo(caminho),
                    'imagens_treino': len(indices), 'instancias_treino': len(yt),
                    'ids_treino_sha256': hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest(),
                    'caracteristicas': list(nomes), 'tempo_treino_segundos': tempo,
                    'contagem_por_categoria': {
                        c: {'real': int(np.count_nonzero((meta['categoria'][indices] == c) & (y[indices] == 0))),
                            'fake': int(np.count_nonzero((meta['categoria'][indices] == c) & (y[indices] == 1)))}
                        for c in categorias
                    },
                }
                importancias.extend({'treino': nome, 'configuracao': CONFIGURACAO, 'caracteristica': atributo,
                                     'importancia': float(valor)} for atributo, valor in zip(nomes, modelo.feature_importances_))
                tipo, categoria_treino = descrever_treino(nome)
                for (c, d), alvo in avaliacao.items():
                    p, classes = prever(modelo, X, alvo, CONFIGURACAO, atributos=ATRIBUTOS)
                    chave = f'{nome}__{CONFIGURACAO}__{d}__{c}'
                    npz[f'{chave}__p'], npz[f'{chave}__classe'] = p, classes
                    total_predicoes += p.size
                    info = {'treino': nome, 'tipo_treino': tipo, 'categoria_treino': categoria_treino,
                            'imagens_treino': len(indices), 'configuracao': CONFIGURACAO,
                            'divisao': d, 'categoria_avaliada': c}
                    por_cenario, resumo = _metricas_alvo(info, y[alvo], p, classes)
                    linhas.extend(por_cenario)
                    resumos.append(resumo)
                print(f'{nome:<28} {len(yt):>7} instâncias  {tempo:6.1f} s de treino', flush=True)
            np.savez_compressed(arquivo_npz, **npz)

        tabelas = {'importancias.csv': importancias}
        for d in DIVISOES_AVALIACAO:
            tabelas[f'metricas_{d}.csv'] = [r for r in linhas if r['divisao'] == d]
            tabelas[f'resumo_{d}.csv'] = [r for r in resumos if r['divisao'] == d]
        por_alvo = {(r['treino'], r['divisao'], r['categoria_avaliada']): r for r in resumos}
        tabelas['matriz_transferencia.csv'] = [
            dict(treino=nome, configuracao=CONFIGURACAO, divisao=d, metrica=metrica,
                 **{c: por_alvo[nome, d, c][metrica] for c in categorias})
            for d in DIVISOES_AVALIACAO for nome in treinos
            for metrica in ('f1_original', 'f1_medio_transformados', 'auc_original')
        ]
        for arquivo, dados in tabelas.items():
            escrever_csv(destino / arquivo, dados)
        relatorio = dict(origem, estado='concluido', configuracao=CONFIGURACAO, representacao=representacao,
                         configuracao_conjuntos=cfg, hiperparametros=params, cenarios=list(CENARIOS), nomes=list(nomes),
                         classe_positiva='FAKE', regra_decisao='argmax das probabilidades; empate favorece REAL',
                         metrica_principal='f1_medio_transformados', amostra_por_grupo=amostra_por_grupo,
                         protocolo='Exploratório. Transformações agrupadas por imagem. Importância por impureza.',
                         modelos=registros, avaliacao=contagem, combinacoes_avaliacao=len(linhas),
                         predicoes_individuais=total_predicoes, predicoes=predicoes.as_posix(),
                         predicoes_sha256=sha_arquivo(predicoes),
                         tabelas_sha256={arquivo: sha_arquivo(destino / arquivo) for arquivo in tabelas},
                         tempo_total_segundos=perf_counter() - inicio, versoes=versoes())
        escrever_json(destino / 'relatorio.json', relatorio)
        desfazer.pop_all()
    return relatorio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--amostra-por-grupo', type=int, help='realiza os cinco treinos em uma amostra temporária de cada grupo')
    args = parser.parse_args()
    destino, modelos, predicoes = DESTINO, MODELOS, PREDICOES
    if args.amostra_por_grupo is not None:
        pasta = Path('.cache/controle_cor/experimento_amostra')
        destino, modelos, predicoes = pasta / 'resultados', pasta / 'modelos', pasta / PREDICOES.name
    X, meta, cfg, params, origem, rgb = carregar_dados()
    rel = treinar(X, meta, cfg, params, origem, destino=destino, modelos=modelos, predicoes=predicoes,
                 amostra_por_grupo=args.amostra_por_grupo, rgb=rgb)
    print(f"{rel['combinacoes_avaliacao']} combinações, {rel['predicoes_individuais']} predições "
          f"em {rel['tempo_total_segundos']:.1f} s", flush=True)


if __name__ == '__main__':
    main()
