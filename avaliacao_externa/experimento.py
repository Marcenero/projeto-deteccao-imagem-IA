"""Avalia os modelos congelados e recalcula métricas do CSV de predições."""

import argparse
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from PIL import features
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from avaliacao_externa.auditar import RELATORIOS, RESULTADOS, gravar_csv, ler_csv, ler_json, sha256
from avaliacao_externa.caracteristicas import (
    COMBINACOES, COTAS, EXTRATORES, HASH_MANIFESTO, carregar_manifesto, extrair,
)
from categorias import sha_arquivo, versoes
from experimentos.transformacoes import CENARIOS, PARAMETROS
from treinamento.avaliar import metricas


SAIDA = RESULTADOS / 'experimento'
DERIVADOS = Path('data/derivados/avaliacao_externa')
PROTOCOLO = Path('avaliacao_externa/protocolo_10_2.md')
GENERALISTAS = ('generalista', 'generalista_balanceado')
REGIMES = ('especialista_automovel', 'especialista_aviao', 'especialista_cervo', *GENERALISTAS)
MODELOS = tuple((cor, regime) for cor in EXTRATORES for regime in REGIMES)
RECORTES = ('completa', 'val', 'train')
CLASSES = ('REAL', 'FAKE')
CAMPOS_PREDICOES = ('image_id', 'classe_verdadeira', 'particao_oficial', 'condicao', 'cenario',
                    'representacao', 'modelo', 'classe_predita', 'probabilidade_fake')


def salvar_json(caminho, dados):
    with caminho.open('x', encoding='utf-8') as arquivo:
        json.dump(dados, arquivo, ensure_ascii=False, indent=2, allow_nan=False)
        arquivo.write('\n')


def carregar_modelos(ambiente):
    modelos, registros = {}, []
    for cor, caminho in RELATORIOS.items():
        relatorio = ler_json(caminho)
        nomes = list(EXTRATORES[cor].NOMES)
        if (relatorio['nomes'] != nomes or set(relatorio['modelos']) != set(REGIMES)
                or relatorio['cenarios'] != list(CENARIOS)
                or relatorio['classe_positiva'] != 'FAKE'
                or relatorio['regra_decisao'] != 'argmax das probabilidades; empate favorece REAL'
                or any(ambiente[k] != v for k, v in relatorio['versoes'].items())):
            raise ValueError(f'Protocolo, atributos ou dependências divergentes: {caminho}')
        for nome in REGIMES:
            registro = relatorio['modelos'][nome]
            dados = Path(registro['arquivo']).read_bytes()
            digest = sha256(dados)
            if digest != registro['sha256'] or registro['caracteristicas'] != nomes:
                raise ValueError(f'Hash ou ordem dos atributos divergentes: {cor}/{nome}')
            modelo = joblib.load(BytesIO(dados))
            params = relatorio['hiperparametros']
            if (not isinstance(modelo, RandomForestClassifier)
                    or list(modelo.classes_) != [0, 1] or modelo.n_features_in_ != len(nomes)
                    or any(modelo.get_params()[k] != v for k, v in params.items())):
                raise ValueError(f'Modelo incompatível com o relatório: {cor}/{nome}')
            modelos[cor, nome] = modelo
            registros.append(dict(representacao=cor, modelo=nome, arquivo=registro['arquivo'],
                                  sha256=digest, relatorio=caminho.as_posix(),
                                  relatorio_sha256=sha_arquivo(caminho), classes=[0, 1],
                                  numero_atributos=len(nomes), hiperparametros=params,
                                  versoes_treino=relatorio['versoes']))
    return modelos, registros


def prever(modelos, matrizes, linhas):
    for (cor, nome), modelo in modelos.items():
        X = matrizes[cor]
        # Soma os votos das árvores na ordem persistida, mantendo todos os parâmetros.
        with joblib.parallel_backend('sequential'):
            p = modelo.predict_proba(X.reshape(-1, X.shape[-1])).reshape(*X.shape[:2], 2)
        if not np.isfinite(p).all() or np.any((p < -1e-12) | (p > 1 + 1e-12)):
            raise ValueError(f'Probabilidades inválidas: {cor}/{nome}')
        decisoes = p.argmax(axis=2)
        for linha, probabilidades, classes in zip(linhas, p, decisoes):
            for (condicao, cenario), prob, classe in zip(COMBINACOES, probabilidades, classes):
                yield dict(image_id=linha['image_id'], classe_verdadeira=linha['classe'],
                           particao_oficial=linha['particao_oficial'], condicao=condicao,
                           cenario=cenario, representacao=cor, modelo=nome,
                           classe_predita=CLASSES[classe],
                           probabilidade_fake=float(np.clip(prob[1], 0, 1)))


def carregar_predicoes(caminho, linhas):
    posicoes = {r['image_id']: i for i, r in enumerate(linhas)}
    classes = np.array([CLASSES.index(r['classe']) for r in linhas], dtype=np.int8)
    particoes = np.array([r['particao_oficial'] for r in linhas])
    grupos = {(cor, nome, c, s) for cor, nome in MODELOS for c, s in COMBINACOES}
    previstos = {g: np.full(len(linhas), -1, dtype=np.int8) for g in grupos}
    probabilidades = {g: np.empty(len(linhas)) for g in grupos}
    for r in ler_csv(caminho):
        g = tuple(r[k] for k in ('representacao', 'modelo', 'condicao', 'cenario'))
        i = posicoes[r['image_id']]
        p = float(r['probabilidade_fake'])
        classe = CLASSES.index(r['classe_predita'])
        if (previstos[g][i] != -1 or r['classe_verdadeira'] != CLASSES[classes[i]]
                or r['particao_oficial'] != particoes[i] or not 0 <= p <= 1
                or (abs(p - 0.5) > 1e-12 and classe != (p > 0.5))):
            raise ValueError(f'Predição inválida, desalinhada ou duplicada: {r}')
        previstos[g][i], probabilidades[g][i] = classe, p
    if any((p == -1).any() for p in previstos.values()):
        raise ValueError('Predições incompletas.')
    return classes, particoes, previstos, probabilidades


def mascara(recorte, particoes):
    return np.ones(len(particoes), dtype=bool) if recorte == 'completa' else particoes == recorte


def calcular_metricas(classes, particoes, previstos, probabilidades):
    tabela, robustez = [], []
    agregados = defaultdict(dict)
    for recorte in RECORTES:
        idx = mascara(recorte, particoes)
        y = classes[idx]
        for cor, nome in MODELOS:
            for condicao, cenario in COMBINACOES:
                chave = (cor, nome, condicao, cenario)
                m = metricas(y, previstos[chave][idx])
                (vn, fp), (fn, vp) = m.pop('matriz_confusao')
                tabela.append(dict(recorte=recorte, representacao=cor, modelo=nome, condicao=condicao,
                                   cenario=cenario, n=len(y), **m,
                                   auc=float(roc_auc_score(y, probabilidades[chave][idx])),
                                   vn=vn, fp=fp, fn=fn, vp=vp))
                if condicao in ('A', 'B'):
                    agregados[recorte, cor, nome, condicao][cenario] = m['f1']
    for (recorte, cor, nome, condicao), f1 in agregados.items():
        pior = min(CENARIOS[1:], key=f1.__getitem__)
        media = float(np.mean([f1[s] for s in CENARIOS[1:]]))
        robustez.append(dict(recorte=recorte, representacao=cor, modelo=nome, condicao=condicao,
                            f1_base=f1['original'], f1_medio_transformado=media,
                            f1_pior_transformado=f1[pior], cenario_pior=pior,
                            queda_f1_base_menos_media=f1['original'] - media))
    return tabela, robustez


def executar(saida, derivados, *, smoke=False):
    inicio = perf_counter()
    if saida.exists() or derivados.exists():
        raise FileExistsError(f'Destino já existe: {saida} ou {derivados}')
    protocolo_sha = sha_arquivo(PROTOCOLO)
    linhas = carregar_manifesto()
    if smoke:
        linhas = [next(r for r in linhas if (r['particao_oficial'], r['classe']) == grupo
                      and (r['largura'] == r['altura']) == (grupo[1] == 'FAKE')) for grupo in COTAS]
    ambiente = dict(**versoes(), codec_jpeg=features.version_codec('jpg'))
    modelos, procedencia = carregar_modelos(ambiente)
    t = perf_counter()
    with threadpool_limits(limits=1, user_api='blas'):
        matrizes, dimensoes = extrair(linhas)
    tempo_extracao = perf_counter() - t

    saida.mkdir(parents=True)
    derivados.mkdir(parents=True)
    arquivo = derivados / 'caracteristicas.npz'
    with arquivo.open('xb') as destino:
        np.savez_compressed(destino, **matrizes, nomes_rgb=EXTRATORES['RGB'].NOMES,
                            nomes_cinza=EXTRATORES['cinza'].NOMES,
                            combinacoes=COMBINACOES, image_id=[r['image_id'] for r in linhas])
    gravar_csv(saida / 'dimensoes.csv', dimensoes, tuple(dimensoes[0]))
    t = perf_counter()
    predicoes = saida / 'predicoes.csv'
    gravar_csv(predicoes, prever(modelos, matrizes, linhas), CAMPOS_PREDICOES)
    tempo_inferencia = perf_counter() - t
    t = perf_counter()
    tabela, robustez = calcular_metricas(*carregar_predicoes(predicoes, linhas))
    gravar_csv(saida / 'metricas.csv', tabela, tuple(tabela[0]))
    gravar_csv(saida / 'robustez.csv', robustez, tuple(robustez[0]))
    tempo_metricas = perf_counter() - t
    relatorio = dict(
        estado='concluido', smoke=smoke, protocolo_sha256=protocolo_sha,
        manifesto_sha256=HASH_MANIFESTO, imagens=len(linhas),
        imagens_por_particao_e_classe=Counter(f'{r["particao_oficial"]}/{r["classe"]}' for r in linhas),
        dimensoes_fisicas_por_condicao={
            c: sorted({(d['largura'], d['altura']) for d in dimensoes if d['condicao'] == c})
            for c in ('A', 'B', 'C', 'D')
        },
        formas={cor: X.shape for cor, X in matrizes.items()},
        nomes={cor: ext.NOMES for cor, ext in EXTRATORES.items()},
        combinacoes=COMBINACOES, transformacoes=PARAMETROS,
        jpeg_base_b=dict(quality=95, subsampling=0, optimize=False, progressive=False),
        classe_positiva='FAKE', regra='argmax das probabilidades; empate favorece REAL',
        predicoes_por_condicao=Counter(c for _, _ in modelos for c, _ in COMBINACOES
                                       for _ in linhas),
        modelos=procedencia, versoes=ambiente,
        caracteristicas_arquivo=arquivo.as_posix(), caracteristicas_sha256=sha_arquivo(arquivo),
        tabelas_sha256={p.name: sha_arquivo(p) for p in sorted(saida.glob('*.csv'))},
        resultados_base=[r for r in tabela if r['cenario'] == 'original'],
        robustez=robustez,
        limitacoes=[
            'Modelos ajustados em 32 × 32. C/D medem transferência espacial sem ajuste.',
            'C muda escala e enquadramento. D conserva o quadrado central na grade nativa.',
            'Conteúdo sem controle semântico. JPEG histórico em REAL e PNG em FAKE.',
            'Streaming histórico com inclusão desigual. A amostra não representa todo o GenImage.',
        ],
        tempos_segundos=dict(extracao=tempo_extracao, inferencia=tempo_inferencia,
                             metricas=tempo_metricas, total=perf_counter() - inicio),
    )
    salvar_json(saida / 'relatorio.json', relatorio)
    print(json.dumps({k: relatorio[k] for k in (
        'smoke', 'imagens', 'dimensoes_fisicas_por_condicao', 'formas',
        'predicoes_por_condicao', 'tempos_segundos')}, ensure_ascii=False), flush=True)
    return relatorio


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--saida', type=Path, default=SAIDA)
    cli.add_argument('--derivados', type=Path, default=DERIVADOS)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    if args.smoke:
        with TemporaryDirectory(prefix='genimage-smoke-') as pasta:
            executar(Path(pasta) / 'resultados', Path(pasta) / 'derivados', smoke=True)
    else:
        executar(args.saida, args.derivados)


if __name__ == '__main__':
    main()
