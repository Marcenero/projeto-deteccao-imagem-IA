"""Extrai características espaciais em cinza para o manifesto multicategoria."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from io import BytesIO, StringIO
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed

from categorias import MANIFESTO, RAIZ, SAIDA, sha_arquivo, versoes
from experimentos.transformacoes import CENARIOS, PARAMETROS, transformar
from preparacao_dados.cifake import preprocess_cifake
from .espaciais import NOMES, extrair

ARQUIVO = Path('data/derivados/controle_cor/caracteristicas.npz')
RELATORIO = Path('resultados/controle_cor/caracteristicas.json')
AMOSTRA = Path('.cache/controle_cor/amostra')
METADADOS = ('image_id', 'categoria', 'classe', 'particao_original', 'divisao', 'ordem')


def vetores(caminho, sha256, extrator=extrair):
    dados = caminho.read_bytes()
    if hashlib.sha256(dados).hexdigest() != sha256:
        raise ValueError(f'SHA-256 divergente: {caminho}')
    try:
        imagem = preprocess_cifake(BytesIO(dados))
    except (OSError, ValueError) as erro:
        raise ValueError(f'JPEG inválido: {caminho}: {erro}') from erro
    X = np.stack([extrator(transformar(imagem, cenario)) for cenario in CENARIOS])
    if not np.isfinite(X).all():
        raise ValueError(f'Vetor não finito: {caminho}')
    return X


def _extrair_lote(raiz, linhas, extrator):
    return np.stack([vetores(raiz / r['image_id'], r['sha256'], extrator) for r in linhas])


def _escrever_relatorio(caminho, dados):
    conteudo = json.dumps(dados, ensure_ascii=False, indent=2) + '\n'
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open('x', encoding='utf-8') as arquivo:
        arquivo.write(conteudo)


def executar(*, raiz=RAIZ, manifesto=MANIFESTO, selecao=SAIDA / 'selecao.json',
             saida=ARQUIVO, relatorio=RELATORIO, trabalhadores=4, amostra_por_grupo=None,
             extrator=extrair, nomes=NOMES):
    if amostra_por_grupo is not None and amostra_por_grupo < 1:
        raise ValueError('A amostra por grupo deve ser positiva')
    for caminho in (saida, relatorio):
        if caminho.exists():
            raise FileExistsError(f'Saída já existe: {caminho}')

    inicio = perf_counter()
    resumo = {
        'estado': 'falha',
        'manifesto': manifesto.as_posix(),
        'manifesto_sha256': None,
        'arquivo': saida.as_posix(),
        'arquivo_sha256': None,
        'forma': None,
        'nomes': list(nomes),
        'cenarios': list(CENARIOS),
        'transformacoes': PARAMETROS,
        'amostra_por_grupo': amostra_por_grupo,
        'versoes': versoes(),
        'inconsistencias': [],
    }
    try:
        conteudo = manifesto.read_bytes()
        resumo['manifesto_sha256'] = hashlib.sha256(conteudo).hexdigest()
        origem = json.loads(selecao.read_text(encoding='utf-8'))
        if resumo['manifesto_sha256'] != origem['manifesto_sha256']:
            raise ValueError(f'SHA-256 do manifesto diverge de {selecao}')
        linhas = list(csv.DictReader(StringIO(conteudo.decode('utf-8'), newline='')))
        if len(linhas) != origem['imagens_no_manifesto'] or len({r['image_id'] for r in linhas}) != len(linhas):
            raise ValueError('Contagem ou identificadores do manifesto divergentes')
        if amostra_por_grupo is not None:
            contagens = Counter()
            amostra = []
            for linha in linhas:
                grupo = (linha['categoria'], linha['divisao'], linha['classe'])
                if contagens[grupo] < amostra_por_grupo:
                    amostra.append(linha)
                    contagens[grupo] += 1
            linhas = amostra

        metadados = {
            campo: np.array([r[campo] for r in linhas], dtype=np.int64 if campo in ('classe', 'ordem') else str)
            for campo in METADADOS
        }
        X = np.empty((len(linhas), len(CENARIOS), len(nomes)), dtype=np.float64)
        with Parallel(n_jobs=trabalhadores, return_as='generator') as paralelo:
            lotes = paralelo(
                delayed(_extrair_lote)(raiz, linhas[i:i + 256], extrator) for i in range(0, len(linhas), 256)
            )
            for i, lote in enumerate(lotes):
                inicio_lote = i * 256
                X[inicio_lote:inicio_lote + len(lote)] = lote
    except (OSError, ValueError, KeyError) as erro:
        resumo['inconsistencias'].append(str(erro))
        resumo['tempo_segundos'] = perf_counter() - inicio
        _escrever_relatorio(relatorio, resumo)
        raise

    saida.parent.mkdir(parents=True, exist_ok=True)
    arquivo = saida.open('xb')
    try:
        with arquivo:
            np.savez_compressed(arquivo, X=X, nomes=nomes, cenarios=CENARIOS, **metadados)
        resumo.update(estado='concluido', arquivo_sha256=sha_arquivo(saida),
                      forma=list(X.shape), tempo_segundos=perf_counter() - inicio)
        _escrever_relatorio(relatorio, resumo)
    except BaseException:
        saida.unlink()
        raise
    return resumo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trabalhadores', type=int, default=4)
    parser.add_argument('--amostra-por-grupo', type=int, help='primeiras N imagens por categoria, divisão e classe')
    args = parser.parse_args()
    caminhos = {}
    if args.amostra_por_grupo is not None:
        caminhos = {'saida': AMOSTRA / ARQUIVO.name, 'relatorio': AMOSTRA / RELATORIO.name}
    resultado = executar(trabalhadores=args.trabalhadores, amostra_por_grupo=args.amostra_por_grupo, **caminhos)
    print(f"{resultado['forma']} em {resultado['tempo_segundos']:.1f} s")
    print(f"{resultado['arquivo']} SHA-256 {resultado['arquivo_sha256']}")


if __name__ == '__main__':
    main()
