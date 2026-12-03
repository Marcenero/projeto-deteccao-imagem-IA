"""Extrai 48 atributos por imagem e cenário para o experimento multicategoria.

Para cada imagem do manifesto, aplica os sete cenários de
``experimentos.transformacoes`` e calcula as 40 características espaciais e as
8 espectrais ampliadas (E1, E2, E3, B2, B3, B4, centróide e entropia). As cinco
representações do estudo são fatias desse vetor: espacial ``[0:40]``, espectral
``[40:43]``, híbrida ``[0:43]``, espectral ampliada ``[40:48]`` e híbrida
ampliada ``[0:48]``, a mesma convenção de ``melhorias.avaliacao_independente``.

O resultado vai para ``data/derivados/categorias/caracteristicas.npz``, que fica
fora do Git; o SHA-256 dele é registrado em ``resultados/categorias``.
"""
import hashlib
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from experimentos.transformacoes import CENARIOS, PARAMETROS, transformar
from extracao_caracteristicas import espaciais, NOMES_ESPACIAIS
from melhorias.espectro_ampliado import extrair as espectro_ampliado, NOMES as NOMES_AMPLIADOS
from preparacao_dados.cifake import preprocess_cifake
from . import RAIZ, SAIDA, DERIVADOS, MANIFESTO, escrever_json, ler_csv, sha_arquivo, versoes

NOMES = NOMES_ESPACIAIS + NOMES_AMPLIADOS
ARQUIVO = DERIVADOS / 'caracteristicas.npz'


def vetores(caminho, sha256):
    """Matriz 7 x 48 (cenários x atributos) e marcação de energia espectral nula."""
    dados = Path(caminho).read_bytes()
    if hashlib.sha256(dados).hexdigest() != sha256:
        raise ValueError(f'Hash divergente: {caminho}')
    imagem = preprocess_cifake(BytesIO(dados))
    saida = np.empty((len(CENARIOS), len(NOMES)), dtype=np.float64)
    nula = np.zeros(len(CENARIOS), dtype=bool)
    for j, cenario in enumerate(CENARIOS):
        t = transformar(imagem, cenario)
        espectral, diagnostico = espectro_ampliado(t)
        saida[j, :40] = espaciais.extrair(t)
        saida[j, 40:] = espectral
        nula[j] = diagnostico['energia_nula']
    if not np.isfinite(saida).all():
        raise ValueError(f'Vetor não finito: {caminho}')
    return saida, nula


def _lote(itens):
    return [vetores(c, s) for c, s in itens]


def main():
    inicio = time.perf_counter()
    manifesto = ler_csv(MANIFESTO)
    itens = [(RAIZ / r['image_id'], r['sha256']) for r in manifesto]
    lotes = [itens[i:i + 300] for i in range(0, len(itens), 300)]
    resultados = Parallel(n_jobs=-1)(delayed(_lote)(lote) for lote in lotes)
    pares = [x for lote in resultados for x in lote]
    X = np.stack([v for v, _ in pares])
    nula = np.stack([n for _, n in pares])
    DERIVADOS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARQUIVO, X=X, energia_nula=nula,
                        image_id=np.array([r['image_id'] for r in manifesto]),
                        nomes=np.array(NOMES), cenarios=np.array(CENARIOS))
    escrever_json(SAIDA / 'caracteristicas.json', {
        'manifesto_sha256': sha_arquivo(MANIFESTO), 'arquivo': ARQUIVO.as_posix(),
        'arquivo_sha256': sha_arquivo(ARQUIVO), 'forma': list(X.shape),
        'cenarios': list(CENARIOS), 'transformacoes': PARAMETROS, 'nomes': list(NOMES),
        'energia_nula': [{'image_id': manifesto[i]['image_id'], 'cenario': CENARIOS[j]}
                         for i, j in zip(*np.nonzero(nula))],
        'tempo_segundos': time.perf_counter() - inicio, 'versoes': versoes()})
    print('Concluído:', X.shape, f'{time.perf_counter() - inicio:.1f} s', 'energia nula:', int(nula.sum()))


if __name__ == '__main__':
    main()
