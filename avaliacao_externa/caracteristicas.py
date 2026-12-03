"""Extrai os atributos espaciais externos usando apenas combinações executáveis."""

from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from avaliacao_externa.auditar import RESULTADOS, ler_csv, sha256
from controle_cor import espaciais as cinza
from experimentos.transformacoes import CENARIOS, transformar
from extracao_caracteristicas import espaciais as rgb


MANIFESTO = RESULTADOS / 'manifesto.csv'
HASH_MANIFESTO = '07f215769fa3d65f7c2f25c2b2b1c837e9e2fb512dd2d51aeb016dd0bf9f674f'
COTAS = {(p, c): n for p, n in (('train', 139), ('val', 39)) for c in ('REAL', 'FAKE')}
COMBINACOES = tuple((c, s) for c in ('A', 'B') for s in CENARIOS) + (
    ('C', 'original'), ('D', 'original'),
)
EXTRATORES = {'RGB': rgb, 'cinza': cinza}


def carregar_manifesto(caminho=MANIFESTO):
    if sha256(caminho.read_bytes()) != HASH_MANIFESTO:
        raise ValueError('SHA-256 do manifesto definitivo divergente.')
    linhas = ler_csv(caminho)
    for campo in ('image_id', 'sha256', 'caminho_local'):
        if len({r[campo] for r in linhas}) != len(linhas):
            raise ValueError(f'Campo duplicado no manifesto: {campo}')
    if Counter((r['particao_oficial'], r['classe']) for r in linhas) != COTAS:
        raise ValueError('Cotas do manifesto divergentes.')
    return linhas


def abrir_original(registro):
    dados = Path(registro['caminho_local']).read_bytes()
    if sha256(dados) != registro['sha256']:
        raise ValueError(f'SHA-256 divergente: {registro["image_id"]}')
    esperado = (int(registro['largura']), int(registro['altura']))
    with Image.open(BytesIO(dados)) as original:
        if original.size != esperado or min(esperado) < 256 or original.format != registro['formato']:
            raise ValueError(f'Dimensões ou formato divergentes: {registro["image_id"]}')
        return ImageOps.exif_transpose(original).convert('RGB')


def preparar_bases(imagem):
    largura, altura = imagem.size
    lado = min(largura, altura)
    x, y = (largura - lado) / 2, (altura - lado) / 2
    caixa = (x, y, x + lado, y + lado)
    # Centros de pixels dentro da caixa semiaberta. As coordenadas são inteiras ou semi-inteiras.
    caixa_pixels = tuple(int(coord) for coord in caixa)
    reduzida = imagem.resize((32, 32), Image.Resampling.LANCZOS, box=caixa)
    bases = {'A': reduzida, 'B': transformar(reduzida, 'jpeg_95'),
             'C': imagem, 'D': imagem.crop(caixa_pixels)}
    return bases, caixa, caixa_pixels


def extrair(linhas):
    matrizes = {cor: np.empty((len(linhas), len(COMBINACOES), len(extrator.NOMES)))
                for cor, extrator in EXTRATORES.items()}
    dimensoes = []
    for i, linha in enumerate(linhas):
        bases, caixa, caixa_pixels = preparar_bases(abrir_original(linha))
        for condicao, base in bases.items():
            dimensoes.append(dict(
                image_id=linha['image_id'], condicao=condicao, largura=base.width, altura=base.height,
                largura_orientada=bases['C'].width, altura_orientada=bases['C'].height,
                caixa_geometrica=','.join(map(str, caixa)) if condicao != 'C' else '',
                caixa_pixels=','.join(map(str, caixa_pixels)) if condicao == 'D' else '',
            ))
        for j, (condicao, cenario) in enumerate(COMBINACOES):
            nativa = condicao in ('C', 'D')
            imagem = bases[condicao] if nativa else transformar(bases[condicao], cenario)
            for cor, extrator in EXTRATORES.items():
                matrizes[cor][i, j] = extrator.extrair(imagem, resolucao_nativa=nativa)
    if not all(np.isfinite(matriz).all() for matriz in matrizes.values()):
        raise ValueError('A extração devolveu atributos não finitos.')
    return matrizes, dimensoes
