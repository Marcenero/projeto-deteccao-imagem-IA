"""Seleciona todas as imagens das categorias do CIFAKE pelo sufixo do nome do arquivo.

No CIFAKE v3, o número entre parênteses no nome é o índice da classe CIFAR-10
mais um: ``1000 (2).jpg`` é automóvel (índice 1). Arquivos sem sufixo, como
``1000.jpg``, pertencem ao índice 0 (avião). Cada sufixo tem 5.000 imagens por
classe no treino oficial e 1.000 no teste oficial, tanto em REAL quanto em FAKE.

Divisões por categoria e classe:
- validação: as primeiras ``validacao_por_classe`` imagens do treino oficial,
  embaralhado com ``random.Random(f"{seed}:{categoria}:{classe}")``;
- treino: o restante do treino oficial; a coluna ``ordem`` guarda a posição no
  embaralhamento e define os subconjuntos aninhados da curva de aprendizado e
  do generalista balanceado;
- teste: o teste oficial, sem duplicatas exatas (SHA-256) de imagens de treino
  e validação e sem quase duplicatas (dHash de 64 bits, distância de Hamming
  <= ``limiar_dhash``) de qualquer imagem de treino ou validação das categorias.
"""
import argparse
import hashlib
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image

from preparacao_dados.cifake import preprocess_cifake
from . import RAIZ, SAIDA, MANIFESTO, DIVISOES, carregar_config, escrever_csv, escrever_json, sha_arquivo, versoes

PADRAO = re.compile(r'^\d+(?: \((\d+)\))?\.jpg$')
CLASSES = (('REAL', 0), ('FAKE', 1))
CAMPOS = ('image_id', 'categoria', 'indice_cifar10', 'classe', 'particao_original',
          'divisao', 'ordem', 'sha256', 'dhash')
ESPERADO = {'train': 5000, 'test': 1000}


def indice_cifar10(nome):
    """Índice CIFAR-10 a partir do nome do arquivo CIFAKE."""
    m = PADRAO.match(nome)
    if m is None:
        raise ValueError(f'Nome fora do padrão CIFAKE: {nome}')
    if m.group(1) is None:
        return 0
    sufixo = int(m.group(1))
    if not 2 <= sufixo <= 10:
        raise ValueError(f'Sufixo inesperado: {nome}')
    return sufixo - 1


def dhash_bytes(dados):
    """Mesmo dHash de 64 bits de ``preparacao_independente.preparar.dhash``."""
    with Image.open(BytesIO(dados)) as im:
        a = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits((a[:, 1:] > a[:, :-1]).flatten()).tobytes(), 'big')


def _ler(item):
    caminho, base = item
    dados = caminho.read_bytes()
    preprocess_cifake(BytesIO(dados))  # recusa imagens que não sejam 32 x 32 decodificáveis
    return {**base, 'sha256': hashlib.sha256(dados).hexdigest(), 'dhash': dhash_bytes(dados)}


def inventariar(raiz, indices):
    """Lista, confere e calcula hashes das imagens das categorias pedidas."""
    por_indice = {v: k for k, v in indices.items()}
    itens = []
    for particao in ('train', 'test'):
        for nome, classe in CLASSES:
            pasta = raiz / particao / nome
            if not pasta.is_dir():
                raise ValueError(f'Pasta ausente: {pasta}')
            for p in sorted(pasta.iterdir()):
                if not p.is_file():
                    continue
                i = indice_cifar10(p.name)
                if i in por_indice:
                    itens.append((p, {'image_id': f'{particao}/{nome}/{p.name}', 'categoria': por_indice[i],
                                      'indice_cifar10': i, 'classe': classe, 'particao_original': particao}))
    with ThreadPoolExecutor(max_workers=16) as ex:
        linhas = list(ex.map(_ler, itens, chunksize=64))
    contagem = Counter((r['categoria'], r['particao_original'], r['classe']) for r in linhas)
    for cat in indices:
        for particao, n in ESPERADO.items():
            for _, classe in CLASSES:
                if contagem[(cat, particao, classe)] != n:
                    raise ValueError(f'Contagem inesperada em {cat}/{particao}/{classe}: '
                                     f'{contagem[(cat, particao, classe)]} (esperado {n})')
    return linhas


def distancias_minimas(consultas, referencia, bloco=256):
    """Menor distância de Hamming de cada consulta à referência e o índice do par."""
    consultas = np.asarray(consultas, dtype=np.uint64)
    referencia = np.asarray(referencia, dtype=np.uint64)
    dist = np.empty(len(consultas), dtype=np.int64)
    par = np.empty(len(consultas), dtype=np.int64)
    for i in range(0, len(consultas), bloco):
        d = np.bitwise_count(consultas[i:i + bloco, None] ^ referencia[None, :])
        par[i:i + bloco] = d.argmin(axis=1)
        dist[i:i + bloco] = d.min(axis=1)
    return dist, par


def dividir(linhas, seed, validacao_por_classe, limiar):
    """Aplica as exclusões e define treino, validação e teste."""
    exclusoes = []
    vistos = {}
    unicas = []
    # Treino antes do teste: em duplicatas exatas, a cópia do teste é a excluída.
    for r in sorted(linhas, key=lambda r: (r['particao_original'] != 'train', r['image_id'])):
        if r['sha256'] in vistos:
            exclusoes.append({'image_id': r['image_id'], 'categoria': r['categoria'], 'classe': r['classe'],
                              'motivo': 'sha256_duplicado', 'par': vistos[r['sha256']], 'distancia_hamming': 0})
            continue
        vistos[r['sha256']] = r['image_id']
        unicas.append(r)

    oficiais_treino = [r for r in unicas if r['particao_original'] == 'train']
    oficiais_teste = [r for r in unicas if r['particao_original'] == 'test']
    dist, par = distancias_minimas([r['dhash'] for r in oficiais_teste], [r['dhash'] for r in oficiais_treino])
    teste = []
    for r, d, j in zip(oficiais_teste, dist, par):
        if d <= limiar:
            exclusoes.append({'image_id': r['image_id'], 'categoria': r['categoria'], 'classe': r['classe'],
                              'motivo': 'dhash_proximo_treino', 'par': oficiais_treino[j]['image_id'],
                              'distancia_hamming': int(d)})
        else:
            teste.append(r)

    manifesto = []
    categorias = sorted({r['categoria'] for r in linhas})
    for cat in categorias:
        for _, classe in CLASSES:
            grupo = sorted((r for r in oficiais_treino if r['categoria'] == cat and r['classe'] == classe),
                           key=lambda r: r['image_id'])
            if len(grupo) <= validacao_por_classe:
                raise ValueError(f'Imagens insuficientes para validação em {cat}/{classe}')
            Random(f'{seed}:{cat}:{classe}').shuffle(grupo)
            manifesto += [{**r, 'divisao': 'validacao', 'ordem': i} for i, r in enumerate(grupo[:validacao_por_classe])]
            manifesto += [{**r, 'divisao': 'treino', 'ordem': i} for i, r in enumerate(grupo[validacao_por_classe:])]
            grupo = sorted((r for r in teste if r['categoria'] == cat and r['classe'] == classe),
                           key=lambda r: r['image_id'])
            manifesto += [{**r, 'divisao': 'teste', 'ordem': i} for i, r in enumerate(grupo)]
    manifesto.sort(key=lambda r: (r['categoria'], DIVISOES.index(r['divisao']), r['classe'], r['ordem']))
    exclusoes.sort(key=lambda r: (r['categoria'], r['classe'], r['image_id']))
    return manifesto, exclusoes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raiz', type=Path, default=RAIZ)
    args = parser.parse_args()
    inicio = time.perf_counter()
    cfg, _ = carregar_config()
    linhas = inventariar(args.raiz, cfg['indices_cifar10'])
    manifesto, exclusoes = dividir(linhas, cfg['seed'], cfg['validacao_por_classe'], cfg['limiar_dhash'])
    for r in manifesto:
        r['dhash'] = f"{r['dhash']:016x}"
    escrever_csv(MANIFESTO, manifesto, CAMPOS)
    escrever_csv(SAIDA / 'exclusoes.csv', exclusoes,
                 ('image_id', 'categoria', 'classe', 'motivo', 'par', 'distancia_hamming'))
    contagens = Counter((r['categoria'], r['divisao'], r['classe']) for r in manifesto)
    resumo = [{'categoria': c, 'divisao': d, 'real': contagens[(c, d, 0)], 'fake': contagens[(c, d, 1)],
               'total': contagens[(c, d, 0)] + contagens[(c, d, 1)]}
              for c in sorted(cfg['indices_cifar10']) for d in DIVISOES]
    escrever_csv(SAIDA / 'resumo_selecao.csv', resumo)
    escrever_json(SAIDA / 'selecao.json', {
        'manifesto_sha256': sha_arquivo(MANIFESTO), 'configuracao': cfg,
        'regra_categoria': 'sufixo do nome = indice CIFAR-10 + 1; sem sufixo = indice 0 (aviao)',
        'imagens_inventariadas': len(linhas), 'imagens_no_manifesto': len(manifesto),
        'exclusoes': dict(Counter(r['motivo'] for r in exclusoes)),
        'contagens': resumo, 'tempo_segundos': time.perf_counter() - inicio, 'versoes': versoes()})
    for r in resumo:
        print(f"{r['categoria']:<10} {r['divisao']:<10} REAL {r['real']:>5}  FAKE {r['fake']:>5}")
    print('Exclusões:', dict(Counter((r['categoria'], r['motivo']) for r in exclusoes)))


if __name__ == '__main__':
    main()
