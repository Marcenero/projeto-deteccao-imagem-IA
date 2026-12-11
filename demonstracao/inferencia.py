"""Inferência local com os artefatos históricos da pesquisa."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from warnings import catch_warnings, simplefilter

import joblib
import numpy as np
from PIL import Image, ImageOps, features
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning

from avaliacao_externa.auditar import RELATORIOS, ler_csv, ler_json
from avaliacao_externa.caracteristicas import EXTRATORES, MANIFESTO, carregar_manifesto, preparar_bases
from categorias import versoes
from experimentos.transformacoes import CENARIOS, transformar
from extracao_caracteristicas import espectrais, extrair
from extracao_caracteristicas.extrair import NOMES
from melhorias import espectro_ampliado
from preparacao_dados.cifake import preprocess_cifake
from preparacao_dados.imagens import preprocess_image

RAIZ = Path(__file__).resolve().parents[1]
MVP = RAIZ / 'resultados/treinamento/relatorio.json'
INDEPENDENTE = RAIZ / 'resultados/melhorias/teste_independente'
EXTERNA = RAIZ / 'resultados/avaliacao_externa/experimento'
MANIFESTOS = {
    'CIFAKE · teste do MVP': RAIZ / 'data/preparados/cifake/manifest.csv',
    'CIFAKE · teste independente': RAIZ / 'data/preparados/cifake_teste_independente/manifest.csv',
    'GenImage · avaliação externa': RAIZ / MANIFESTO,
}
CLASSES = ('REAL', 'FAKE')
BASICOS = {'espacial': 'espaciais', 'espectral': 'espectrais', 'hibrido': 'hibridas'}


@dataclass(frozen=True)
class Exemplo:
    identificador: str
    classe: str
    caminho: Path
    digest: str
    particao: str
    tamanho: tuple[int, int] = (32, 32)
    formato: str = 'JPEG'


def listar_exemplos(fonte):
    caminho = MANIFESTOS[fonte]
    if fonte.startswith('GenImage'):
        linhas = carregar_manifesto(caminho)
        return sorted((
            Exemplo(r['image_id'], r['classe'], RAIZ / r['caminho_local'], r['sha256'],
                    r['particao_oficial'], (int(r['largura']), int(r['altura'])), r['formato'])
            for r in linhas
        ), key=lambda e: (e.particao != 'val', e.identificador))
    return [
        Exemplo(r['image_id'], CLASSES[int(r['class'])], caminho.parent / r['local_path'],
                r['sha256'], r['experimental_split'])
        for r in ler_csv(caminho)
        if r['original_split'] == 'test' and r['experimental_split'] in ('test', 'teste_independente')
    ]


def ler_exemplo(exemplo):
    dados = exemplo.caminho.read_bytes()
    if sha256(dados).hexdigest() != exemplo.digest:
        raise ValueError(f'SHA-256 da imagem divergente: {exemplo.caminho}')
    with Image.open(BytesIO(dados)) as imagem:
        if imagem.size != exemplo.tamanho or imagem.format != exemplo.formato:
            raise ValueError(f'Formato ou dimensões divergentes: {exemplo.caminho}')
    return dados


def original(dados):
    with Image.open(BytesIO(dados)) as imagem:
        if imagem.format not in ('JPEG', 'PNG'):
            raise ValueError('Selecione uma imagem JPEG ou PNG.')
        return imagem.copy()


def base_32(dados, tamanho):
    if tamanho == (32, 32):
        return preprocess_cifake(BytesIO(dados))
    return preprocess_image(dados, (32, 32))


def bases_externas(dados):
    with Image.open(BytesIO(dados)) as imagem:
        rgb = ImageOps.exif_transpose(imagem).convert('RGB')
    if min(rgb.size) < 2:
        raise ValueError('A avaliação em resolução nativa exige pelo menos 2 × 2 pixels.')
    return preparar_bases(rgb)[0]


def conferir_versoes(esperadas):
    atuais = versoes()
    atuais['scikit_learn'] = atuais['sklearn']
    atuais['codec_jpeg'] = features.version_codec('jpg')
    atuais['matplotlib'] = version('matplotlib')
    for pacote, esperada in esperadas.items():
        if pacote in atuais and atuais[pacote] != esperada:
            raise ValueError(f'Versão incompatível de {pacote}: {atuais[pacote]} (esperada {esperada}).')


def carregar_modelo(registro, nomes, versoes_esperadas):
    conferir_versoes(versoes_esperadas)
    if tuple(registro['caracteristicas']) != nomes:
        raise ValueError('A ordem dos atributos diverge da referência do modelo.')
    caminho = RAIZ / registro['arquivo'].replace('\\', '/')
    dados = caminho.read_bytes()
    if sha256(dados).hexdigest() != registro['sha256']:
        raise ValueError(f'SHA-256 do modelo divergente: {caminho}')
    with catch_warnings():
        simplefilter('error', InconsistentVersionWarning)
        modelo = joblib.load(BytesIO(dados))
    if (not isinstance(modelo, RandomForestClassifier) or list(modelo.classes_) != [0, 1]
            or modelo.n_features_in_ != len(nomes)
            or tuple(getattr(modelo, 'feature_names_in_', nomes)) != nomes):
        raise ValueError(f'Modelo incompatível com os atributos ou classes: {caminho}')
    return modelo


def modelo_basico(tipo):
    relatorio = ler_json(MVP)
    return carregar_modelo(relatorio['modelos'][tipo], NOMES[BASICOS[tipo]], relatorio['versoes'])


def modelo_robustez(representacao, aumentado):
    ampliada = representacao == 'Ampliada'
    nomes = espectro_ampliado.NOMES if ampliada else espectrais.NOMES
    regime = 'aumentado' if aumentado else 'original'
    chave = f'espectral_{regime}' + ('_ampliado' if ampliada else '')
    registro = ler_json(INDEPENDENTE / 'protocolo_avaliacao.json')['modelos'][chave]
    relatorio = ler_json(INDEPENDENTE / 'avaliacao/relatorio.json')
    if registro['sha256'] != relatorio['modelos_sha256'][chave]:
        raise ValueError(f'As referências de SHA-256 divergem para {chave}.')
    return carregar_modelo(registro, nomes, relatorio['versoes'])


def modelo_externo(cor, regime):
    relatorio = ler_json(RAIZ / RELATORIOS[cor])
    nomes = EXTRATORES[cor].NOMES
    if (tuple(relatorio['nomes']) != nomes or relatorio['classe_positiva'] != 'FAKE'
            or relatorio['regra_decisao'] != 'argmax das probabilidades; empate favorece REAL'):
        raise ValueError(f'Relatório incompatível com a representação {cor}.')
    externo = ler_json(EXTERNA / 'relatorio.json')
    registro = relatorio['modelos'][regime]
    referencia = next(r for r in externo['modelos'] if (r['representacao'], r['modelo']) == (cor, regime))
    if registro['sha256'] != referencia['sha256']:
        raise ValueError(f'As referências de SHA-256 divergem para {cor}/{regime}.')
    conferir_versoes(externo['versoes'])
    return carregar_modelo(registro, nomes, relatorio['versoes'])


def prever(modelo, vetores):
    matriz = np.asarray(vetores)
    if matriz.ndim != 2 or matriz.shape[1] != modelo.n_features_in_ or not np.isfinite(matriz).all():
        raise ValueError('A matriz de atributos é incompatível com o modelo.')
    with joblib.parallel_backend('sequential'):
        escores = modelo.predict_proba(matriz)
    return [(CLASSES[p.argmax()], float(p[0]), float(p[1])) for p in escores]


def atributos_basicos(imagem, tipo):
    chave = BASICOS[tipo]
    return NOMES[chave], extrair(imagem)[chave]


def cenarios_espectrais(base, representacao):
    imagens = {cenario: transformar(base, cenario) for cenario in CENARIOS}
    if representacao == 'Ampliada':
        return imagens, espectro_ampliado.NOMES, [espectro_ampliado.extrair(i)[0] for i in imagens.values()]
    return imagens, espectrais.NOMES, [espectrais.extrair(i) for i in imagens.values()]


def atributos_externos(bases, cor):
    extrator = EXTRATORES[cor]
    vetores = {
        condicao: extrator.extrair(imagem, resolucao_nativa=condicao in ('C', 'D'))
        for condicao, imagem in bases.items()
    }
    return extrator.NOMES, vetores
