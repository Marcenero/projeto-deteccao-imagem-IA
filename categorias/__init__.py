"""Experimento multicategoria no CIFAKE: especialistas, generalistas e transferência.

Etapas, executadas a partir da raiz do projeto:

    python -m categorias.selecao          # manifesto com todas as imagens das categorias
    python -m categorias.caracteristicas  # 48 atributos por imagem e cenário
    python -m categorias.experimento      # treino, avaliação, bootstrap e figuras
"""
import csv
import hashlib
import json
import platform
from pathlib import Path

import yaml

RAIZ = Path('data/raw/cifake')
SAIDA = Path('resultados/categorias')
DERIVADOS = Path('data/derivados/categorias')
MODELOS = Path('models/categorias')
MANIFESTO = SAIDA / 'manifesto.csv'
DIVISOES = ('treino', 'validacao', 'teste')


def carregar_config(caminho='config.yaml'):
    cfg = yaml.safe_load(Path(caminho).read_text(encoding='utf-8-sig'))
    return cfg['categorias'], cfg['random_forest']


def sha_arquivo(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def ler_csv(caminho):
    with Path(caminho).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def escrever_csv(caminho, linhas, campos=None):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open('w', encoding='utf-8', newline='') as f:
        escritor = csv.DictWriter(f, fieldnames=list(campos or linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def escrever_json(caminho, dados):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    Path(caminho).write_text(json.dumps(dados, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def versoes():
    import joblib
    import numpy
    import PIL
    import scipy
    import sklearn
    return {'python': platform.python_version(), 'numpy': numpy.__version__,
            'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
            'pillow': PIL.__version__, 'joblib': joblib.__version__}
