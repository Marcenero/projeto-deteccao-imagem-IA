"""Características espaciais calculadas sobre um único canal de luminância."""

import numpy as np

from extracao_caracteristicas.espaciais import (
    cinza, diferencas_medias, histograma_normalizado, rgb_float, variancia_laplaciano,
)

NOMES = (
    'media_intensidade', 'desvio_intensidade',
    *(f'hist_intensidade_{i}' for i in range(8)),
    'dif_horizontal', 'dif_vertical', 'variancia_laplaciano',
)


def extrair(imagem, *, resolucao_nativa=False):
    luminancia = cinza(rgb_float(imagem, resolucao_nativa=resolucao_nativa))
    horizontal, vertical = diferencas_medias(luminancia)
    return np.array([
        luminancia.mean(), luminancia.std(), *histograma_normalizado(luminancia),
        horizontal, vertical, variancia_laplaciano(luminancia),
    ], dtype=np.float64)
