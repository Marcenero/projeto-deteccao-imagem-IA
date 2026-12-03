"""Características espaciais calculadas sobre pixels RGB normalizados."""
import numpy as np
from PIL import Image

CANAIS = ('r', 'g', 'b')
NOMES = (tuple(f'media_{c}' for c in CANAIS) + tuple(f'desvio_{c}' for c in CANAIS)
         + tuple(f'hist_{c}_{i}' for c in CANAIS for i in range(8))
         + ('corr_rg', 'corr_rb', 'corr_gb')
         + tuple(f'dif_horizontal_{c}' for c in CANAIS)
         + tuple(f'dif_vertical_{c}' for c in CANAIS) + ('variancia_laplaciano',))

def rgb_float(imagem, *, resolucao_nativa=False):
    if isinstance(imagem, Image.Image):
        a = np.asarray(imagem.convert('RGB'), dtype=np.float64) / 255.0
    else:
        original = np.asarray(imagem)
        a = original.astype(np.float64)
        if np.issubdtype(original.dtype, np.integer):
            a = a / 255.0
    forma_valida = (a.ndim == 3 and a.shape[2] == 3 and min(a.shape[:2]) >= 2
                    if resolucao_nativa else a.shape == (32, 32, 3))
    if not forma_valida or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        dimensoes = 'com ambos os eixos de pelo menos 2 pixels' if resolucao_nativa else '32 × 32'
        raise ValueError(f'Esperado RGB {dimensoes} com valores finitos entre 0 e 1 (ou inteiros 0 a 255).')
    return a

def cinza(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])

def histograma_normalizado(canal):
    return np.histogram(canal, bins=8, range=(0, 1))[0] / canal.size

def diferencas_medias(pixels):
    horizontal = np.abs(np.diff(pixels, axis=1)).mean(axis=(0, 1))
    vertical = np.abs(np.diff(pixels, axis=0)).mean(axis=(0, 1))
    return horizontal, vertical

def variancia_laplaciano(canal):
    p = np.pad(canal, 1, mode='edge')
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4*canal
    return lap.var()

def extrair(imagem, *, resolucao_nativa=False):
    a = rgb_float(imagem, resolucao_nativa=resolucao_nativa)
    valores = list(a.mean(axis=(0, 1))) + list(a.std(axis=(0, 1)))
    for i in range(3):
        valores.extend(histograma_normalizado(a[:, :, i]))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        x, y = a[:, :, i].ravel(), a[:, :, j].ravel()
        x, y = x - x.mean(), y - y.mean()
        den = np.sqrt(np.dot(x, x) * np.dot(y, y))
        valores.append(float(np.dot(x, y) / den) if den > 1e-24 else 0.0)
    horizontal, vertical = diferencas_medias(a)
    valores.extend(horizontal)
    valores.extend(vertical)
    valores.append(variancia_laplaciano(cinza(a)))
    return np.asarray(valores, dtype=np.float64)
