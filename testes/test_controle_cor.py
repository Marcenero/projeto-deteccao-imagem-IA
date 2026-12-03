import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from categorias import sha_arquivo
from controle_cor.caracteristicas import METADADOS, executar
from controle_cor.espaciais import NOMES, extrair
from experimentos.transformacoes import CENARIOS, transformar
from preparacao_dados.cifake import preprocess_cifake


class EspaciaisCinzaTests(unittest.TestCase):
    def test_conversao_dos_canais_rgb(self):
        imagem = np.zeros((32, 32, 3), dtype=np.uint8)
        for canal, peso in enumerate((0.299, 0.587, 0.114)):
            with self.subTest(canal=canal):
                imagem[:, :, :] = 0
                imagem[:, :, canal] = 255
                self.assertAlmostEqual(extrair(imagem)[0], peso, places=15)

    def test_ordem_e_imagens_constantes(self):
        self.assertEqual(NOMES, (
            'media_intensidade', 'desvio_intensidade',
            'hist_intensidade_0', 'hist_intensidade_1', 'hist_intensidade_2', 'hist_intensidade_3',
            'hist_intensidade_4', 'hist_intensidade_5', 'hist_intensidade_6', 'hist_intensidade_7',
            'dif_horizontal', 'dif_vertical', 'variancia_laplaciano',
        ))
        for intensidade, intervalo in ((0, 0), (102, 3), (255, 7)):
            with self.subTest(intensidade=intensidade):
                vetor = extrair(Image.new('RGB', (32, 32), (intensidade,) * 3))
                esperado = np.zeros(13)
                esperado[0] = intensidade / 255
                esperado[intervalo + 2] = 1
                self.assertEqual(vetor.dtype, np.float64)
                np.testing.assert_allclose(vetor, esperado, atol=1e-15, rtol=0)

    def test_histograma_normalizado(self):
        niveis = (np.arange(8) + 0.5) / 8
        imagem = np.broadcast_to(np.repeat(niveis, 4)[None, :, None], (32, 32, 3))
        histograma = extrair(imagem)[2:10]
        np.testing.assert_array_equal(histograma, np.full(8, 0.125))
        self.assertEqual(histograma.sum(), 1)

    def test_diferencas_por_eixo_e_laplaciano(self):
        imagem = np.zeros((32, 32, 3), dtype=np.uint8)
        imagem[:, 16:] = 255
        np.testing.assert_allclose(extrair(imagem)[10:], [1/31, 0, 2/32], atol=1e-15, rtol=0)
        np.testing.assert_allclose(extrair(imagem.transpose(1, 0, 2))[10:],
                                   [0, 1/31, 2/32], atol=1e-15, rtol=0)
        imagem.fill(0)
        imagem[0, 0] = 255
        self.assertAlmostEqual(extrair(imagem)[12], 6/1024, places=15)


class ExtracaoCinzaTests(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        pasta = Path(temporario.name)
        self.argumentos = {
            'raiz': pasta / 'cifake',
            'manifesto': pasta / 'manifesto.csv',
            'selecao': pasta / 'selecao.json',
            'saida': pasta / 'dados' / 'caracteristicas.npz',
            'relatorio': pasta / 'relatorios' / 'caracteristicas.json',
            'trabalhadores': 1,
        }
        self.linhas = []
        imagens = (
            ('test/FAKE/2.jpg', 'aviao', 1, 'test', 'teste', 0),
            ('train/REAL/1 (2).jpg', 'automovel', 0, 'train', 'treino', 0),
            ('test/FAKE/1.jpg', 'aviao', 1, 'test', 'teste', 1),
        )
        for i, metadados in enumerate(imagens):
            caminho = self.argumentos['raiz'] / metadados[0]
            caminho.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.random.default_rng(i).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(caminho)
            self.linhas.append(dict(zip(METADADOS, metadados), sha256=sha_arquivo(caminho)))
        manifesto = self.argumentos['manifesto']
        with manifesto.open('w', encoding='utf-8', newline='') as arquivo:
            escritor = csv.DictWriter(arquivo, fieldnames=(*METADADOS, 'sha256'))
            escritor.writeheader()
            escritor.writerows(self.linhas)
        self.argumentos['selecao'].write_text(json.dumps({
            'manifesto_sha256': sha_arquivo(manifesto), 'imagens_no_manifesto': len(self.linhas),
        }), encoding='utf-8')

    def test_cenarios_metadados_ordem_e_integridade(self):
        relatorio = executar(**self.argumentos)
        caminho = self.argumentos['saida']
        self.assertEqual(relatorio['forma'], [3, 7, 13])
        self.assertEqual(relatorio['inconsistencias'], [])
        self.assertEqual(relatorio['arquivo_sha256'], sha_arquivo(caminho))
        self.assertEqual(relatorio['manifesto_sha256'], sha_arquivo(self.argumentos['manifesto']))
        with np.load(caminho, allow_pickle=False) as dados:
            self.assertEqual(tuple(dados['nomes']), NOMES)
            self.assertEqual(tuple(dados['cenarios']), CENARIOS)
            self.assertEqual(dados['X'].shape, (3, 7, 13))
            self.assertTrue(np.isfinite(dados['X']).all())
            for campo in METADADOS:
                self.assertEqual(dados[campo].tolist(), [r[campo] for r in self.linhas])
            for i, linha in enumerate(self.linhas):
                imagem = preprocess_cifake(self.argumentos['raiz'] / linha['image_id'])
                for j, cenario in enumerate(CENARIOS):
                    np.testing.assert_array_equal(dados['X'][i, j], extrair(transformar(imagem, cenario)))
        texto = self.argumentos['relatorio'].read_bytes()
        with self.assertRaises(FileExistsError):
            executar(**self.argumentos)
        self.assertEqual(self.argumentos['relatorio'].read_bytes(), texto)
        self.assertEqual(sha_arquivo(caminho), relatorio['arquivo_sha256'])

    def test_amostra_preserva_ordem_e_grupos(self):
        executar(**self.argumentos, amostra_por_grupo=1)
        with np.load(self.argumentos['saida'], allow_pickle=False) as dados:
            self.assertEqual(dados['image_id'].tolist(), [r['image_id'] for r in self.linhas[:2]])
            self.assertEqual(dados['X'].shape, (2, 7, 13))

    def test_jpeg_alterado_registra_falha(self):
        caminho = self.argumentos['raiz'] / self.linhas[0]['image_id']
        caminho.write_bytes(b'adulterado')
        with self.assertRaisesRegex(ValueError, 'SHA-256 divergente'):
            executar(**self.argumentos)
        self.assertFalse(self.argumentos['saida'].exists())
        relatorio = json.loads(self.argumentos['relatorio'].read_text(encoding='utf-8'))
        self.assertEqual(relatorio['estado'], 'falha')
        self.assertIn(self.linhas[0]['image_id'], relatorio['inconsistencias'][0].replace('\\', '/'))

    def test_manifesto_alterado_e_rejeitado(self):
        with self.argumentos['manifesto'].open('ab') as arquivo:
            arquivo.write(b'\r\n')
        with self.assertRaisesRegex(ValueError, 'SHA-256 do manifesto diverge'):
            executar(**self.argumentos)
        self.assertFalse(self.argumentos['saida'].exists())
