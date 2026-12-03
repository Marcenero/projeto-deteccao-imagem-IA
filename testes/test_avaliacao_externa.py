import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from avaliacao_externa.auditar import gravar_csv
from avaliacao_externa.caracteristicas import (
    COMBINACOES, EXTRATORES, MANIFESTO, abrir_original, carregar_manifesto, preparar_bases,
)
from avaliacao_externa.comparacao import bootstrap, indices_bootstrap
from avaliacao_externa.experimento import (
    CAMPOS_PREDICOES, MODELOS, calcular_metricas, carregar_predicoes, executar,
)
from experimentos.transformacoes import transformar
from preparacao_dados.imagens import preprocess_image


class AvaliacaoExternaTests(unittest.TestCase):
    def test_manifesto_integridade(self):
        if not MANIFESTO.is_file():
            self.skipTest('Manifesto experimental local indisponível.')
        self.assertEqual(len(carregar_manifesto()), 356)
        with TemporaryDirectory() as tmp:
            alterado = Path(tmp) / 'manifesto.csv'
            alterado.write_bytes(MANIFESTO.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                carregar_manifesto(alterado)

    def test_exif_rgb_e_hash_original(self):
        from avaliacao_externa.auditar import sha256

        imagem = Image.new('L', (320, 256))
        imagem.paste(255, (0, 0, 160, 256))
        exif = imagem.getexif()
        exif[274] = 6
        with TemporaryDirectory() as tmp:
            caminho = Path(tmp) / 'exif.png'
            imagem.save(caminho, exif=exif)
            r = dict(caminho_local=caminho, image_id='exif', largura=320, altura=256, formato='PNG',
                     sha256=sha256(caminho.read_bytes()))
            orientada = abrir_original(r)
            self.assertEqual((orientada.mode, orientada.size), ('RGB', (256, 320)))
            self.assertEqual(orientada.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(orientada.getpixel((0, 319)), (0, 0, 0))
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                abrir_original(dict(r, sha256='incorreto'))

    def test_bases_e_geometria_inclusive_meio_pixel(self):
        rng = np.random.default_rng(42)
        for largura, altura in ((32, 32), (256, 256), (512, 512), (512, 256), (256, 513)):
            with self.subTest(largura=largura, altura=altura):
                imagem = Image.fromarray(rng.integers(256, size=(altura, largura, 3), dtype=np.uint8))
                dados = BytesIO()
                imagem.save(dados, format='PNG')
                bases, caixa, caixa_pixels = preparar_bases(imagem)
                np.testing.assert_array_equal(bases['A'], preprocess_image(dados.getvalue(), (32, 32)))
                np.testing.assert_array_equal(bases['B'], transformar(bases['A'], 'jpeg_95'))
                np.testing.assert_array_equal(bases['C'], imagem)
                lado = min(largura, altura)
                self.assertEqual(bases['D'].size, (lado, lado))
                x, y = caixa_pixels[:2]
                np.testing.assert_array_equal(bases['D'], np.asarray(imagem)[y:y + lado, x:x + lado])
                self.assertLessEqual(caixa[0], x + .5)
                self.assertLess(x + lado - .5, caixa[2])
                self.assertLessEqual(caixa[1], y + .5)
                self.assertLess(y + lado - .5, caixa[3])

    def test_atributos_dimensoes_equivalencia_e_finitude(self):
        rng = np.random.default_rng(42)
        for cor, tamanho in (('RGB', 40), ('cinza', 13)):
            ext = EXTRATORES[cor]
            self.assertEqual(len(set(ext.NOMES)), tamanho)
            pequeno = rng.integers(256, size=(32, 32, 3), dtype=np.uint8)
            np.testing.assert_array_equal(ext.extrair(pequeno),
                                          ext.extrair(pequeno, resolucao_nativa=True))
            for altura, largura in ((256, 256), (512, 512), (256, 511)):
                imagem = rng.integers(256, size=(altura, largura, 3), dtype=np.uint8)
                valores = ext.extrair(imagem, resolucao_nativa=True)
                self.assertEqual(valores.shape, (tamanho,))
                self.assertEqual(valores.dtype, np.float64)
                self.assertTrue(np.isfinite(valores).all())
                with self.assertRaises(ValueError):
                    ext.extrair(imagem)
            uniforme = ext.extrair(np.zeros((257, 300, 3), dtype=np.uint8), resolucao_nativa=True)
            self.assertTrue(np.isfinite(uniforme).all())
            self.assertEqual(uniforme[0], 0)
            self.assertEqual(uniforme[-1], 0)
            with self.assertRaises(ValueError):
                ext.extrair(np.full((256, 256, 3), np.nan), resolucao_nativa=True)

    def test_predicoes_metricas_e_unicidade(self):
        linhas = [dict(image_id=str(i), classe=c, particao_oficial=p)
                  for i, (p, c) in enumerate((('train', 'REAL'), ('train', 'FAKE'),
                                              ('val', 'REAL'), ('val', 'FAKE')))]
        predicoes = [
            dict(image_id=r['image_id'], classe_verdadeira=r['classe'],
                 particao_oficial=r['particao_oficial'], condicao=c, cenario=s,
                 representacao=cor, modelo=m, classe_predita=r['classe'],
                 probabilidade_fake=.8 if r['classe'] == 'FAKE' else .2)
            for cor, m in MODELOS for c, s in COMBINACOES for r in reversed(linhas)
        ]
        with TemporaryDirectory() as tmp:
            caminho = Path(tmp) / 'perfeito.csv'
            gravar_csv(caminho, predicoes, CAMPOS_PREDICOES)
            tabela, robustez = calcular_metricas(*carregar_predicoes(caminho, linhas))
            self.assertEqual((len(tabela), len(robustez)), (480, 60))
            self.assertTrue(all(m['f1'] == m['auc'] == 1 and m['fp'] == m['fn'] == 0 for m in tabela))
            self.assertTrue(all(r['condicao'] in ('A', 'B') for r in robustez))
            duplicado = Path(tmp) / 'duplicado.csv'
            gravar_csv(duplicado, predicoes + predicoes[:1], CAMPOS_PREDICOES)
            with self.assertRaisesRegex(ValueError, 'duplicada'):
                carregar_predicoes(duplicado, linhas)

    def test_bootstrap_estratificado_e_pareado(self):
        y = np.tile([0, 1], 6)
        particoes = np.repeat(['train', 'val'], 6)
        i = indices_bootstrap(y, particoes, n=50)
        np.testing.assert_array_equal(i, indices_bootstrap(y, particoes, n=50))
        for p in ('train', 'val'):
            for c in (0, 1):
                self.assertTrue((((particoes[i] == p) & (y[i] == c)).sum(axis=1) == 3).all())
        previsto = 1 - y
        series = {(cor, nome, c, s): previsto for cor, nome in MODELOS for c, s in COMBINACOES}
        resultados = bootstrap(y, particoes, series, n=50)
        self.assertEqual(len(resultados), 96)
        self.assertTrue(all(r['ic_inf'] == r['ic_sup'] == r['diferenca'] == 0 for r in resultados))

    def test_protecao_de_destino(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                executar(Path(tmp), Path(tmp) / 'derivados')


if __name__ == '__main__':
    unittest.main()
