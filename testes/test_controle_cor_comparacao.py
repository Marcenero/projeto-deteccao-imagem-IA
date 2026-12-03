import tempfile
import unittest
from pathlib import Path

import numpy as np

from analise_resultados.incerteza import indices_estratificados, metricas_amostras
from categorias import sha_arquivo
from controle_cor.comparacao import (
    CENARIOS, CONFIGURACAO, PRINCIPAIS, alinhar_grupo, bootstrap_f1,
    carregar_predicoes, diferencas, executar, medias_agregadas,
)


class PareamentoCinzaTests(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.npz = Path(temporario.name) / 'predicoes.npz'
        self.ids = np.array(['A', 'B', 'C', 'D'])
        self.y = np.array([0, 1, 0, 1])
        self.metas = {('aviao', 'teste'): (self.ids, self.y)}
        self.chave = f'especialista_aviao__{CONFIGURACAO}__teste__aviao'
        self.p = np.arange(28).reshape(4, 7) / 27

    def gravar(self, **mudancas):
        perm = [2, 3, 1, 0]
        campos = {'cenarios': CENARIOS, 'aviao__teste__image_id': self.ids[perm],
                  'aviao__teste__y': self.y[perm], f'{self.chave}__p': self.p[perm],
                  f'{self.chave}__classe': self.p[perm] > .5}
        campos.update(mudancas)
        np.savez(self.npz, **{k: v for k, v in campos.items() if v is not None})
        return {'cenarios': CENARIOS, 'predicoes_sha256': sha_arquivo(self.npz), 'predicoes_individuais': 28}

    def ler(self, rel):
        return carregar_predicoes(self.npz, rel, self.metas, ('especialista_aviao',))

    def test_alinha_probabilidades_e_classes_por_identificador(self):
        chave = ('especialista_aviao', 'aviao', 'teste')
        p, classe = self.ler(self.gravar())[chave]
        np.testing.assert_array_equal(p, self.p)
        np.testing.assert_array_equal(classe, self.p > .5)

    def test_rejeita_ausentes_duplicados_e_particao_incompativel(self):
        for alteracao, mensagem in (
            ({'aviao__teste__image_id': ['A', 'A', 'C', 'D']}, 'IDs ausentes, duplicados'),
            ({'aviao__teste__image_id': ['A', 'B', 'C', 'OUTRA_PARTICAO']}, 'IDs ausentes, duplicados'),
            ({'aviao__teste__image_id': None}, 'IDs ausentes'),
            ({f'{self.chave}__p': None}, 'Predições ausentes'),
            ({f'{self.chave}__classe': np.zeros((3, 7))}, 'Dimensão divergente'),
        ):
            with self.subTest(alteracao=alteracao), self.assertRaisesRegex(ValueError, mensagem):
                self.ler(self.gravar(**alteracao))

    def test_rejeita_cenarios_e_classes_divergentes(self):
        for alteracao, mensagem in (({'cenarios': CENARIOS[::-1]}, 'Ordem dos cenários'),
                                    ({'aviao__teste__y': [1, 1, 1, 0]}, 'Classes reais'),
                                    ({'aviao__teste__y': None}, 'Classes reais ausentes'),
                                    ({f'{self.chave}__classe': np.full((4, 7), 2)}, 'Probabilidades ou classes')):
            with self.subTest(alteracao=alteracao), self.assertRaisesRegex(ValueError, mensagem):
                self.ler(self.gravar(**alteracao))

    def test_hash_e_protecao_de_saida(self):
        rel = self.gravar()
        with self.npz.open('ab') as f:
            f.write(b'bytes adicionais')
        with self.assertRaisesRegex(ValueError, 'SHA-256 divergente'):
            self.ler(rel)
        with self.assertRaises(FileExistsError):
            executar(self.npz.parent)
        self.assertTrue(self.npz.exists())

    def test_formato_antigo_pode_obter_rotulos_do_manifesto(self):
        perm = [2, 3, 1, 0]
        ordem = alinhar_grupo(self.ids[perm], None, self.ids, self.y)
        np.testing.assert_array_equal(self.ids[perm][ordem], self.ids)


class DiferencasPareadasTests(unittest.TestCase):
    def test_diferenca_cinza_menos_rgb(self):
        res = diferencas({'f1': .7, 'fp': 5}, {'f1': .85, 'fp': 2}, ('f1', 'fp'))
        self.assertAlmostEqual(res['dif_f1'], .15)
        self.assertEqual(res['dif_fp'], -3)

    def test_bootstrap_preserva_a_mesma_imagem_e_seus_cenarios(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        rgb = np.array([1, 0, 0, 1, 0, 0])
        cinza = np.array([1, 1, 0, 1, 1, 0])
        a = np.column_stack((rgb, rgb, cinza))
        b = np.column_stack((cinza, cinza, rgb))
        seed = [42, 1]
        ra, rb = bootstrap_f1(y, a, b, 40, seed)
        indices = indices_estratificados(y, 40, seed=seed)
        for j in range(a.shape[1]):
            np.testing.assert_array_equal(ra[:, j], metricas_amostras(y, a[:, j], indices)[0])
            np.testing.assert_array_equal(rb[:, j], metricas_amostras(y, b[:, j], indices)[0])
        np.testing.assert_array_equal(rb[:, 0] - ra[:, 0], rb[:, 1] - ra[:, 1])
        np.testing.assert_array_equal(rb[:, 0] - ra[:, 0], -(rb[:, 2] - ra[:, 2]))

    def test_medias_entre_categorias_e_perda_de_transferencia(self):
        categorias = ('automovel', 'aviao', 'cervo')
        modelos = tuple(f'especialista_{c}' for c in categorias) + ('generalista', 'generalista_balanceado')
        pontos, series = {}, {}
        for i, c in enumerate(categorias):
            for nome in modelos:
                propria = nome == f'especialista_{c}'
                a = .6 if propria else .3
                ganho = .03 * i if propria else .06 + .03 * i
                pontos[nome, c] = {f'{rep}_{m}': v for m in PRINCIPAIS for rep, v in (('rgb', a), ('cinza', a + ganho))}
                for m in PRINCIPAIS:
                    series[nome, c, m] = np.array([ganho - .01, ganho, ganho + .01])
        linhas = {r['grupo']: r for r in medias_agregadas(pontos, series, categorias) if r['metrica'] == PRINCIPAIS[1]}
        self.assertAlmostEqual(linhas['especialistas_propria_categoria']['diferenca'], .03)
        self.assertAlmostEqual(linhas['especialistas_outra_categoria']['diferenca'], .09)
        self.assertAlmostEqual(linhas['generalista']['diferenca'], .09)
        self.assertAlmostEqual(linhas['perda_transferencia']['diferenca'], -.06)
        self.assertAlmostEqual(linhas['perda_transferencia']['ic_inf'], -.06)
