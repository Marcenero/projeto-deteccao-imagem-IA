import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from analise_resultados.incerteza import indices_estratificados, metricas_amostras
from categorias import MANIFESTO, SAIDA, ler_csv, sha_arquivo
from categorias.caracteristicas import NOMES
from categorias.experimento import colunas, configuracoes, contagens, f1_reamostrado, matriz_treino
from categorias.selecao import dividir, distancias_minimas, indice_cifar10


def linhas_sinteticas():
    g = np.random.default_rng(0)
    linhas = []
    for cat in ('a', 'b'):
        for classe in (0, 1):
            for particao, n in (('train', 10), ('test', 4)):
                for i in range(n):
                    linhas.append({'image_id': f'{particao}/{classe}/{cat}{i:02}.jpg', 'categoria': cat,
                                   'indice_cifar10': 0, 'classe': classe, 'particao_original': particao,
                                   'sha256': f'{cat}{classe}{particao}{i}',
                                   'dhash': int(g.integers(0, 2**63, dtype=np.int64))})
    return linhas


class CategoriasTests(unittest.TestCase):
    def test_indice_pelo_sufixo(self):
        self.assertEqual(indice_cifar10('1000.jpg'), 0)
        self.assertEqual(indice_cifar10('1000 (2).jpg'), 1)
        self.assertEqual(indice_cifar10('7 (5).jpg'), 4)
        self.assertEqual(indice_cifar10('0 (10).jpg'), 9)
        for nome in ('1000 (1).jpg', '1000 (11).jpg', '1000.png', 'abc (2).jpg'):
            with self.assertRaises(ValueError):
                indice_cifar10(nome)

    def test_distancias_minimas(self):
        d, par = distancias_minimas([0b1111, 0], [0b0111, 0b1111_0000])
        self.assertEqual(d.tolist(), [1, 3])
        self.assertEqual(par.tolist(), [0, 0])

    def test_divisao_reprodutivel_e_exclusoes(self):
        linhas = linhas_sinteticas()
        treino = {r['image_id']: r for r in linhas if r['particao_original'] == 'train'}
        teste = [r for r in linhas if r['particao_original'] == 'test']
        teste[0]['sha256'] = treino['train/0/a00.jpg']['sha256']        # duplicata exata
        teste[1]['dhash'] = treino['train/1/b03.jpg']['dhash'] ^ 0b101  # quase duplicata (distância 2)
        manifesto, exclusoes = dividir(linhas, 42, 3, 3)
        self.assertEqual(manifesto, dividir(list(reversed(linhas)), 42, 3, 3)[0])
        self.assertEqual({r['image_id'] for r in exclusoes}, {teste[0]['image_id'], teste[1]['image_id']})
        self.assertEqual(Counter(r['motivo'] for r in exclusoes), {'sha256_duplicado': 1, 'dhash_proximo_treino': 1})
        cont = Counter((r['categoria'], r['classe'], r['divisao']) for r in manifesto)
        for cat in 'ab':
            for classe in (0, 1):
                self.assertEqual(cont[(cat, classe, 'validacao')], 3)
                self.assertEqual(cont[(cat, classe, 'treino')], 7)
        self.assertEqual(sum(v for (_, _, d), v in cont.items() if d == 'teste'), 14)
        self.assertEqual(len({r['image_id'] for r in manifesto}), len(manifesto))
        ordens = sorted(r['ordem'] for r in manifesto if r['categoria'] == 'a' and r['classe'] == 0
                        and r['divisao'] == 'treino')
        self.assertEqual(ordens, list(range(7)))

    def test_representacoes(self):
        configs = configuracoes()
        self.assertEqual(len(set(configs)), 10)
        tamanhos = {c: len(NOMES[colunas(c)]) for c in configs}
        self.assertEqual(tamanhos['espacial_aumentado'], 40)
        self.assertEqual(tamanhos['espectral_original'], 3)
        self.assertEqual(tamanhos['hibrido_aumentado'], 43)
        self.assertEqual(tamanhos['espectral_original_ampliado'], 8)
        self.assertEqual(tamanhos['hibrido_aumentado_ampliado'], 48)
        self.assertEqual(NOMES[colunas('espectral_aumentado')], ('E1', 'E2', 'E3'))

    def test_matriz_treino_com_e_sem_aumento(self):
        X = np.random.default_rng(1).random((5, 7, 48))
        y = np.array([0, 1, 0, 1, 1])
        idx = np.array([1, 3, 4])
        Xo, yo = matriz_treino(X, y, idx, 'hibrido_original')
        np.testing.assert_array_equal(Xo, X[idx, 0, :43])
        np.testing.assert_array_equal(yo, y[idx])
        Xa, ya = matriz_treino(X, y, idx, 'espacial_aumentado')
        self.assertEqual(Xa.shape, (21, 40))
        np.testing.assert_array_equal(Xa[7:14], X[3, :, :40])
        np.testing.assert_array_equal(ya, np.repeat(y[idx], 7))

    def test_bootstrap_por_contagens_igual_ao_por_indices(self):
        g = np.random.default_rng(2)
        y = np.array([0] * 12 + [1] * 18)
        p = g.integers(0, 2, size=30)
        indices = indices_estratificados(y, 300, seed=[42, 1])
        esperado, _ = metricas_amostras(y, p, indices)
        obtido = f1_reamostrado(y, p[:, None], contagens(indices, len(y), bloco=64))[:, 0]
        np.testing.assert_allclose(obtido, esperado, rtol=0, atol=1e-12)

    def test_manifesto_se_existir(self):
        if not MANIFESTO.exists():
            self.skipTest('Seleção multicategoria ainda não executada')
        selecao = json.loads((SAIDA / 'selecao.json').read_text(encoding='utf-8'))
        self.assertEqual(sha_arquivo(MANIFESTO), selecao['manifesto_sha256'])
        linhas = ler_csv(MANIFESTO)
        self.assertEqual(len({r['image_id'] for r in linhas}), len(linhas))
        self.assertEqual(len({r['sha256'] for r in linhas}), len(linhas))
        cont = Counter((r['categoria'], r['divisao'], r['classe']) for r in linhas)
        for cat in selecao['configuracao']['indices_cifar10']:
            for classe in ('0', '1'):
                self.assertEqual(cont[(cat, 'treino', classe)], 4500)
                self.assertEqual(cont[(cat, 'validacao', classe)], 500)
                self.assertLessEqual(cont[(cat, 'teste', classe)], 1000)
        excluidas = {r['image_id'] for r in ler_csv(SAIDA / 'exclusoes.csv')}
        self.assertTrue(excluidas.isdisjoint(r['image_id'] for r in linhas))
        self.assertTrue(all(r['particao_original'] == ('test' if r['divisao'] == 'teste' else 'train')
                            for r in linhas))


if __name__ == '__main__':
    unittest.main()
