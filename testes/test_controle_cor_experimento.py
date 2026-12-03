import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from categorias import carregar_config, ler_csv, sha_arquivo
from categorias.experimento import conjuntos, matriz_treino
from controle_cor.espaciais import NOMES
from controle_cor.experimento import ATRIBUTOS, CENARIOS, CONFIGURACAO, treinar


class ExperimentoCinzaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pasta = tempfile.TemporaryDirectory()
        cls.addClassCleanup(pasta.cleanup)
        cls.raiz = Path(pasta.name)
        cls.cfg, cls.params = carregar_config()
        cls.cfg.update(curva_aprendizado_por_classe=[1], generalista_balanceado_por_classe=2)
        linhas = [(f'{c}/{d}/{y}/{o}', c, d, y, o) for d in ('treino', 'validacao', 'teste')
                  for o in range(4 if d == 'treino' else 2) for c in cls.cfg['indices_cifar10'] for y in (0, 1)]
        cls.meta = {chave: np.array(valores) for chave, valores in
                    zip(('image_id', 'categoria', 'divisao', 'y', 'ordem'), zip(*linhas))}
        cls.X = np.random.default_rng(42).random((len(linhas), len(CENARIOS), len(NOMES)))
        cls.saidas = {'destino': cls.raiz / 'resultados', 'modelos': cls.raiz / 'modelos',
                      'predicoes': cls.raiz / 'predicoes.npz'}
        cls.rel = treinar(cls.X, cls.meta, cls.cfg, cls.params, {}, **cls.saidas)

    def test_cinco_treinos_reproduzem_ids_e_balanceamento(self):
        self.assertEqual(set(self.rel['modelos']), {
            'especialista_automovel', 'especialista_aviao', 'especialista_cervo',
            'generalista', 'generalista_balanceado',
        })
        _, rgb, _ = conjuntos(self.meta, self.cfg)
        for nome, info in self.rel['modelos'].items():
            ids = self.meta['image_id'][rgb[nome]]
            self.assertEqual(info['ids_treino_sha256'], hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest())
            self.assertTrue(np.all(self.meta['divisao'][rgb[nome]] == 'treino'))
            total = {'generalista': 24, 'generalista_balanceado': 12}.get(nome, 8)
            self.assertEqual(info['imagens_treino'], total)
            self.assertEqual(info['instancias_treino'], 7 * total)
            for c, classes in info['contagem_por_categoria'].items():
                por_classe = (2 if nome == 'generalista_balanceado' else
                               4 if nome in ('generalista', f'especialista_{c}') else 0)
                self.assertEqual(classes, {'real': por_classe, 'fake': por_classe})

    def test_matriz_aumentada_preserva_cenarios_e_classes(self):
        idx = np.array([4, 0, 1])
        Xt, yt = matriz_treino(self.X, self.meta['y'], idx, CONFIGURACAO, atributos=ATRIBUTOS)
        self.assertEqual(Xt.shape, (21, 13))
        for i, k in enumerate(idx):
            np.testing.assert_array_equal(Xt[7*i:7*i+7], self.X[k])
            np.testing.assert_array_equal(yt[7*i:7*i+7], [self.meta['y'][k]] * 7)

    def test_npz_preserva_ordem_probabilidades_e_metricas(self):
        self.assertEqual(self.rel['combinacoes_avaliacao'], 210)
        self.assertEqual(self.rel['predicoes_individuais'], 840)
        with np.load(self.saidas['predicoes'], allow_pickle=False) as dados:
            self.assertEqual(tuple(dados['cenarios']), CENARIOS)
            for divisao in dados['divisoes']:
                linhas = ler_csv(self.saidas['destino'] / f'metricas_{divisao}.csv')
                self.assertEqual(len(linhas), 105)
                for r in linhas:
                    c = r['categoria_avaliada']
                    grupo = (self.meta['divisao'] == divisao) & (self.meta['categoria'] == c)
                    np.testing.assert_array_equal(dados[f'{c}__{divisao}__image_id'], self.meta['image_id'][grupo])
                    y = dados[f'{c}__{divisao}__y']
                    np.testing.assert_array_equal(y, self.meta['y'][grupo])
                    chave = f"{r['treino']}__{CONFIGURACAO}__{divisao}__{c}"
                    j = CENARIOS.index(r['cenario'])
                    p = dados[f'{chave}__p'][:, j]
                    classe = dados[f'{chave}__classe'][:, j]
                    self.assertTrue(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)))
                    np.testing.assert_array_equal(classe, p > .5)
                    vn, fp, fn, vp = confusion_matrix(y, classe, labels=[0, 1]).ravel()
                    self.assertEqual([int(r[k]) for k in ('vn', 'fp', 'fn', 'vp')], [vn, fp, fn, vp])
                    self.assertAlmostEqual(float(r['f1']), 2 * vp / max(2 * vp + fp + fn, 1))
                    self.assertAlmostEqual(float(r['auc']), roc_auc_score(y, p))

    def test_hashes_modelos_e_protecao_das_saidas(self):
        relatorio = self.saidas['destino'] / 'relatorio.json'
        self.assertEqual(json.loads(relatorio.read_text(encoding='utf-8')), self.rel)
        self.assertEqual(sha_arquivo(self.saidas['predicoes']), self.rel['predicoes_sha256'])
        for tabela, esperado in self.rel['tabelas_sha256'].items():
            self.assertEqual(sha_arquivo(self.saidas['destino'] / tabela), esperado)
        for info in self.rel['modelos'].values():
            caminho = Path(info['arquivo'])
            self.assertEqual(sha_arquivo(caminho), info['sha256'])
            modelo = joblib.load(caminho)
            self.assertEqual(modelo.n_features_in_, 13)
            self.assertEqual(info['caracteristicas'], list(NOMES))
            for parametro, valor in self.params.items():
                self.assertEqual(modelo.get_params()[parametro], valor)
        sha_relatorio = sha_arquivo(relatorio)
        with self.assertRaises(FileExistsError):
            treinar(self.X, self.meta, self.cfg, self.params, {}, **self.saidas)
        self.assertEqual(sha_arquivo(relatorio), sha_relatorio)

    def test_falha_libera_saidas_para_nova_execucao(self):
        raiz = self.raiz / 'falha'
        saidas = {'destino': raiz / 'resultados', 'modelos': raiz / 'modelos', 'predicoes': raiz / 'predicoes.npz'}
        with patch('controle_cor.experimento.RandomForestClassifier', side_effect=RuntimeError('falha simulada')):
            with self.assertRaisesRegex(RuntimeError, 'falha simulada'):
                treinar(self.X, self.meta, self.cfg, self.params, {}, **saidas)
        self.assertFalse(any(caminho.exists() for caminho in saidas.values()))
