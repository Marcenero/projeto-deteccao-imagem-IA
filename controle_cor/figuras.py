"""Figuras da comparação pareada entre as representações espaciais."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .experimento import CENARIOS

ROTULOS = {
    'automovel': 'Automóvel', 'aviao': 'Avião', 'cervo': 'Cervo',
    'especialista_automovel': 'Esp. automóvel', 'especialista_aviao': 'Esp. avião',
    'especialista_cervo': 'Esp. cervo', 'generalista': 'Generalista',
    'generalista_balanceado': 'Gen. balanceado',
    'especialistas_propria_categoria': 'Especialistas na própria categoria',
    'especialistas_outra_categoria': 'Especialistas fora da própria categoria',
}
CORES = ('#205b86', '#a35025', '#277b62', '#764e90')


def gerar_figuras(pasta, categorias, nomes, matriz, pareadas, agregados, cenarios, extremos, grupos, principais):
    pasta.mkdir()

    def grupo(treino, categoria):
        if treino.startswith('especialista_'):
            return grupos[0] if treino == f'especialista_{categoria}' else grupos[1]
        return treino

    def salvar(fig, nome):
        fig.savefig(pasta / f'{nome}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    def matriz_por_rep(rep):
        por_treino = {r['treino']: r for r in matriz if r['representacao'] == rep}
        return np.array([[por_treino[n][c] for c in categorias] for n in nomes])

    fig, eixos = plt.subplots(1, 3, figsize=(12, 4.2), layout='constrained')
    limite = max(0.01, float(np.abs(matriz_por_rep('dif')).max()))
    for ax, rep, titulo in zip(eixos, ('rgb', 'cinza', 'dif'), ('RGB', 'Cinza', 'Cinza − RGB'), strict=True):
        valores = matriz_por_rep(rep)
        delta = rep == 'dif'
        im = ax.imshow(valores, cmap='RdBu' if delta else 'Blues', vmin=-limite if delta else 0,
                       vmax=limite if delta else 1, aspect='auto')
        for (i, j), v in np.ndenumerate(valores):
            escuro = abs(v) > limite * .65 if delta else v > .6
            ax.text(j, i, f'{v:+.3f}' if delta else f'{v:.3f}', ha='center', va='center',
                    color='white' if escuro else '#161616')
        ax.set_title(titulo)
        ax.set_xticks(range(len(categorias)), [ROTULOS[c] for c in categorias])
        ax.set_yticks(range(len(nomes)), [ROTULOS[n] if rep == 'rgb' else '' for n in nomes])
        fig.colorbar(im, ax=ax, shrink=.68)
    fig.suptitle('Transferência no teste · F1 médio transformado')
    salvar(fig, '01_matrizes_transferencia')

    fig, ax = plt.subplots(figsize=(8, 3.6), layout='constrained')
    linhas = [r for r in agregados if r['metrica'] == principais[1] and r['grupo'] in grupos]
    for i, r in enumerate(linhas):
        ax.hlines(i, r['ic_inf'], r['ic_sup'], color=CORES[i], linewidth=2)
        ax.scatter(r['diferenca'], i, color=CORES[i], zorder=3)
    ax.set_yticks(range(len(linhas)), [ROTULOS[r['grupo']] for r in linhas])
    ax.invert_yaxis()
    ax.axvline(0, color='#777777', linewidth=1)
    ax.set_xlabel('Diferença de F1 médio transformado · cinza − RGB (IC 95%)')
    ax.grid(axis='x', alpha=.2)
    salvar(fig, '02_agregados')

    fig, eixos = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout='constrained')
    for ax, m, titulo in zip(eixos, principais, ('F1 original', 'F1 médio transformado'), strict=True):
        for i, r in enumerate(pareadas):
            cor = CORES[grupos.index(grupo(r['treino'], r['categoria']))]
            ax.hlines(i, r[f'{m}_ic_inf'], r[f'{m}_ic_sup'], color=cor, linewidth=1.8)
            ax.scatter(r[f'{m}_diferenca'], i, color=cor, zorder=3)
        ax.axvline(0, color='#777777', linewidth=1)
        ax.grid(axis='x', alpha=.2)
        ax.set_title(titulo)
        ax.set_xlabel('Cinza − RGB (IC 95%)')
    eixos[0].set_yticks(range(len(pareadas)), [f"{ROTULOS[r['treino']]} → {ROTULOS[r['categoria']]}" for r in pareadas])
    eixos[0].invert_yaxis()
    salvar(fig, '03_intervalos_pareados')

    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    teste = [r for r in cenarios if r['divisao'] == 'teste']
    for i, g in enumerate(grupos):
        valores = [np.mean([r['dif_f1'] for r in teste if r['cenario'] == cen and grupo(r['treino'], r['categoria']) == g])
                   for cen in CENARIOS]
        ax.plot(CENARIOS, valores, marker='o', color=CORES[i], label=ROTULOS[g])
    ax.axhline(0, color='#777777', linewidth=1)
    ax.grid(axis='y', alpha=.2)
    ax.set_ylabel('Diferença de F1 · cinza − RGB')
    ax.legend(loc='best', fontsize=8)
    salvar(fig, '04_diferencas_por_cenario')

    fig, ax = plt.subplots(figsize=(9, 3.8), layout='constrained')
    casos = list({(r['treino'], r['categoria']): r for r in extremos}.values())
    posicoes = np.arange(len(casos))
    for i, (m, rotulo) in enumerate((('recall', 'Recall FAKE'), ('especificidade', 'Especificidade'))):
        ax.barh(posicoes + .17 * (2 * i - 1), [r[f'dif_{m}_medio_transformados'] for r in casos],
                height=.3, label=rotulo, color=CORES[i])
    ax.set_yticks(posicoes, [f"{ROTULOS[r['treino']]} → {ROTULOS[r['categoria']]}" for r in casos])
    ax.set_xlabel('Diferença média nos cenários transformados · cinza − RGB')
    ax.axvline(0, color='#777777', linewidth=1)
    ax.legend()
    salvar(fig, '05_recall_especificidade')
