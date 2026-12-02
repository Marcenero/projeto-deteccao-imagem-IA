"""Figuras do experimento multicategoria, geradas a partir das tabelas CSV.

    python -m categorias.figuras
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from experimentos.transformacoes import CENARIOS
from . import ler_csv
from .experimento import DESTINO

PASTA = DESTINO / 'figuras'
SERIES = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100')
TINTA, TINTA_2, MUDA, GRADE, EIXO = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
AZUL = LinearSegmentedColormap.from_list('azul', ['#cde2fb', '#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'])
CATEGORIAS = {'aviao': 'Avião', 'automovel': 'Automóvel', 'cervo': 'Cervo'}
TREINOS = {'especialista_aviao': 'Especialista avião', 'especialista_automovel': 'Especialista automóvel',
           'especialista_cervo': 'Especialista cervo', 'generalista': 'Generalista (27 mil)',
           'generalista_balanceado': 'Generalista balanceado (9 mil)'}
CONFIGS = {'espacial_aumentado': 'Espacial aumentado', 'espectral_aumentado': 'Espectral aumentado',
           'hibrido_aumentado': 'Híbrido aumentado', 'espectral_aumentado_ampliado': 'Espectral ampliado aumentado',
           'hibrido_aumentado_ampliado': 'Híbrido ampliado aumentado', 'espacial_original': 'Espacial original',
           'hibrido_original': 'Híbrido original'}

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': EIXO, 'axes.labelcolor': TINTA_2, 'axes.titlecolor': TINTA,
    'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRADE, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'xtick.color': MUDA,
    'ytick.color': MUDA, 'xtick.labelcolor': TINTA_2, 'ytick.labelcolor': TINTA_2, 'legend.frameon': False,
    'lines.linewidth': 2, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.dpi': 160})


def virgula(x, casas=2):
    return f'{x:.{casas}f}'.replace('.', ',')


def salvar(fig, nome):
    PASTA.mkdir(parents=True, exist_ok=True)
    fig.savefig(PASTA / f'{nome}.png', bbox_inches='tight')
    plt.close(fig)


def matriz_transferencia(matriz):
    configs = ('espacial_aumentado', 'hibrido_aumentado', 'espectral_aumentado_ampliado', 'hibrido_aumentado_ampliado')
    dados = {c: np.array([[float(r[k]) for k in CATEGORIAS] for t in TREINOS for r in matriz
                          if r['configuracao'] == c and r['metrica'] == 'f1_medio_transformados' and r['treino'] == t])
             for c in configs}
    vmin = np.floor(min(d.min() for d in dados.values()) * 10) / 10
    fig, eixos = plt.subplots(2, 2, figsize=(9.5, 6.6), sharex=True, sharey=True)
    for ax, c in zip(eixos.flat, configs):
        ax.grid(False)
        im = ax.imshow(dados[c], cmap=AZUL, vmin=vmin, vmax=1, aspect='auto')
        for (i, j), v in np.ndenumerate(dados[c]):
            escuro = (v - vmin) / (1 - vmin) > 0.55
            ax.text(j, i, virgula(v), ha='center', va='center', fontsize=9,
                    color='white' if escuro else TINTA, fontweight='bold' if i == j or i >= 3 else 'normal')
        ax.set_title(CONFIGS[c], loc='left')
        ax.set_xticks(range(3), CATEGORIAS.values())
        ax.set_yticks(range(len(TREINOS)), TREINOS.values())
        ax.axhline(2.5, color='white', linewidth=3)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in eixos[1]:
        ax.set_xlabel('Categoria do teste')
    barra = fig.colorbar(im, ax=eixos, shrink=0.8, pad=0.02)
    barra.set_label('F1 médio nos seis cenários transformados')
    barra.outline.set_visible(False)
    fig.suptitle('Transferência entre categorias: F1 médio transformado por treino e categoria de teste',
                 x=0.02, ha='left', color=TINTA, fontsize=11)
    salvar(fig, '01_matriz_transferencia')


def especialista_generalista(resumo):
    configs = ('espacial_aumentado', 'espectral_aumentado', 'hibrido_aumentado',
               'espectral_aumentado_ampliado', 'hibrido_aumentado_ampliado')
    grupos = (('especialista', 'Especialista da categoria'), ('generalista', 'Generalista (27 mil)'),
              ('generalista_balanceado', 'Generalista balanceado (9 mil)'))
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, sharex=True)
    for ax, cat in zip(eixos, CATEGORIAS):
        for g, (tipo, rotulo) in enumerate(grupos):
            pts = []
            for i, c in enumerate(configs):
                treino = f'especialista_{cat}' if tipo == 'especialista' else tipo
                r = next(x for x in resumo if x['treino'] == treino and x['configuracao'] == c
                         and x['categoria_avaliada'] == cat)
                pts.append((i + (g - 1) * 0.22, float(r['f1_medio_transformados']),
                            float(r['f1_medio_ic_inf']), float(r['f1_medio_ic_sup'])))
            y, x, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt='o', ms=5, color=SERIES[g], ecolor=SERIES[g],
                        elinewidth=1.5, capsize=0, label=rotulo, markeredgecolor='white', markeredgewidth=0.8)
        ax.set_title(f'Teste: {CATEGORIAS[cat]}', loc='left')
        ax.set_yticks(range(len(configs)), [CONFIGS[c] for c in configs])
        ax.invert_yaxis()
        ax.set_xlabel('F1 médio transformado (IC 95%)')
        ax.grid(axis='y', visible=False)
    eixos[0].legend(loc='lower left', bbox_to_anchor=(0, 1.08), ncol=3, fontsize=9)
    salvar(fig, '02_especialista_generalista')


def transferencia(diferencas):
    configs = ('espacial_aumentado', 'hibrido_aumentado')
    linhas = [(a, c) for c in CATEGORIAS for a in CATEGORIAS if a != c]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for g, conf in enumerate(configs):
        for i, (a, c) in enumerate(linhas):
            r = next(x for x in diferencas if x['efeito'] == 'transferencia' and x['categoria_avaliada'] == c
                     and x['comparado'] == f'especialista_{a}/{conf}')
            v, lo, hi = (float(r[k]) for k in ('dif_f1_medio', 'dif_f1_medio_ic_inf', 'dif_f1_medio_ic_sup'))
            ax.errorbar(v, i + (g - 0.5) * 0.3, xerr=[[v - lo], [hi - v]], fmt='o', ms=5, color=SERIES[g],
                        elinewidth=1.5, markeredgecolor='white', markeredgewidth=0.8,
                        label=CONFIGS[conf] if i == 0 else None)
    ax.axvline(0, color=TINTA_2, linewidth=1)
    ax.set_yticks(range(len(linhas)), [f'Treino {CATEGORIAS[a].lower()} → teste {CATEGORIAS[c].lower()}'
                                       for a, c in linhas])
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Diferença de F1 médio transformado em relação ao especialista da categoria do teste (IC 95%)')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    salvar(fig, '03_queda_transferencia')


def curva_aprendizado(curva):
    configs = ('espacial_aumentado', 'hibrido_aumentado', 'hibrido_aumentado_ampliado', 'espectral_aumentado_ampliado')
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, cat in zip(eixos, CATEGORIAS):
        for g, c in enumerate(configs):
            rs = sorted((r for r in curva if r['categoria_avaliada'] == cat and r['configuracao'] == c),
                        key=lambda r: int(r['imagens_treino']))
            x = [int(r['imagens_treino']) for r in rs]
            ax.fill_between(x, [float(r['f1_medio_ic_inf']) for r in rs], [float(r['f1_medio_ic_sup']) for r in rs],
                            color=SERIES[g], alpha=0.15, linewidth=0)
            ax.plot(x, [float(r['f1_medio_transformados']) for r in rs], marker='o', ms=5, color=SERIES[g],
                    label=CONFIGS[c], markeredgecolor='white', markeredgewidth=0.8)
        ax.set_xscale('log')
        ax.set_xticks(x, [f'{v:,}'.replace(',', '.') for v in x])
        ax.minorticks_off()
        ax.set_title(CATEGORIAS[cat], loc='left')
        ax.set_xlabel('Imagens de treino')
    eixos[0].set_ylabel('F1 médio transformado')
    eixos[0].legend(loc='lower left', bbox_to_anchor=(0, 1.08), ncol=4)
    salvar(fig, '04_curva_aprendizado')


def cenarios(metricas):
    configs = ('espacial_original', 'espacial_aumentado', 'hibrido_original', 'hibrido_aumentado')
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, cat in zip(eixos, CATEGORIAS):
        for g, c in enumerate(configs):
            f1 = [float(next(r['f1'] for r in metricas if r['treino'] == f'especialista_{cat}'
                             and r['configuracao'] == c and r['categoria_avaliada'] == cat and r['cenario'] == cen))
                  for cen in CENARIOS]
            ax.plot(range(len(CENARIOS)), f1, marker='o', ms=5, color=SERIES[g], label=CONFIGS[c],
                    markeredgecolor='white', markeredgewidth=0.8)
        ax.set_xticks(range(len(CENARIOS)), CENARIOS, rotation=35, ha='right')
        ax.set_title(f'Especialista {CATEGORIAS[cat].lower()}', loc='left')
    eixos[0].set_ylabel('F1 no teste da própria categoria')
    eixos[0].legend(loc='lower left', bbox_to_anchor=(0, 1.08), ncol=4)
    salvar(fig, '05_f1_cenarios')


def main():
    resumo = ler_csv(DESTINO / 'resumo_teste.csv')
    matriz_transferencia(ler_csv(DESTINO / 'matriz_transferencia.csv'))
    especialista_generalista(resumo)
    transferencia(ler_csv(DESTINO / 'diferencas_pareadas.csv'))
    curva_aprendizado(ler_csv(DESTINO / 'curva_aprendizado.csv'))
    cenarios(ler_csv(DESTINO / 'metricas_teste.csv'))
    print('Figuras em', PASTA)


if __name__ == '__main__':
    main()
