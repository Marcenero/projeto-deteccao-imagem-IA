"""Figuras estáticas e síntese da avaliação externa."""

from collections import defaultdict

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

from avaliacao_externa.experimento import GENERALISTAS, MODELOS
from experimentos.transformacoes import CENARIOS


GRUPOS = [(cor, nome) for nome in GENERALISTAS for cor in ('RGB', 'cinza')]
CORES = ('#275c9b', '#bc513f', '#258373', '#7e529a', '#b07b27')
CEN_LABELS = ('Base', 'JPEG 75', 'JPEG 30', '32→24→32', '32→16→32', 'Blur 0,5', 'Blur 1,0')


def rotulo(cor, nome):
    tipo = 'Completo' if nome == 'generalista' else 'Balanceado'
    return f'{tipo} · {cor}'


def salvar(fig, pasta, nome):
    fig.savefig(pasta / nome, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def gerar_figuras(pasta, metricas, pareadas, cifake, distribuicoes):
    pasta.mkdir()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    completa = {(r['representacao'], r['modelo'], r['condicao'], r['cenario']): r
                for r in metricas if r['recorte'] == 'completa'}
    base_cifake = {(r['representacao'], r['modelo']): r['cifake'] for r in cifake
                   if r['recorte'] == 'completa' and r['medida'] == 'f1_original'}
    x = np.arange(len(GRUPOS))

    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    for i, cond in enumerate(('CIFAKE', 'A', 'B', 'C', 'D')):
        f1 = [base_cifake[par] if i == 0 else float(completa[(*par, cond, 'original')]['f1'])
              for par in GRUPOS]
        ax.bar(x + (i - 2) * .16, f1, width=.15, color=CORES[i], label=cond)
    ax.set(xticks=x, xticklabels=[rotulo(*g) for g in GRUPOS], ylim=(0, 1), ylabel='F1 para FAKE',
           title='Generalistas no cenário base · CIFAKE e GenImage')
    ax.legend(ncols=5, frameon=False)
    ax.grid(axis='y', alpha=.2)
    salvar(fig, pasta, '01_f1_base_cifake_genimage.png')

    fig, axs = plt.subplots(1, 2, figsize=(12, 6.5), layout='constrained', sharex=True)
    for ax, tipo in zip(axs, ('condicao', 'representacao')):
        dados = [r for r in pareadas if r['recorte'] == 'completa' and r['tipo'] == tipo
                 and r['metrica'] == 'f1_base']
        etiquetas = []
        for i, r in enumerate(dados):
            if tipo == 'condicao':
                comp = f'{r["condicao_b"]}−{r["condicao_a"]}'
                etiquetas.append(f'{rotulo(r["representacao_a"], r["modelo"])}   {comp}')
                cor = CORES[2] if comp == 'D−A' else CORES[0]
            else:
                etiquetas.append(f'{rotulo("cinza − RGB", r["modelo"])}   {r["condicao_a"]}')
                cor = CORES[1]
            ax.hlines(i, r['ic_inf'], r['ic_sup'], color=cor)
            ax.scatter(r['diferenca'], i, color=cor, s=19, zorder=3)
        ax.axvline(0, color='.55', lw=.9)
        ax.set(yticks=np.arange(len(dados)), yticklabels=etiquetas,
               xlabel='Diferença de F1 e intervalo percentil de 95%',
               title='Pré-processamento' if tipo == 'condicao' else 'Representação')
        ax.invert_yaxis()
    salvar(fig, pasta, '02_diferencas_pareadas_base.png')

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained', sharey=True)
    for ax, cond in zip(axs, 'AB'):
        for i, grupo in enumerate(GRUPOS):
            ax.plot(CEN_LABELS, [float(completa[(*grupo, cond, s)]['f1']) for s in CENARIOS],
                    color=CORES[i], marker='o', label=rotulo(*grupo))
        ax.set(title=f'Condição {cond}', ylim=(0, 1))
        ax.tick_params(axis='x', labelrotation=30)
        ax.grid(axis='y', alpha=.2)
    axs[0].set_ylabel('F1 para FAKE')
    axs[1].legend(frameon=False, fontsize=8)
    salvar(fig, pasta, '03_robustez_generalistas.png')

    atributos = (('RGB', 'corr_rg'), ('RGB', 'variancia_laplaciano'),
                 ('RGB', 'dif_horizontal_r'), ('cinza', 'dif_horizontal'),
                 ('cinza', 'variancia_laplaciano'), ('cinza', 'desvio_intensidade'))
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    dicionario = {(d['representacao'], d['atributo'], d['comparacao']): d
                  for d in distribuicoes if d['grupo'] == 'todas'}
    for ax, (rep, nome) in zip(axs.flat, atributos):
        etiquetas = []
        for i, cond in enumerate(('treino_base', 'A', 'C', 'D')):
            r = dicionario.get((rep, nome, cond))
            if r is None:
                continue
            etiquetas.append('CIFAKE' if i == 0 else cond)
            j = len(etiquetas) - 1
            ax.vlines(j, r['q1'], r['q3'], color=CORES[i], lw=3)
            ax.scatter(j, r['mediana'], color=CORES[i], s=30)
        ax.set(xticks=np.arange(len(etiquetas)), xticklabels=etiquetas,
               title=f'{rep} · {nome.replace("_", " ")}')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Atributos espaciais · mediana e intervalo interquartil')
    salvar(fig, pasta, '04_atributos_escala.png')

    fig, axs = plt.subplots(2, 2, figsize=(9, 7), layout='constrained', sharey=True)
    for ax, grupo in zip(axs.flat, GRUPOS):
        for i, medida in enumerate(('recall', 'especificidade')):
            ax.bar(np.arange(4) + (i - .5) * .32,
                   [float(completa[(*grupo, c, 'original')][medida]) for c in 'ABCD'],
                   width=.3, color=CORES[i], label=medida.capitalize())
        ax.set(xticks=np.arange(4), xticklabels=list('ABCD'), ylim=(0, 1),
               title=rotulo(*grupo))
        ax.grid(axis='y', alpha=.2)
    axs.flat[0].legend(frameon=False, loc='lower right')
    fig.suptitle('Sensibilidade à classe FAKE e especificidade para REAL · base')
    salvar(fig, pasta, '05_recall_especificidade.png')

    fig, axs = plt.subplots(4, 4, figsize=(9, 8), layout='constrained')
    for i, grupo in enumerate(GRUPOS):
        for j, cond in enumerate('ABCD'):
            ax = axs[i, j]
            r = completa[(*grupo, cond, 'original')]
            matriz = np.array([[int(r['vn']), int(r['fp'])], [int(r['fn']), int(r['vp'])]])
            ax.imshow(matriz, cmap='Blues', vmin=0, vmax=int(r['n']) / 2)
            for a, b in np.ndindex(2, 2):
                v = matriz[a, b]
                ax.text(b, a, str(v), ha='center', va='center',
                        color='white' if v > int(r['n']) * .3 else 'black')
            ax.set(xticks=[0, 1] if i == 3 else [], xticklabels=['REAL', 'FAKE'] if i == 3 else [],
                   yticks=[0, 1] if j == 0 else [], yticklabels=['REAL', 'FAKE'] if j == 0 else [])
            if i == 0:
                ax.set_title(cond)
            if j == 0:
                ax.set_ylabel(rotulo(*grupo))
    fig.suptitle('Matrizes de confusão · classe verdadeira nas linhas, predita nas colunas')
    salvar(fig, pasta, '06_matrizes_confusao.png')


def escrever_sintese(caminho, metricas, robustez, pareadas, cifake, deltas, fontes):
    base = defaultdict(dict)
    for r in metricas:
        if r['cenario'] == 'original':
            base[r['recorte'], r['representacao'], r['modelo']][r['condicao']] = r
    ref = {(r['representacao'], r['modelo']): r['cifake'] for r in cifake
           if r['recorte'] == 'completa' and r['medida'] == 'f1_original'}
    linhas = [
        '# Etapas 10.2 e 10.3 · Avaliação externa',
        '',
        'Foram avaliadas 356 imagens, com 78 de avaliação oficial e 278 de treino oficial usadas '
        'exclusivamente para teste. A e B usam 32 × 32. C usa a imagem inteira e D usa o '
        'quadrado central na grade de origem. FAKE é a classe positiva.',
        '',
        '## F1 no cenário base',
        '',
    ]
    for recorte, titulo in (('completa', 'Amostra completa'), ('val', 'Avaliação oficial'),
                            ('train', 'Treino oficial, avaliado externamente')):
        linhas.extend([f'### {titulo}', '', '| Modelo | Representação | A | B | C | D |',
                       '| --- | --- | ---: | ---: | ---: | ---: |'])
        for cor, modelo in MODELOS:
            r = base[recorte, cor, modelo]
            valores = ' | '.join(f'{float(r[c]["f1"]):.4f}' for c in 'ABCD')
            linhas.append(f'| {modelo.replace("_", " ")} | {cor} | {valores} |')
        linhas.append('')

    linhas.extend([
        '## Comparações principais e erros',
        '',
        '| Generalista | CIFAKE base | D−A | IC 95% | A FP/FN | C FP/FN | D FP/FN |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: |',
    ])
    for cor, modelo in GRUPOS:
        r = base['completa', cor, modelo]
        p = next(p for p in pareadas if p['recorte'] == 'completa' and p['modelo'] == modelo
                 and p['representacao_a'] == cor and p['representacao_b'] == cor
                 and p['condicao_a'] == 'A' and p['condicao_b'] == 'D')
        erros = ' | '.join(f'{r[c]["fp"]}/{r[c]["fn"]}' for c in 'ACD')
        linhas.append(f'| {rotulo(cor, modelo)} | {ref[cor, modelo]:.4f} | {p["diferenca"]:+.4f} | '
                      f'[{p["ic_inf"]:+.4f}, {p["ic_sup"]:+.4f}] | {erros} |')
    linhas.extend([
        '',
        'D−A compara a escala com a mesma região geométrica, sujeita à amostragem de borda do Lanczos. '
        'C−A também muda o enquadramento. D−C compara o enquadramento em escala nativa. '
        'As contagens de FP e FN detalham a direção dos erros. As mudanças entre condições podem '
        'refletir deslocamento de distribuição, diferenças semânticas e processamento da imagem.',
        '',
        '| Generalista | Cinza−RGB A | B | C | D | F1 médio A RGB/cinza | F1 médio B RGB/cinza |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    indice_r = {(r['representacao'], r['modelo'], r['condicao']): float(r['f1_medio_transformado'])
                for r in robustez if r['recorte'] == 'completa'}
    for modelo in GENERALISTAS:
        p = {r['condicao_a']: r for r in pareadas if r['recorte'] == 'completa'
             and r['modelo'] == modelo and r['tipo'] == 'representacao' and r['metrica'] == 'f1_base'}
        medias = ' | '.join(f'{indice_r["RGB", modelo, c]:.4f}/{indice_r["cinza", modelo, c]:.4f}'
                            for c in 'AB')
        linhas.append(f'| {rotulo("", modelo).strip(" ·")} | '
                      + ' | '.join(f'{p[c]["diferenca"]:+.4f}' for c in 'ABCD') + f' | {medias} |')
    linhas.extend([
        '',
        'Os intervalos são percentis de 10.000 diferenças pareadas, estratificadas por classe e, '
        'na amostra completa, por partição. São condicionais aos modelos e à amostra, sem correção '
        'para múltiplas comparações. As médias do CIFAKE ponderam igualmente as categorias. '
        'A comparação entre datasets é descritiva e usa a mesma definição de cenário ou média.',
        '',
        '## Atributos e limites',
        '',
        '| Representação | Atributo | Mediana C−A | Mediana D−A |',
        '| --- | --- | ---: | ---: |',
    ])
    idx = {(r['representacao'], r['atributo'], r['comparacao']): r['mediana']
           for r in deltas if r['grupo'] == 'todas'}
    for cor, atr in (('RGB', 'corr_rg'), ('RGB', 'dif_horizontal_r'),
                     ('RGB', 'variancia_laplaciano'), ('cinza', 'desvio_intensidade'),
                     ('cinza', 'dif_horizontal'), ('cinza', 'variancia_laplaciano')):
        linhas.append(f'| {cor} | {atr} | {idx[cor, atr, "C-A"]:+.5f} | {idx[cor, atr, "D-A"]:+.5f} |')
    linhas.extend([
        '',
        'Referências de atributos base do CIFAKE verificadas por hash e alinhadas à ordem de treino '
        + ', '.join(f'{cor} ({v.get("n", 0)} registros)' for cor, v in fontes.items()
                    if v['estado'] == 'verificado') + '.',
        '',
        'Os modelos foram ajustados em 32 × 32, e as inferências em C e D medem transferência '
        'espacial fora da distribuição de treino. Diferenças locais e Laplaciano podem depender '
        'da escala. O conteúdo e a resolução variam, com JPEG histórico em REAL e PNG em FAKE. '
        'JPEG 95 aplica uma etapa comum e preserva a influência dos artefatos anteriores. '
        'O perfil de streaming tem probabilidades de inclusão desiguais. A amostra e as estimativas '
        'são exploratórias. A triagem de sobreposição por hash tem alcance limitado.',
        '',
        '[Métricas completas](../metricas.csv) · [Robustez](../robustez.csv) · '
        '[Intervalos pareados](bootstrap.csv) · [CIFAKE e GenImage](cifake_genimage.csv) · '
        '[Distribuições](distribuicoes_atributos.csv) · [Diferenças de atributos](deltas_atributos.csv) · '
        '[Transições de erros](transicoes_erros.csv)',
        '',
    ])
    with caminho.open('x', encoding='utf-8') as arquivo:
        arquivo.write('\n'.join(linhas))
