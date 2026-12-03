# Detecção de imagens geradas por IA

Projeto acadêmico de Segurança da Informação que compara classificadores Random Forest para distinguir imagens reais de sintéticas sob compressão, redimensionamento e desfoque. O estudo avalia a transferência entre categorias, a troca de RGB por luminância e a generalização dos modelos CIFAKE para o GenImage em escala reduzida e nativa.

[Leia a síntese final](documentacao/sintese_final.md) · [Consulte o protocolo e a reprodução](documentacao/metodologia_reproducao.md) · [Escolha figuras e tabelas](documentacao/indice_figuras.md)

## Fases experimentais

| Fase | Desenho | Resultado principal |
| --- | --- | --- |
| **1 · MVP original** | 420 automóveis do CIFAKE v3, selecionados por revisão humana após priorização com ResNet-20. Dez modelos espaciais, espectrais e híbridos, com e sem aumento. | No teste independente de 120 imagens do mesmo CIFAKE, o aumento de dados elevou o F1 médio transformado em 16,21 p.p. no espectral de três atributos e 20,13 p.p. no espectral ampliado. A vantagem dos híbridos sobre o espacial aumentado variou entre avaliações. |
| **2 · Ampliação multicategoria** | 35.970 imagens de automóvel, avião e cervo. Três especialistas, dois generalistas e curvas de aprendizado. São 50 modelos principais e 90 de curva. | No espacial aumentado, o F1 médio transformado foi 0,8443 para especialistas na própria categoria, 0,2975 fora dela e 0,7767 e 0,7655 nos dois generalistas. Os ganhos do espacial aumentado acima de 900 imagens foram limitados em automóvel e avião. |
| **3 · Controle de cor** | Mesmas imagens e partições da ampliação. Cinco modelos em cinza de 13 atributos e cinco ajustes RGB de 40 atributos para reconstruir a referência. | Cinza ganhou 8,88 p.p. na transferência dos especialistas e perdeu 4,96 p.p. na própria categoria. Os generalistas completo e balanceado perderam 7,61 e 6,40 p.p. sob transformação. A diferença entre dentro e fora da categoria encolheu 13,84 p.p. |
| **4 · Avaliação externa** | 356 imagens do GenImage SD 1.4, balanceadas por classe e partição oficial. Dez modelos congelados da fase 3, quatro condições e 56.960 predições, sem novos ajustes. | O F1 externo dos generalistas ficou abaixo do CIFAKE. Na comparação pareada entre o recorte central em 32 × 32 e em escala nativa, RGB ganhou de 13,63 a 16,15 p.p. e luminância perdeu de 27,66 a 35,03 p.p. |

A investigação começou com a preparação do GenImage. As três primeiras fases adotaram CIFAKE v3. As fases 1 e 2 compartilham **407 das 420 imagens do MVP** e o controle de cor reutiliza o manifesto multicategoria. A quarta fase reaproveitou os originais recuperados do recorte histórico do GenImage. As fontes sintéticas dos dois conjuntos usam Stable Diffusion 1.4. [Histórico GenImage](documentacao/historico_genimage.md) · [CIFAKE v3](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/versions/3)

## Fluxo metodológico

Nas três primeiras fases, os ajustes usam exclusivamente o CIFAKE.

1. Selecionar e registrar cada imagem de origem, com classe, partição e SHA-256. O MVP usa revisão humana. A ampliação infere a categoria pelo sufixo de arquivo e usa confirmação visual amostral.
2. Processar cada imagem RGB em sete cenários. São o original, dois níveis de JPEG, dois tamanhos de redução e dois níveis de blur gaussiano. Cada cenário parte da imagem original.
3. Extrair atributos com NumPy, SciPy e Pillow. As representações usam estatísticas e diferenças espaciais, histogramas, Laplaciano e, quando aplicável, FFT e energias espectrais. No controle de cor, a conversão para luminância ocorre depois da transformação.
4. Ajustar Random Forest com scikit-learn, usando o original ou os sete cenários da partição de treino conforme o regime. FAKE é a classe positiva. Modelos locais são persistidos com joblib.
5. Avaliar F1 original, F1 médio nos seis cenários transformados, pior F1 e métricas de classificação. O bootstrap usa 10.000 reamostragens estratificadas e pareadas por imagem, preservando os cenários. NumPy e as tabelas CSV sustentam as análises, e Matplotlib gera as figuras.

Na fase externa, quatro condições submetem os mesmos originais a recorte e redução para 32 × 32 (A), redução seguida de JPEG 95 (B), extração na imagem inteira em resolução nativa (C) e extração no quadrado central em resolução nativa (D). A e B usam os sete cenários históricos. C e D usam somente o cenário base. As 16 combinações por imagem dão 5.696 vetores por representação. [Protocolo da avaliação externa](avaliacao_externa/protocolo_10_2.md)

## Resultados e figuras

| Fase | Tabelas e relatório | Figura recomendada |
| --- | --- | --- |
| MVP | [Tabelas](resultados/analise_final/tabelas/) · [Relatório](resultados/analise_final/relatorio.json) | [Aumento de dados](resultados/analise_final/figuras/07_aumento.png) |
| Multicategoria | [Resultados](resultados/categorias/experimento/) · [Relatório](resultados/categorias/experimento/relatorio.json) | [Transferência](resultados/categorias/experimento/figuras/01_matriz_transferencia.png) · [Curvas](resultados/categorias/experimento/figuras/04_curva_aprendizado.png) |
| Controle de cor | [Comparações](resultados/controle_cor/comparacao/) · [Relatório](resultados/controle_cor/comparacao/relatorio.json) · [Referência RGB reconstruída](resultados/controle_cor/referencia_rgb/experimento/relatorio.json) | [Matrizes RGB e cinza](resultados/controle_cor/comparacao/figuras/01_matrizes_transferencia.png) · [Agregados](resultados/controle_cor/comparacao/figuras/02_agregados.png) |
| Avaliação externa | [Síntese por partição](resultados/avaliacao_externa/experimento/analise/sintese.md) · [Métricas](resultados/avaliacao_externa/experimento/metricas.csv) · [Relatório](resultados/avaliacao_externa/experimento/relatorio.json) | [F1 base CIFAKE e GenImage](resultados/avaliacao_externa/experimento/analise/figuras/01_f1_base_cifake_genimage.png) · [Diferenças pareadas](resultados/avaliacao_externa/experimento/analise/figuras/02_diferencas_pareadas_base.png) |

As tabelas de reconciliação confirmam que a referência RGB reconstruída no ambiente do treino em cinza reproduziu as métricas e confusões publicadas em 210 combinações. As predições originais por imagem estavam indisponíveis. [Reconciliação RGB](resultados/controle_cor/comparacao/reconciliacao_rgb.csv)

## Instalação e validação

Execute na raiz do repositório com PowerShell e Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s testes -v
git diff --check
```

A consolidação externa passou em **83 testes** com Python 3.12.6, após os 76 da consolidação do controle de cor. A suíte completa usa os manifestos e os JPEGs preparados do MVP. Alguns testes ajustam modelos pequenos em diretórios temporários. [Montagem da amostra e atribuições](data/README.md)

| Ambiente registrado | Python | NumPy | SciPy | Pillow | scikit-learn | joblib |
| --- | --- | --- | --- | --- | --- | --- |
| Multicategoria original | 3.11.9 | 2.4.6 | 1.17.1 | 13.0.0 | 1.9.1 | 1.6.0 |
| Controle de cor, referência RGB reconstruída e avaliação externa | 3.12.6 | 2.5.5 | 1.18.1 | 11.3.0 | 1.9.1 | 1.6.0 |

Os PNGs multicategoria registram Matplotlib 3.11.2. O ambiente atual usa 3.10.8, fixado em [requirements.txt](requirements.txt). A priorização semântica histórica do MVP depende de [requirements-semantic.txt](requirements-semantic.txt) e dos pesos e código ResNet-20 descritos no guia.

## Reprodução e saídas

- **Consultar resultados existentes.** Os manifestos, relatórios, tabelas e gráficos versionados podem ser lidos diretamente. Os pesos históricos do MVP estão nos respectivos diretórios de resultados.
- **Montar os dados.** Obtenha o CIFAKE v3 e preserve a árvore oficial em `data/raw/cifake/`. Monte as duas amostras do MVP pelos manifestos e confira os SHA-256. A etapa multicategoria usa diretamente os JPEGs originais referenciados pelo manifesto. [Dados e caminhos](data/README.md)
- **Executar novamente.** Use as sequências por fase no [guia de reprodução](documentacao/metodologia_reproducao.md), em uma cópia de trabalho separada com destinos adequados. Scripts históricos de preparação, frequência, treino e robustez podem regravar saídas padrão. A seleção, a extração e os gráficos multicategoria também escrevem nos caminhos originais. O experimento multicategoria só substitui seu destino existente com `--sobrescrever`. A extração, o treino e a comparação do controle de cor protegem os destinos já preenchidos.
- **Conferir artefatos.** Compare SHA-256 com os relatórios antes de reutilizar modelos e matrizes. JPEGs, NPZs e modelos locais do controle de cor ficam fora do Git. A reprodução byte a byte depende das versões, da plataforma e das bibliotecas de imagem.
- **Reproduzir a avaliação externa.** Use os originais históricos locais em `data/prepared/smoke/originals/` e os dez modelos da etapa 8 em `models/controle_cor/`, com a referência RGB em `referencia_rgb/`. A inferência e a análise usam destinos novos e dispensam novo treino. [Comandos e verificação](documentacao/metodologia_reproducao.md#fase-4--avaliação-externa-etapa-10) · [Procedência e artefatos](avaliacao_externa/README.md)

## Estrutura dos diretórios

| Caminho | Conteúdo |
| --- | --- |
| `preparacao_dados/`, `preparacao_independente/` | Seleção, revisão semântica e partições do MVP |
| `analise_frequencias/`, `extracao_caracteristicas/` | Espectros e características espaciais, espectrais e híbridas |
| `treinamento/`, `experimentos/`, `melhorias/`, `analise_resultados/` | Treino, transformações, avaliação e análise do MVP |
| `categorias/` | Seleção, extração, treino e figuras multicategoria |
| `controle_cor/` | Luminância, classificação, referência RGB e comparação pareada |
| `avaliacao_externa/` | Auditoria, seleção, extração espacial, inferência congelada e análise do GenImage |
| `resultados/`, `documentacao/`, `testes/` | Evidências experimentais, documentação e suíte automatizada |
| `data/`, `models/` | Manifestos, dados locais, derivados e modelos |

## Limitações e trabalhos futuros

As três primeiras fases usam JPEGs de 32 × 32 e três categorias do CIFAKE. A quarta usa uma amostra pequena do GenImage, com JPEGs REAL de dimensões variáveis e PNGs FAKE de 512 × 512. As classes externas têm conteúdo sem controle semântico e a aquisição histórica por streaming teve probabilidades desiguais de inclusão. Stable Diffusion 1.4 é o único gerador avaliado. Os modelos foram ajustados em 32 × 32 e a extração nativa testa sua transferência para outra escala. A diferença entre datasets envolve também conteúdo, procedência e compressão. [Limitações detalhadas](documentacao/sintese_final.md#limitações)

Os intervalos são exploratórios, condicionais aos modelos ajustados e sem correção para múltiplas comparações. O controle de cor altera informação cromática e dimensionalidade ao mesmo tempo. Trabalhos futuros incluem outros geradores e datasets, transformações inéditas, curvas com novas sementes, amostras externas maiores, controle de dimensionalidade e Late Fusion sob protocolo próprio.

## Referências

- Bird e Lotfi (2024). [CIFAKE, artigo IEEE Access](https://doi.org/10.1109/ACCESS.2024.3356122) · [Preprint](https://arxiv.org/abs/2303.14126) · [Repositório oficial](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images)
- Krizhevsky (2009). [Learning Multiple Layers of Features from Tiny Images](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf). As imagens REAL vêm do CIFAR-10 e as FAKE foram geradas com Stable Diffusion 1.4. [Dados e atribuições](data/README.md)
- Wang et al. (2020). [CNN-Generated Images Are Surprisingly Easy to Spot... for Now](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html)
- [Código e pesos da ResNet-20](https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a) · [Referências GenImage](documentacao/historico_genimage.md)
