# Detecção de imagens geradas por IA

**Autores:** João Henrique Oliveira Medina e Marcelo Fukuya Ohno · Universidade Federal de São Paulo, Campus São José dos Campos

Projeto acadêmico de Segurança da Informação, no tema de Análise Forense Digital, que compara classificadores Random Forest para distinguir imagens reais de sintéticas sob compressão, redimensionamento e desfoque. O estudo avalia a transferência entre categorias, a troca de RGB por luminância e a generalização dos modelos CIFAKE para o GenImage em escala reduzida e nativa.

[Leia a síntese final](documentacao/sintese_final.md) · [Consulte o protocolo e a reprodução](documentacao/metodologia_reproducao.md) · [Escolha figuras e tabelas](documentacao/indice_figuras.md)

## Fases experimentais

| Fase | Desenho | Resultado principal |
| --- | --- | --- |
| **1 · MVP original** | 420 automóveis do CIFAKE v3, selecionados por revisão humana após priorização com ResNet-20. Dez modelos espaciais, espectrais e híbridos, com e sem aumento. | No teste independente de 120 imagens do mesmo CIFAKE, o aumento de dados elevou o F1 médio transformado em 16,21 p.p. no espectral de três atributos e 20,13 p.p. no espectral ampliado. A vantagem dos híbridos sobre o espacial aumentado variou entre avaliações. |
| **2 · Ampliação multicategoria** | 35.970 imagens de automóvel, avião e cervo. Três especialistas, dois generalistas e curvas de aprendizado. São 50 ajustes principais e 90 ajustes adicionais para curvas de aprendizado. | No espacial aumentado, o F1 médio transformado foi 0,8443 para especialistas na própria categoria, 0,2975 fora dela e 0,7767 e 0,7655 nos dois generalistas. Acima de 900 imagens, o espacial aumentado não teve ganho em automóvel e teve ganho limitado em avião. |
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

## Bases de dados utilizadas

| Base de dados | Finalidade no projeto | Versão ou revisão | Acesso | Download |
| --- | --- | --- | --- | --- |
| CIFAKE | Ajuste e avaliação nas fases 1 a 3. REAL vem do CIFAR-10 e FAKE foi gerada com Stable Diffusion 1.4. | Kaggle v3 | [CIFAKE v3 no Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/versions/3) | [Download na página da v3](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/versions/3) pelo botão **Download** |
| CIFAR-10 | Origem das imagens REAL do CIFAKE. Para executar as fases 1 a 3, use os JPEGs distribuídos no CIFAKE v3. | CIFAR-10, recebido via CIFAKE v3 | [Página oficial](https://cave.cs.toronto.edu/kriz/cifar.html) | [Arquivo em formato Python](https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz) · [Outros formatos](https://cave.cs.toronto.edu/kriz/cifar.html#download) |
| GenImage | Benchmark de origem do recorte da avaliação externa. A distribuição oficial é uma fonte alternativa para localizar os arquivos do manifesto. | Subconjunto Stable Diffusion V1.4, partições oficiais `train` e `val` | [Repositório oficial](https://github.com/GenImage-Dataset/GenImage#dataset) | [Google Drive](https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS?usp=sharing) · [Baidu Yunpan](https://pan.baidu.com/s/1i0OFqYN5i6oFAxeK6bIwRQ), código `ztf1` |
| GenImage Arrow | Espelho de onde foram coletados por streaming os 400 originais históricos. A avaliação externa usa 356 deles. | `3f4b9f921a673be09a93b335ed728cea0c6ecf33`, configurações `sd14-train` e `sd14-test` | [Espelho no Hugging Face](https://huggingface.co/datasets/nebula/GenImage-arrow) · [Revisão histórica](https://huggingface.co/datasets/nebula/GenImage-arrow/commit/3f4b9f921a673be09a93b335ed728cea0c6ecf33) | [Arquivos da revisão](https://huggingface.co/datasets/nebula/GenImage-arrow/tree/3f4b9f921a673be09a93b335ed728cea0c6ecf33) · [Lista de arquivos do espelho](https://huggingface.co/datasets/nebula/GenImage-arrow/tree/main) |

O Git distribui os manifestos da seleção experimental. As bases completas e os arquivos originais das amostras ficam fora do repositório. Os manifestos registram identificadores, partições e SHA-256. Consulte os manifestos do [MVP inicial](data/preparados/cifake/manifest.csv), do [teste independente](data/preparados/cifake_teste_independente/manifest.csv), do [multicategoria e controle de cor](resultados/categorias/manifesto.csv) e da [avaliação externa](resultados/avaliacao_externa/manifesto.csv). A montagem e as condições de redistribuição do CIFAKE estão descritas no [guia de dados e atribuições](data/README.md).

## Instalação

Use PowerShell e Python 3.12. O clone abaixo usa a branch `main`, que reúne as quatro fases. Execute os comandos de uso na raiz do clone.

```powershell
git clone https://github.com/Marcenero/projeto-deteccao-imagem-IA.git
Set-Location projeto-deteccao-imagem-IA
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

| Ambiente registrado | Python | NumPy | SciPy | Pillow | scikit-learn | joblib |
| --- | --- | --- | --- | --- | --- | --- |
| Multicategoria original | 3.11.9 | 2.4.6 | 1.17.1 | 13.0.0 | 1.9.1 | 1.6.0 |
| Controle de cor, referência RGB reconstruída e avaliação externa | 3.12.6 | 2.5.5 | 1.18.1 | 11.3.0 | 1.9.1 | 1.6.0 |

Os PNGs multicategoria registram Matplotlib 3.11.2. O ambiente atual usa 3.10.8, fixado em [requirements.txt](requirements.txt). A priorização semântica histórica do MVP depende de [requirements-semantic.txt](requirements-semantic.txt) e dos pesos e código ResNet-20 descritos no guia.

## Como utilizar o projeto

### 1. Consultar os resultados existentes

Abra a [síntese final](documentacao/sintese_final.md), a seção [Resultados e figuras](#resultados-e-figuras) ou o [índice de figuras](documentacao/indice_figuras.md). Os manifestos definitivos, relatórios, tabelas e gráficos estão versionados, assim como os dez modelos históricos do MVP em `resultados/`. A consulta dispensa instalação, download de bases e treinamento.

### 2. Reproduzir as fases do CIFAKE

Extraia o CIFAKE v3 em `data/raw/cifake/`, com as pastas `train/REAL`, `train/FAKE`, `test/REAL` e `test/FAKE` diretamente sob essa raiz. Para o MVP, copie os 420 JPEGs para os caminhos indicados nos dois manifestos e confira o SHA-256 de cada cópia. Essa montagem recupera as partições publicadas sem repetir a seleção semântica. [Instruções de montagem](data/README.md#como-montar-a-amostra)

**Fase 1 · MVP.** Com as amostras montadas e os modelos históricos do Git, execute a avaliação independente e a consolidação em destinos novos. A consolidação lê as predições históricas no caminho padrão da avaliação.

```powershell
.\.venv\Scripts\python.exe -m melhorias.avaliacao_independente --saida data/derivados/reproducao_mvp/avaliacao
.\.venv\Scripts\python.exe -m analise_resultados.consolidar --saida data/derivados/reproducao_mvp/analise
```

Para refazer a extração, o treinamento e a avaliação inicial do MVP, use uma cópia de trabalho separada. Os módulos de treino leem as características no caminho padrão e podem regravar modelos e resultados.

```powershell
.\.venv\Scripts\python.exe -m extracao_caracteristicas.extrair
.\.venv\Scripts\python.exe -m treinamento.treinar
.\.venv\Scripts\python.exe -m experimentos.robustez
.\.venv\Scripts\python.exe -m melhorias.treinamento_robusto
.\.venv\Scripts\python.exe -m melhorias.treinamento_espectro_ampliado
```

A extração também aceita `--saida` para gerar apenas os vetores em outro local. O protocolo do teste independente exige os hashes dos modelos congelados. [Sequência completa do MVP](documentacao/metodologia_reproducao.md#reprodução-do-mvp)

**Fase 2 · Ampliação multicategoria.** Com os JPEGs sob `data/raw/cifake/`, o extrator lê o manifesto multicategoria versionado e gera o NPZ usado no treino. Para repetir também a seleção, execute `categorias.selecao` antes da extração, na cópia separada, pois ela regrava manifesto, exclusões e contagens.

```powershell
.\.venv\Scripts\python.exe -m categorias.caracteristicas
.\.venv\Scripts\python.exe -m categorias.experimento
.\.venv\Scripts\python.exe -m categorias.figuras
```

A extração e a geração de figuras escrevem nos caminhos padrão. O treino exige que `resultados/categorias/experimento/` esteja livre, salvo se for passado `--sobrescrever`. Os NPZs e os 50 modelos principais são locais. [Procedimento e versões da fase 2](documentacao/metodologia_reproducao.md#como-executar)

**Fase 3 · Controle de cor.** Em uma cópia separada, preserve o manifesto multicategoria, o relatório publicado da fase 2 e seus CSVs de referência. A extração em cinza usa os JPEGs CIFAKE referenciados pelo manifesto. O treino usa o NPZ em cinza e os relatórios para validar a entrada. A comparação usa as predições em cinza e obtém a referência RGB disponível ou a reconstrói a partir dos JPEGs.

```powershell
.\.venv\Scripts\python.exe -m controle_cor.caracteristicas
.\.venv\Scripts\python.exe -m controle_cor.experimento
.\.venv\Scripts\python.exe -m controle_cor.comparacao
```

Os comandos completos usam destinos fixos e recusam saídas existentes. Na cópia de reprodução, libere esses caminhos movendo as saídas publicadas da fase 3 para outra pasta. Os NPZs e modelos desta fase ficam em `data/derivados/controle_cor/` e `models/controle_cor/`, com subpastas `referencia_rgb/` para a reconstrução em RGB. [Destinos e procedimento da fase 3](documentacao/metodologia_reproducao.md#fase-3--controle-de-cor-etapa-8)

### 3. Reproduzir a avaliação externa no GenImage

Obtenha os 356 originais registrados no [manifesto externo](resultados/avaliacao_externa/manifesto.csv). Localize cada imagem por `caminho_original` e preserve seus bytes no `caminho_local` relativo à raiz, em `data/prepared/smoke/originals/`. Confira o SHA-256 de cada arquivo. Use os dez modelos espaciais aumentados congelados, cinco em `models/controle_cor/` e cinco RGB em `models/controle_cor/referencia_rgb/`. Confira os hashes no [inventário de modelos](resultados/avaliacao_externa/modelos.csv). Use Python 3.12.6 e as versões dos relatórios da fase 3, que a inferência verifica ao carregar os modelos.

```powershell
.\.venv\Scripts\python.exe -m avaliacao_externa.experimento --smoke
$reproExterna = "data/derivados/avaliacao_externa/reproducao"
.\.venv\Scripts\python.exe -m avaliacao_externa.experimento --saida "$reproExterna/resultados" --derivados "$reproExterna/matrizes"
.\.venv\Scripts\python.exe -m avaliacao_externa.comparacao --origem "$reproExterna/resultados"
```

O teste reduzido usa quatro originais do manifesto e os dez modelos, com saídas temporárias. A execução completa usa os 356 originais e destinos novos. A análise lê os CSVs e o NPZ gerados pela inferência e usa as métricas CIFAKE versionadas. Para recuperar também a comparação de atributos com o CIFAKE, são necessários os NPZs da fase 3 e seus relatórios de extração com os hashes registrados.

Os dez modelos congelados da fase 3 não estão no GitHub, portanto o clone sozinho não permite reexecutar a fase 4. Os resultados dessa fase estão versionados em [`resultados/avaliacao_externa/`](resultados/avaliacao_externa/) e podem ser consultados diretamente.

Num clone limpo, recupere os originais e obtenha os modelos congelados da fase 3. Se precisar reconstruir os modelos, compare seus hashes com os registrados antes de tentar a avaliação. A inferência rejeita originais ou modelos com SHA-256 divergente. Os NPZs também ficam fora do Git. A reprodução byte a byte depende das versões das bibliotecas e do ambiente. [Procedência, protocolo e reprodução](avaliacao_externa/README.md) · [Comandos e verificações da fase 4](documentacao/metodologia_reproducao.md#fase-4--avaliação-externa-etapa-10)

## Testes automatizados

Na raiz, com as dependências instaladas e os JPEGs das duas amostras do MVP montados conforme os manifestos, execute:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s testes -v
```

A suíte completa usa os manifestos, os 420 JPEGs preparados e os artefatos históricos do MVP versionados em `resultados/`. Alguns testes ajustam classificadores pequenos em diretórios temporários. Na consolidação do controle de cor, passaram 76 testes. A consolidação externa registrou **83 testes aprovados** com Python 3.12.6. [Montagem das amostras](data/README.md#como-montar-a-amostra)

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
