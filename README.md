# Detecção de imagens geradas por IA

## Sobre o projeto

Projeto acadêmico de Segurança da Informação que investiga a detecção de imagens sintéticas e a sensibilidade dos classificadores a transformações digitais. O dataset definitivo é o **CIFAKE**, restrito a automóveis de passeio em imagens JPEG de 32 × 32 pixels. A avaliação independente e a análise estatística da Etapa 6 estão concluídas.

## Objetivo e pergunta de pesquisa

Como características espaciais e de frequência, isoladas ou combinadas, se comportam na detecção de imagens geradas por IA após compressão, redimensionamento e desfoque? O estudo compara Random Forest com e sem aumento de dados e uma representação espectral ampliada. Os resultados são exploratórios e restritos ao domínio investigado.

## Dataset CIFAKE

Foi utilizada a versão 3 do [CIFAKE no Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images). As imagens REAL vêm do CIFAR-10; as FAKE foram geradas com Stable Diffusion 1.4. Os rótulos binários são REAL = 0 e FAKE = 1. Consulte o [artigo CIFAKE](https://doi.org/10.1109/ACCESS.2024.3356122) e seu [repositório](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images).

| Amostra | REAL | FAKE | Imagens de origem | Uso |
| --- | ---: | ---: | ---: | --- |
| Treino | 105 | 105 | 210 | Ajuste dos modelos |
| Validação | 15 | 15 | 30 | Comparação exploratória |
| Teste inicial | 30 | 30 | 60 | Robustez inicial |
| Teste independente | 60 | 60 | 120 | Avaliação independente |

São **420 imagens de origem selecionadas**. O teste independente usa outras imagens da partição oficial de teste do mesmo CIFAKE; não é um dataset externo. O histórico anterior de investigação GenImage está em [documentacao/historico_genimage.md](documentacao/historico_genimage.md).

## Seleção semântica e particionamento

Uma ResNet-20 pré-treinada em CIFAR-10 priorizou candidatos para revisão humana, sem decidir automaticamente a categoria. A revisão aceitou automóveis de passeio reconhecíveis, rejeitou outros veículos e marcou dúvidas como `ambiguo`. As folhas misturam classes e ocultam origem e confiança. A amostra inicial usou seed 42: treino e validação experimentais vêm do treino oficial; o teste inicial vem do teste oficial.

Para o teste independente, a seed 43 selecionou 60 imagens por classe entre as confirmadas por revisão humana. Foram excluídos os identificadores e hashes das 300 imagens anteriores e dos 4.000 candidatos históricos. A triagem dHash de 64 bits, distância de Hamming ≤ 3, não encontrou pares suspeitos; ela não garante ausência absoluta de duplicatas perceptuais. Os bytes JPEG foram preservados.

Os manifestos locais são `data/preparados/cifake/manifest.csv` e `data/preparados/cifake_teste_independente/manifest.csv`. Seus SHA-256 são, respectivamente, `6df4a531c3af61590b6f1e23c1ea99e24eebea452c7cc8e46686a96c8a764e2c` e `34bd18276507e233b8fde0f9011d3c30d4990fac7ba4c053827d5905409fb12d`.

## Fluxo metodológico

```mermaid
flowchart TD
    A[CIFAKE] --> B[Priorização semântica ResNet-20]
    B --> C[Revisão humana]
    C --> D[Particionamento experimental]
    D --> T[Treino: 210 imagens]
    D --> V[Validação: 30 imagens]
    D --> X[Teste inicial: 60 imagens]
    T --> U[Originais e aumento de dados]
    U --> F[Extração espacial e espectral]
    F --> H[Representações espaciais, espectrais e híbridas]
    H --> M[Dez modelos Random Forest]
    M --> R[Avaliação de robustez]
    V --> R
    X --> R
    A --> I[Seleção e revisão independentes]
    I --> J[Teste independente: 120 imagens]
    M --> K[Avaliação independente]
    J --> K
    K --> S[Análise estatística pareada]
```

## Extração de características

As imagens são carregadas em RGB, mantidas em 32 × 32 e convertidas para `float64` em [0, 1]. A escala de cinza é `Y = 0,299 R + 0,587 G + 0,114 B`.

As **40 características espaciais** são médias e desvios padrão RGB (6), histogramas normalizados com oito intervalos fixos por canal (24), correlações de Pearson entre canais (3), médias das diferenças absolutas entre vizinhos horizontais e verticais por canal (6) e variância do Laplaciano em cinza (1). Correlações envolvendo canal constante são definidas como zero. O Laplaciano usa kernel `[[0,1,0],[1,-4,1],[0,1,0]]` e repetição da borda.

A FFT 2D é aplicada após subtração da média. Calcula-se `fftshift(fft2(Y − média))` e potência `|F|²`, normalizada pela soma na região `0 < r ≤ 0,50` ciclos/pixel. Excluem-se DC e os cantos fora dessa região, que contém 794 coeficientes. O perfil exploratório tem 16 intervalos radiais; a grade tem passo de 1/32 ciclo/pixel.

| Representação | Entradas | Dimensão |
| --- | --- | ---: |
| Espacial | Estatísticas, histogramas, correlações, diferenças e Laplaciano | 40 |
| Espectral original | E1, E2, E3 | 3 |
| Espectral ampliada | E1, E2, E3, B2, B3, B4, centróide, entropia | 8 |
| Híbrida original | Espacial + espectral original | 43 |
| Híbrida ampliada | Espacial + espectral ampliada | 48 |

Os identificadores, rótulos, caminhos e partições são metadados, não entradas. A ordem das características é registrada nos relatórios dos modelos. Para imagens de energia espectral nula, os vetores espectrais são definidos como zero e o caso é registrado.

## Classificadores Random Forest

São **dez classificadores**, um para cada representação com treino original e outro com aumento de dados. Cada floresta calcula a média das probabilidades de classe estimadas pelas árvores e escolhe a classe de maior média; em empate, a decisão padrão favorece a primeira classe, REAL. FAKE é a classe positiva.

Todos usam `n_estimators=300`, `max_depth=6`, `min_samples_split=4`, `min_samples_leaf=2`, `max_features=1.0`, `criterion="gini"`, `bootstrap=True`, `random_state=42` e `n_jobs=-1`. Não houve busca de hiperparâmetros nem ajuste de limiar. A importância por redução de impureza não demonstra causalidade e pode ser afetada por correlações.

## Transformações digitais

Cada transformação parte da imagem original, sem encadeamento. Os sete cenários são: original; JPEG 75 e 30 em memória, com `subsampling=0`, `optimize=False`, `progressive=False`; resize 32→24→32 e 32→16→32, com Lanczos na redução e bilinear no retorno; e blur gaussiano com sigma 0,5 e 1,0, bordas `reflect`, `truncate=4`, sem mistura de canais e com arredondamento para RGB de 8 bits. O retorno ao tamanho original não recupera informação perdida. As imagens já possuem compressão JPEG histórica.

## Data Augmentation

Cada uma das 210 imagens de treino fornece a versão original e seis transformadas: **1.470 instâncias**, com 735 por classe. As versões são dependentes da mesma imagem de origem. Validação e teste não entram no ajuste. A aplicação do princípio de aumento a Random Forest adapta, sem reproduzir integralmente, a investigação com redes neurais de [Wang et al. (2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html).

## Ampliação espectral

As sete faixas são B1 `(0; 0,0625)`, B2 `[0,0625; 0,125)`, B3 `[0,125; 0,1875)`, B4 `[0,1875; 0,25)`, E1 `[0,25; 0,3125)`, E2 `[0,3125; 0,375)` e E3 `[0,375; 0,50]`. E1–E3 são as três entradas espectrais originais. A versão ampliada adiciona B2–B4, centróide `Σ rᵢpᵢ` e entropia normalizada `−Σ pᵢ ln(pᵢ)/ln(K)`, com `0 ln(0) = 0`.

B1 é diagnóstico: as sete energias somam 1 quando a energia é não nula. Etotal também não é entrada, pois é a soma de E1–E3. Os modelos e vetores anteriores permanecem inalterados.

## Avaliação independente

Os dez modelos congelados foram avaliados nas 120 imagens independentes e seus sete cenários: **840 instâncias**, **70 combinações** e **8.400 predições individuais**. A métrica principal congelada é o F1 médio nos seis cenários transformados. Acurácia, precisão, recall, F1, especificidade e matrizes de confusão também foram registradas. As comparações são pareadas pelo identificador da imagem.

## Resultados e análise estatística

| Modelo | F1 original | F1 médio transformado | Pior F1 transformado |
| --- | ---: | ---: | ---: |
| Espacial original | 0,883 | 0,837 | 0,741 |
| Espacial aumentado | 0,876 | 0,857 | 0,818 |
| Espectral original | 0,667 | 0,295 | 0,085 |
| Espectral aumentado | 0,628 | 0,457 | 0,351 |
| Espectral ampliado original | 0,720 | 0,445 | 0,213 |
| Espectral ampliado aumentado | 0,718 | 0,646 | 0,588 |
| Híbrido original | 0,831 | 0,567 | 0,342 |
| Híbrido aumentado | 0,876 | 0,856 | 0,809 |
| Híbrido ampliado original | 0,821 | 0,606 | 0,444 |
| Híbrido ampliado aumentado | 0,855 | 0,851 | 0,803 |

O aumento de dados elevou numericamente o F1 médio transformado nas cinco representações; no espacial, o IC da diferença inclui zero. A ampliação espectral beneficiou principalmente os modelos exclusivamente espectrais. O espacial e os híbridos aumentados ficaram próximos; a superioridade numérica híbrida observada na validação não se confirmou no teste independente.

O bootstrap usa **10.000 reamostragens**, seed 42, estratificadas por classe e pareadas por imagem, preservando todos os cenários e modelos. Os ICs percentis de 95% abaixo são calculados diretamente sobre as diferenças de F1 médio transformado:

| Comparação: segundo menos primeiro | Diferença | IC 95% |
| --- | ---: | ---: |
| Espacial aumentado → híbrido aumentado | −0,0010 | [−0,0068; 0,0038] |
| Espacial aumentado → híbrido ampliado aumentado | −0,0060 | [−0,0374; 0,0281] |
| Híbrido aumentado → híbrido ampliado aumentado | −0,0049 | [−0,0369; 0,0298] |

Um intervalo que inclui zero não demonstra equivalência. Os ICs são condicionais aos modelos treinados e não incluem variação de novos treinamentos; as comparações são exploratórias. Veja [tabelas](resultados/analise_final/tabelas/), [síntese](resultados/analise_final/sintese_resultados.md) e [relatório](resultados/analise_final/relatorio.json).

![F1 médio dos modelos](resultados/analise_final/figuras/06_f1_medio.png)

![Intervalos das diferenças pareadas](resultados/analise_final/figuras/11_diferencas_pareadas.png)

## Experimento multicategoria

Esta etapa amplia o estudo dos 420 automóveis para **todas as imagens de três categorias do CIFAKE**. Ela compara detectores especialistas em uma categoria com detectores generalistas e testa se um modelo treinado em uma categoria funciona em outra. O CIFAKE só tem as dez classes do CIFAR-10, então a categoria "paisagem" foi substituída por **cervo**, a classe com mais cenário natural (mato, grama, floresta). Avião e automóvel são objetos feitos pelo homem, fotografados sobre céu, pista ou rua.

### Seleção pelo nome do arquivo

No CIFAKE v3, o número entre parênteses no nome do arquivo é o índice da classe CIFAR-10 mais um:

- `1000 (2).jpg` é automóvel;
- `1000 (5).jpg` é cervo;
- arquivos sem sufixo, como `1000.jpg`, são aviões.

Cada sufixo tem exatamente 5.000 imagens por classe no treino oficial e 1.000 no teste oficial, tanto em REAL quanto em FAKE. A seleção usa essa regra e dispensa a ResNet-20 e a revisão humana do piloto. Folhas de contato com imagens sorteadas de cada categoria confirmaram a regra.

Para cada categoria e classe, o treino oficial é embaralhado com seed 42: 500 imagens vão para a validação e 4.500 para o treino. O teste é o teste oficial, sem as imagens que tenham, em qualquer imagem de treino ou validação das três categorias:

- duplicata exata (SHA-256); ou
- quase duplicata: dHash de 64 bits com distância de Hamming ≤ 3, o mesmo critério do piloto.

Nenhuma duplicata exata foi encontrada. Foram excluídas 30 imagens de teste por quase duplicata, listadas em [exclusoes.csv](resultados/categorias/exclusoes.csv).

| Categoria | Treino (REAL + FAKE) | Validação | Teste REAL | Teste FAKE |
| --- | ---: | ---: | ---: | ---: |
| Avião | 4.500 + 4.500 | 500 + 500 | 991 | 995 |
| Automóvel | 4.500 + 4.500 | 500 + 500 | 993 | 999 |
| Cervo | 4.500 + 4.500 | 500 + 500 | 992 | 1.000 |
| **Total** | **27.000** | **3.000** | **2.976** | **2.994** |

O [manifesto](resultados/categorias/manifesto.csv) lista as 35.970 imagens com categoria, divisão, ordem de sorteio, SHA-256 e dHash; o hash dele está em [selecao.json](resultados/categorias/selecao.json). As imagens continuam em `data/raw/cifake/` e não são copiadas.

### Protocolo

Hiperparâmetros, transformações, características e as dez configurações (cinco representações, com e sem aumento de dados) são os mesmos do piloto. As 48 características de cada imagem e cenário vêm das mesmas funções. Nas 114 imagens do teste independente do piloto que continuam no manifesto, os 798 vetores extraídos são idênticos aos do piloto.

| Treino | Imagens de treino | Avaliação |
| --- | ---: | --- |
| `especialista_<categoria>` | 9.000 | validação e teste das três categorias |
| `generalista` | 27.000 | validação e teste das três categorias |
| `generalista_balanceado` | 9.000 (1.500 por classe e categoria) | validação e teste das três categorias |
| `curva_<categoria>_<n>` | 210, 900 e 3.000 | teste da própria categoria |

O generalista balanceado tem o mesmo tamanho de um especialista. Assim, a comparação separa o efeito de **misturar categorias** do efeito de **ter mais imagens**. Os subconjuntos da curva de aprendizado são aninhados, e o de 210 imagens tem o tamanho do treino do piloto.

São 50 modelos principais e 90 da curva. Cada modelo principal é avaliado nos sete cenários da validação e do teste de cada categoria; os da curva, no teste da própria categoria.

A métrica principal continua sendo o **F1 médio nos seis cenários transformados**. Também são registrados F1 original, AUC, acurácia, precisão, recall, especificidade e matriz de confusão.

O bootstrap tem 10.000 reamostragens, estratificadas por classe e pareadas por imagem, e é feito no teste de cada categoria. As categorias usam reamostragens independentes, então as médias entre categorias também têm intervalo.

As comparações pareadas são:

- generalista menos especialista;
- generalista balanceado menos especialista;
- generalista menos generalista balanceado;
- transferência: especialista de outra categoria menos o especialista da categoria do teste;
- 9.000 menos 210 imagens de treino;
- representações;
- aumento de dados.

A validação não foi usada para escolher nada: não houve busca de hiperparâmetros nem ajuste de limiar.

### Como executar

Na raiz do projeto, com o CIFAKE v3 em `data/raw/cifake/`:

```powershell
python -m categorias.selecao          # manifesto, exclusões e contagens (cerca de 1 min)
python -m categorias.caracteristicas  # 35.970 imagens x 7 cenários x 48 atributos (cerca de 3 min)
python -m categorias.experimento      # 140 modelos, métricas e bootstrap
python -m categorias.figuras          # figuras a partir das tabelas
```

A seleção e a extração regravam seus arquivos, com o mesmo conteúdo para os mesmos dados. O experimento recusa sobrescrever `resultados/categorias/experimento/` sem `--sobrescrever`. Arquivos grandes ficam fora do Git:

- características e predições em `data/derivados/categorias/`;
- os 50 modelos principais em `models/categorias/`.

Os relatórios JSON registram os hashes desses arquivos.

### Resultados

A tabela mostra o F1 médio nos seis cenários transformados do modelo espacial aumentado. As linhas são o treino e as colunas, a categoria do teste. O híbrido aumentado dá praticamente os mesmos valores.

| Treino | Teste avião | Teste automóvel | Teste cervo |
| --- | ---: | ---: | ---: |
| Especialista avião | **0,823** | 0,573 | 0,258 |
| Especialista automóvel | 0,375 | **0,865** | 0,083 |
| Especialista cervo | 0,119 | 0,377 | **0,845** |
| Generalista (27.000) | 0,764 | 0,818 | 0,748 |
| Generalista balanceado (9.000) | 0,742 | 0,792 | 0,762 |

Os principais resultados no teste, com ICs de 95%, são:

- **O modelo treinado em uma categoria não funciona nas outras.** Na média das três categorias (espacial aumentado):
  - na própria categoria, o especialista tem F1 médio transformado de 0,844 [0,836; 0,852];
  - em outra categoria, cai para 0,298 (diferença −0,547 [−0,559; −0,535]);
  - o pior caso é automóvel → cervo, com 0,083.

  Quase todos os erros são imagens FAKE aceitas como REAL. Por exemplo, o especialista de automóvel (híbrido aumentado, cenário original) no teste de cervo tem recall 0,025 e especificidade 0,980. Nos modelos espacial e híbrido aumentados, a AUC em outra categoria fica entre 0,63 e 0,90: parte da ordenação se mantém, mas o limiar aprendido não serve para outra categoria. Avião → automóvel é a transferência menos ruim.
- **O generalista fica entre os dois extremos.** Em todas as categorias ele perde para o especialista: −4,7 p.p. em automóvel, −5,9 em avião e −9,7 em cervo, com ICs que excluem zero. Na média, a perda é de −6,8 p.p. [−7,6; −5,9].

  Com 27.000 imagens em vez de 9.000, o generalista ganha 2,5 p.p. em automóvel e 2,2 em avião, mas perde 1,3 em cervo ([−2,2; −0,5]). Misturar categorias custa desempenho, e mais imagens de outras categorias não compensam isso em cervo.
- **Espacial e híbrido continuam empatados.** As diferenças entre espacial aumentado, híbrido aumentado e híbrido ampliado aumentado ficam entre −0,006 e +0,008, e os ICs incluem zero em quase todos os casos. Isso confirma, com teste 16 vezes maior, o empate observado no piloto.

  As características espectrais somam de 1% a 8% da importância dos modelos híbridos ampliados aumentados (de 5% a 34% nos sem aumento). As mais importantes são estatísticas de cor, e a principal muda conforme a categoria: correlação R–B em automóvel, média do vermelho em avião e correlação G–B em cervo. Isso sugere que cada especialista aprende pistas de cor próprias da categoria, o que é compatível com a falha de transferência. Importância por impureza não demonstra causa.
- **Os modelos só espectrais são fracos, mas transferem menos mal.** Os espectrais aumentados têm F1 médio transformado entre 0,39 e 0,66 na própria categoria, e a queda em outra categoria é de −0,23 no espectral ampliado aumentado, contra −0,55 no espacial.
- **Mais imagens ajudam pouco depois de mil.** De 210 para 9.000 imagens de treino, o espacial aumentado ganha:
  - 3,8 p.p. [2,4; 5,2] em automóvel;
  - 5,0 p.p. [3,7; 6,4] em avião;
  - 4,8 p.p. [3,3; 6,3] em cervo.

  Em automóvel e avião, a curva estabiliza por volta de 900 imagens; em cervo, ela sobe até 3.000. Uma hipótese, não testada, é que os hiperparâmetros congelados (`max_depth=6`) limitem o ganho com mais dados.
- **O aumento de dados se repete em escala.** Ele dá grandes ganhos aos modelos espectrais. No espacial, o ganho é de 6,0 p.p. em avião e não é significativo em automóvel nem em cervo.
- **Validação e teste ficaram próximos.** O F1 original dos especialistas difere no máximo 0,04 entre os dois.

![Matriz de transferência](resultados/categorias/experimento/figuras/01_matriz_transferencia.png)

![Especialistas e generalistas](resultados/categorias/experimento/figuras/02_especialista_generalista.png)

![Queda na transferência entre categorias](resultados/categorias/experimento/figuras/03_queda_transferencia.png)

![Curva de aprendizado](resultados/categorias/experimento/figuras/04_curva_aprendizado.png)

As tabelas completas estão em [resultados/categorias/experimento](resultados/categorias/experimento/):

- `resumo_teste.csv`: F1, ICs e AUC por modelo e categoria;
- `diferencas_pareadas.csv`: 213 comparações;
- `medias_categorias.csv`;
- `matriz_transferencia.csv`;
- `curva_aprendizado.csv`;
- `metricas_teste.csv` e `metricas_validacao.csv`: por cenário;
- `importancias.csv`.

### Limitações do experimento multicategoria

- As três categorias usam o mesmo gerador (Stable Diffusion 1.4). A transferência medida é entre conteúdos, não entre geradores.
- Os rótulos de categoria das imagens FAKE vêm do prompt usado no CIFAKE e foram conferidos só por amostragem visual.
- Os hiperparâmetros foram herdados do piloto, sem busca.
- As 213 comparações são exploratórias e não têm correção para múltiplas comparações.
- A triagem dHash não garante ausência de duplicatas perceptuais.
- As transformações avaliadas são as mesmas usadas no aumento de dados.

## Instalação e dependências

Na raiz do projeto, com Python 3.12 e PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt
```

O segundo arquivo é necessário para a ResNet-20 de priorização. Código e pesos adicionais da revisão `786c16252c0fc58ee9adac063f8337cc4a7a497a` devem estar nos caminhos previstos em `preparacao_dados/selecao_semantica.py`; a implementação verifica seus hashes. O arquivo de pesos `cifar10_resnet20-4118986f.pt` e o código do modelo devem ser obtidos do [projeto oficial](https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a).

## Reprodução dos experimentos

O diretório `data/` é ignorado pelo Git. Obtenha a versão 3 do CIFAKE pela fonte indicada e extraia os diretórios oficiais em `data/raw/cifake/`, preservando nomes e bytes. Os CSVs de revisão e os mapas precisam estar disponíveis em `resultados/cifake/` e `resultados/melhorias/teste_independente/`; o manifesto independente também depende do protocolo e das anotações preservadas. A reconstrução é possível com esses arquivos e os dados originais íntegros, mas não há garantia de reprodução byte a byte dos modelos em ambientes ou versões diferentes. Confira os hashes registrados antes de reutilizá-los.

Os comandos abaixo usam `python` para representar o Python do ambiente virtual. **Leia os efeitos antes de executá-los:**

```powershell
# Reconstruir a amostra inicial a partir das anotações existentes
python -m preparacao_dados.cifake prepare

# Análise e extração das características iniciais
python -m analise_frequencias.explorar
python -m extracao_caracteristicas.extrair --saida resultados/caracteristicas_reproducao

# Preparação da amostra independente, seguida de revisão humana
python -m preparacao_independente.preparar preparar
python -m preparacao_independente.preparar revisar
python -m preparacao_independente.preparar status
python -m preparacao_independente.finalizar

# Avaliação dos modelos congelados e consolidação
python -m melhorias.avaliacao_independente --saida resultados/melhorias/teste_independente/avaliacao_reproducao
python -m analise_resultados.consolidar --saida resultados/analise_final_reproducao
```

`cifake prepare` depende das anotações históricas e pode gravar no destino e resumo originais; faça backup antes. `analise_frequencias.explorar` sobrescreve `resultados/frequencias/`; a extração aceita `--saida`, mas grava nos arquivos desse destino. A preparação independente recusa candidatos existentes; a revisão altera o CSV de anotações e depende de intervenção humana; a finalização recusa destino existente e exige cotas e verificações de integridade. Avaliação e consolidação recusam pastas de saída existentes e exigem os manifestos, protocolo, modelos e resultados prévios.

Para reconstruir modelos e resultados intermediários, os pontos de entrada são `python -m treinamento.treinar`, `python -m experimentos.robustez`, `python -m melhorias.treinamento_robusto` e `python -m melhorias.treinamento_espectro_ampliado`. **Eles treinam ou avaliam novamente e sobrescrevem saídas em seus diretórios padrão**; preserve os artefatos antes de usá-los. A avaliação independente e a consolidação usam os modelos e predições congelados e não exigem novo treinamento.

## Estrutura de diretórios

```text
preparacao_dados/          preparação CIFAKE e ferramentas históricas GenImage
analise_frequencias/       FFT e exploração radial
extracao_caracteristicas/  características espaciais e espectrais originais
treinamento/               treinamento e métricas dos modelos iniciais
experimentos/              transformações e robustez inicial
melhorias/                 aumento, espectro ampliado e avaliação independente
preparacao_independente/   candidatos, revisão e finalização
analise_resultados/        consolidação, ablação e bootstrap
categorias/                experimento multicategoria: seleção, extração, treino e figuras
testes/                    testes automatizados
resultados/                resultados e relatórios por etapa
documentacao/              histórico GenImage
data/                      dados locais ignorados pelo Git
```

## Testes automatizados

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s testes -v
```

Na última execução, **55 testes passaram**. Eles cobrem processamento, características, partições, integridade, métricas e bootstrap, incluindo a seleção pelo sufixo, as exclusões e o bootstrap por contagens do experimento multicategoria. Alguns testes existentes ajustam pequenos classificadores temporários; não substituem os dez modelos experimentais.

## Limitações

O treino é pequeno, a validação tem apenas 30 imagens e a resolução de 32 × 32 limita a análise. Há uma única categoria semântica, um gerador específico, JPEG histórico, possíveis vieses do CIFAKE e seleção semântica assistida. As variantes de uma imagem não são independentes. As transformações avaliadas são conhecidas pelos modelos aumentados; o estudo não demonstra robustez a transformações inéditas nem generalização direta a outros datasets ou geradores. Falsos positivos podem contestar imagens autênticas; falsos negativos podem aceitar imagens sintéticas como autênticas.

## Trabalhos futuros

- Estender o experimento multicategoria a outras classes do CIFAKE e a outros geradores.
- Investigar Late Fusion, transformações não utilizadas no treinamento e imagens de maior resolução.

## Referências

- Bird e Lotfi. [CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images](https://doi.org/10.1109/ACCESS.2024.3356122).
- Wang et al. [CNN-Generated Images Are Surprisingly Easy to Spot... for Now](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html), CVPR 2020.
- [Código e pesos da ResNet para CIFAR-10](https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a).
