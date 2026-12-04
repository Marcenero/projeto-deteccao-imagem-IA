# Metodologia e reprodução detalhadas

[Visão geral](../README.md) · [Síntese acadêmica](sintese_final.md) · [Índice de figuras](indice_figuras.md)

## Contexto do projeto

Projeto acadêmico de Segurança da Informação que investiga a detecção de imagens sintéticas e a sensibilidade dos classificadores a transformações digitais. O ajuste usa imagens JPEG de 32 × 32 pixels do **CIFAKE**. O MVP selecionou automóveis de passeio por revisão humana. O experimento multicategoria usa as categorias automóvel, avião e cervo inferidas pelo nome do arquivo. A avaliação externa reutiliza originais do **GenImage SD 1.4** para medir a transferência dos modelos congelados entre datasets e escalas espaciais.

## Objetivo e pergunta de pesquisa

Como características espaciais e de frequência, isoladas ou combinadas, se comportam na detecção de imagens geradas por IA após compressão, redimensionamento e desfoque? O estudo compara Random Forest com e sem aumento de dados e uma representação espectral ampliada. Os resultados são exploratórios e restritos ao domínio investigado.

## Fase 1 · MVP original (etapas 1 a 6)

### Dataset CIFAKE e amostras do MVP

Foi utilizada a versão 3 do [CIFAKE no Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/versions/3). As imagens REAL vêm do CIFAR-10; as FAKE foram geradas com Stable Diffusion 1.4. Os rótulos binários são REAL = 0 e FAKE = 1. Consulte o [artigo CIFAKE](https://doi.org/10.1109/ACCESS.2024.3356122) e seu [repositório](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images).

| Amostra | REAL | FAKE | Imagens de origem | Uso |
| --- | ---: | ---: | ---: | --- |
| Treino | 105 | 105 | 210 | Ajuste dos modelos |
| Validação | 15 | 15 | 30 | Comparação exploratória |
| Teste inicial | 30 | 30 | 60 | Robustez inicial |
| Teste independente | 60 | 60 | 120 | Avaliação independente |

São **420 imagens de origem selecionadas**. O teste independente usa outras imagens da partição oficial de teste do mesmo CIFAKE. A investigação inicial avaliou a preparação de amostras GenImage, incluindo diferenças de formato e resolução entre classes e dificuldades para estabelecer o mapeamento semântico. O protocolo final foi desenvolvido com CIFAKE v3. [Histórico GenImage](historico_genimage.md)

### Seleção semântica e particionamento

Uma ResNet-20 pré-treinada em CIFAR-10 priorizou candidatos para revisão humana, sem decidir automaticamente a categoria. A revisão aceitou automóveis de passeio reconhecíveis, rejeitou outros veículos e marcou dúvidas como `ambiguo`. As folhas misturam classes e ocultam origem e confiança. A amostra inicial usou seed 42: treino e validação experimentais vêm do treino oficial; o teste inicial vem do teste oficial.

Para o teste independente, a seed 43 selecionou 60 imagens por classe entre as confirmadas por revisão humana. Foram excluídos os identificadores e hashes das 300 imagens anteriores e dos 4.000 candidatos históricos. A triagem dHash de 64 bits, distância de Hamming ≤ 3, não encontrou pares suspeitos; ela não garante ausência absoluta de duplicatas perceptuais. Os bytes JPEG foram preservados.

Os manifestos locais são `data/preparados/cifake/manifest.csv` e `data/preparados/cifake_teste_independente/manifest.csv`. Seus SHA-256 são, respectivamente, `6df4a531c3af61590b6f1e23c1ea99e24eebea452c7cc8e46686a96c8a764e2c` e `34bd18276507e233b8fde0f9011d3c30d4990fac7ba4c053827d5905409fb12d`.

### Fluxo metodológico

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

### Extração de características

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

### Classificadores Random Forest

São **dez classificadores**, um para cada representação com treino original e outro com aumento de dados. Cada floresta calcula a média das probabilidades de classe estimadas pelas árvores e escolhe a classe de maior média; em empate, a decisão padrão favorece a primeira classe, REAL. FAKE é a classe positiva.

Todos usam `n_estimators=300`, `max_depth=6`, `min_samples_split=4`, `min_samples_leaf=2`, `max_features=1.0`, `criterion="gini"`, `bootstrap=True`, `random_state=42` e `n_jobs=-1`. Não houve busca de hiperparâmetros nem ajuste de limiar. A importância por redução de impureza não demonstra causalidade e pode ser afetada por correlações.

### Transformações digitais

Cada transformação parte da imagem original, sem encadeamento. Os sete cenários são: original; JPEG 75 e 30 em memória, com `subsampling=0`, `optimize=False`, `progressive=False`; resize 32→24→32 e 32→16→32, com Lanczos na redução e bilinear no retorno; e blur gaussiano com sigma 0,5 e 1,0, bordas `reflect`, `truncate=4`, sem mistura de canais e com arredondamento para RGB de 8 bits. O retorno ao tamanho original não recupera informação perdida. As imagens já possuem compressão JPEG histórica.

### Data Augmentation

Cada uma das 210 imagens de treino fornece a versão original e seis transformadas: **1.470 instâncias**, com 735 por classe. As versões são dependentes da mesma imagem de origem. Validação e teste não entram no ajuste. A aplicação do princípio de aumento a Random Forest adapta, sem reproduzir integralmente, a investigação com redes neurais de [Wang et al. (2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html).

### Ampliação espectral

As sete faixas são B1 `(0; 0,0625)`, B2 `[0,0625; 0,125)`, B3 `[0,125; 0,1875)`, B4 `[0,1875; 0,25)`, E1 `[0,25; 0,3125)`, E2 `[0,3125; 0,375)` e E3 `[0,375; 0,50]`. E1–E3 são as três entradas espectrais originais. A versão ampliada adiciona B2–B4, centróide `Σ rᵢpᵢ` e entropia normalizada `−Σ pᵢ ln(pᵢ)/ln(K)`, com `0 ln(0) = 0`.

B1 é diagnóstico: as sete energias somam 1 quando a energia é não nula. Etotal também não é entrada, pois é a soma de E1–E3. Os modelos e vetores anteriores permanecem inalterados.

### Avaliação independente

Os dez modelos congelados foram avaliados nas 120 imagens independentes e seus sete cenários: **840 instâncias**, **70 combinações** e **8.400 predições individuais**. A métrica principal congelada é o F1 médio nos seis cenários transformados. Acurácia, precisão, recall, F1, especificidade e matrizes de confusão também foram registradas. As comparações são pareadas pelo identificador da imagem.

### Resultados e análise estatística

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

Um intervalo que inclui zero não demonstra equivalência. Os ICs são condicionais aos modelos treinados e não incluem variação de novos treinamentos; as comparações são exploratórias. Veja [tabelas](../resultados/analise_final/tabelas/), [síntese](../resultados/analise_final/sintese_resultados.md) e [relatório](../resultados/analise_final/relatorio.json).

![F1 médio dos modelos](../resultados/analise_final/figuras/06_f1_medio.png)

![Intervalos das diferenças pareadas](../resultados/analise_final/figuras/11_diferencas_pareadas.png)

## Fase 2 · Ampliação multicategoria (etapa 7)

Esta etapa amplia o estudo para três categorias do CIFAKE e mede o desempenho de detectores especialistas e generalistas, inclusive ao transferir um especialista para outra categoria. Cervo foi escolhido para incluir imagens que podem conter cenários naturais. O CIFAKE não possui uma classe específica de paisagem.

### Seleção pelo nome do arquivo

O código usa uma convenção observada nos arquivos do CIFAKE v3. O número entre parênteses corresponde ao índice da classe CIFAR-10 mais um.

- `1000 (2).jpg` é automóvel;
- `1000 (5).jpg` é cervo;
- arquivos sem sufixo, como `1000.jpg`, são aviões.

Cada padrão de nome tem 5.000 imagens por rótulo binário no treino oficial e 1.000 no teste oficial. A convenção foi conferida visualmente por amostragem na etapa de implementação. Em FAKE, a categoria indica o conteúdo solicitado na geração. O nome pode divergir do conteúdo visível, e a seleção multicategoria não inclui revisão individual nem aplica o critério visual de automóvel de passeio usado no MVP.

Para cada categoria e classe, o treino oficial é embaralhado com seed 42: 500 imagens vão para a validação e 4.500 para o treino. O teste é o teste oficial, sem as imagens que tenham, em qualquer imagem de treino ou validação das três categorias:

- duplicata exata (SHA-256); ou
- quase duplicata: dHash de 64 bits com distância de Hamming ≤ 3, o mesmo critério do piloto.

Nenhuma duplicata exata foi encontrada entre as 36.000 imagens inventariadas. A triagem marcou 30 imagens de teste por proximidade com o treino oficial e as excluiu. O teste foi triado contra treino e validação experimentais em conjunto, incluindo as três categorias. [Exclusões](../resultados/categorias/exclusoes.csv)

| Categoria | Treino (REAL + FAKE) | Validação | Teste REAL | Teste FAKE |
| --- | ---: | ---: | ---: | ---: |
| Avião | 4.500 + 4.500 | 500 + 500 | 991 | 995 |
| Automóvel | 4.500 + 4.500 | 500 + 500 | 993 | 999 |
| Cervo | 4.500 + 4.500 | 500 + 500 | 992 | 1.000 |
| **Total** | **27.000** | **3.000** | **2.976** | **2.994** |

O [manifesto](../resultados/categorias/manifesto.csv) lista as 35.970 imagens com categoria, divisão, ordem de sorteio, SHA-256 e dHash; o hash dele está em [selecao.json](../resultados/categorias/selecao.json). As imagens continuam em `data/raw/cifake/` e não são copiadas.

### Protocolo

Hiperparâmetros, transformações e as dez configurações (cinco representações, com e sem aumento de dados) foram herdados do MVP. As 48 características de cada imagem e cenário são extraídas pelas mesmas funções. O ajuste usa apenas imagens da divisão de treino e, no regime aumentado, suas seis versões transformadas.

Os dois experimentos compartilham **407 das 420 imagens do MVP**, com os mesmos IDs CIFAKE e hashes. Das 300 imagens iniciais, 211 entram no treino multicategoria, 25 na validação e 57 no teste. Das 120 do teste independente do MVP, 114 entram no teste multicategoria. Duas imagens do MVP foram excluídas pelo dHash e 11 têm sufixos fora da seleção. O reaproveitamento e a origem comum tornam o estudo multicategoria uma extensão do MVP. Dentro desta etapa, os grupos de treino podem compartilhar imagens e usam as mesmas imagens de avaliação quando são comparados na mesma categoria.

| Treino | Imagens de treino | Avaliação |
| --- | ---: | --- |
| `especialista_<categoria>` | 9.000 | validação e teste das três categorias |
| `generalista` | 27.000 | validação e teste das três categorias |
| `generalista_balanceado` | 9.000 (1.500 por classe e categoria) | validação e teste das três categorias |
| `curva_<categoria>_<n>` | 210, 900 e 3.000 | teste da própria categoria |

O generalista balanceado tem o mesmo total de imagens que um especialista, com 3.000 imagens de cada categoria. Isso permite comparar estratégias com o mesmo orçamento de treino, variando também a quantidade de exemplos da categoria avaliada. Os subconjuntos da curva de aprendizado são aninhados. O menor usa 210 imagens, o mesmo tamanho do treino do MVP.

São 50 ajustes principais e 90 ajustes adicionais para curvas de aprendizado. Cada modelo principal é avaliado nos sete cenários da validação e do teste de cada categoria. Os modelos das curvas são avaliados no teste da própria categoria.

A métrica principal continua sendo o **F1 médio nos seis cenários transformados**. Também são registrados F1 original, AUC, acurácia, precisão, recall, especificidade e matriz de confusão.

O bootstrap usa 10.000 reamostragens do teste por categoria, estratificadas por REAL e FAKE e pareadas por imagem entre modelos e cenários. O cálculo das médias combina reamostragens geradas separadamente por categoria. Os intervalos são condicionais aos modelos ajustados e não incorporam a variação entre novos treinos.

As comparações pareadas são:

- generalista menos especialista;
- generalista balanceado menos especialista;
- generalista menos generalista balanceado;
- transferência: especialista de outra categoria menos o especialista da categoria do teste;
- 9.000 menos 210 imagens de treino;
- representações;
- aumento de dados.

O código ajusta os modelos com a divisão de treino e usa a validação para avaliação descritiva. O protocolo executado manteve os hiperparâmetros e a regra de decisão fixos.

### Como executar

Os manifestos, relatórios, tabelas e figuras versionados podem ser consultados diretamente. Na raiz do projeto, confira o SHA-256 do manifesto antes de usar os artefatos congelados.

```powershell
Get-FileHash resultados/categorias/manifesto.csv -Algorithm SHA256
```

O valor esperado está em [selecao.json](../resultados/categorias/selecao.json). O hash é calculado sobre os bytes do CSV, incluindo as quebras de linha CRLF. As características, as predições e os 50 modelos principais foram gravados fora do Git. Para reutilizá-los, obtenha os arquivos da execução original e compare os hashes com os relatórios. Dos 90 ajustes adicionais para curvas de aprendizado, o código guarda o registro no relatório e descarta os classificadores.

O [`.gitattributes`](../.gitattributes) fixa CRLF no checkout para as entradas normalizadas cujo SHA-256 foi registrado sobre CRLF. Os manifestos do MVP e os resultados assinados do controle de cor que já armazenam os bytes finais no Git têm a conversão de texto desativada.

- características e predições em `data/derivados/categorias/`;
- os 50 modelos principais em `models/categorias/`.

Para uma nova execução, use uma cópia de trabalho separada, um ambiente próprio e o CIFAKE v3 em `data/raw/cifake/`, com nomes, bytes e pastas oficiais preservados. Os comandos abaixo escrevem nos caminhos padrão dessa cópia. Comece pela extração se for reutilizar o manifesto versionado.

```powershell
.\.venv\Scripts\python.exe -m categorias.selecao           # regrava manifesto, exclusões e contagens
.\.venv\Scripts\python.exe -m categorias.caracteristicas   # regrava o NPZ e seu relatório
.\.venv\Scripts\python.exe -m categorias.experimento       # ajusta 140 modelos e calcula métricas e bootstrap
.\.venv\Scripts\python.exe -m categorias.figuras           # regrava os cinco PNGs a partir dos CSVs
```

O treino exige que `resultados/categorias/experimento/` esteja ausente nessa cópia, a menos que seja passado `--sobrescrever`. Para gerar somente as figuras, basta manter as tabelas nessa pasta e executar `categorias.figuras` na cópia separada. A reprodução também depende das versões abaixo.

| Dependência | Execução multicategoria | Instruções e dependências do repositório |
| --- | --- | --- |
| Python | 3.11.9 | 3.12 |
| NumPy | 2.4.6 | 2.5.5 |
| SciPy | 1.17.1 | 1.18.1 |
| Pillow | 13.0.0 | 11.3.0 |
| scikit-learn | 1.9.1 | 1.9.1 |
| joblib | 1.6.0 | 1.6.0 |
| Matplotlib | 3.11.2, conforme os PNGs | 3.10.8 |

Os JSONs registram as versões principais, e os PNGs registram o Matplotlib. A lista completa de dependências transitivas e bibliotecas nativas da execução original não está registrada. Use as versões registradas como referência para reproduzir a execução e verifique os hashes antes de reutilizar arquivos. As versões de Pillow e da biblioteca JPEG podem afetar os vetores, e o Matplotlib pode alterar os bytes das figuras. Para carregar os modelos congelados, use o ambiente de origem sempre que disponível. [Persistência de modelos no scikit-learn](https://scikit-learn.org/stable/model_persistence.html)

### Resultados

A tabela mostra o F1 médio nos seis cenários transformados do modelo espacial aumentado. As linhas são o treino e as colunas, a categoria do teste. O híbrido aumentado tem valores próximos nos generalistas e nos especialistas avaliados na própria categoria. Na transferência, há diferenças maiores, como avião → automóvel (0,573 no espacial e 0,676 no híbrido).

| Treino | Teste avião | Teste automóvel | Teste cervo |
| --- | ---: | ---: | ---: |
| Especialista avião | **0,823** | 0,573 | 0,258 |
| Especialista automóvel | 0,375 | **0,865** | 0,083 |
| Especialista cervo | 0,119 | 0,377 | **0,845** |
| Generalista (27.000) | 0,764 | 0,818 | 0,748 |
| Generalista balanceado (9.000) | 0,742 | 0,792 | 0,762 |

Os principais resultados no teste, com ICs de 95%, são:

- **O F1 dos especialistas caiu na transferência entre categorias.** Na média das três categorias (espacial aumentado):
  - na própria categoria, o especialista tem F1 médio transformado de 0,844 [0,836; 0,852];
  - em outra categoria, cai para 0,298 (diferença −0,547 [−0,559; −0,535]);
  - o pior caso é automóvel → cervo, com 0,083.

  No cenário original, os falsos negativos representam cerca de 92% dos erros de transferência dos especialistas espacial e híbrido aumentados. Por exemplo, o especialista de automóvel (híbrido aumentado) no teste de cervo tem recall 0,025 e especificidade 0,980. A AUC original em outra categoria fica entre 0,63 e 0,90 para essas duas representações. Os escores retêm capacidade de ordenação mesmo com F1 baixo sob a regra de decisão fixa. Avião → automóvel tem o maior F1 médio transformado entre as transferências do espacial aumentado.
- **O generalista fica entre os dois extremos.** Em todas as categorias ele perde para o especialista: −4,7 p.p. em automóvel, −5,9 em avião e −9,7 em cervo, com ICs que excluem zero. Na média, a perda é de −6,8 p.p. [−7,6; −5,9].

  Na comparação entre os dois generalistas, o de 27.000 imagens ganha 2,5 p.p. em automóvel e 2,2 em avião e perde 1,3 p.p. em cervo (IC de −2,2 a −0,5 p.p.).
- **As diferenças entre espacial e híbridos aumentados foram pequenas nas comparações realizadas.** As 18 comparações de F1 médio transformado entre as três representações, nos especialistas da própria categoria e no generalista, variam de −0,006 a +0,008. Em 16 delas o IC de 95% inclui zero. Nas duas restantes, os híbridos generalistas superam numericamente o espacial generalista em automóvel por +0,0014 e +0,0017. Os ICs são exploratórios e sem ajuste para múltiplas comparações. O estudo não aplicou um teste de equivalência nem definiu uma margem de equivalência.

  As características espectrais somam de 1% a 8% da importância dos modelos híbridos ampliados aumentados (de 5% a 34% nos sem aumento). As mais importantes são estatísticas de cor, e a principal muda conforme a categoria: correlação R–B em automóvel, média do vermelho em avião e correlação G–B em cervo. Isso sugere que cada especialista aprende pistas de cor próprias da categoria, o que é compatível com a falha de transferência. Importância por impureza não demonstra causa.
- **Os modelos só espectrais são fracos, mas transferem menos mal.** Os espectrais aumentados têm F1 médio transformado entre 0,39 e 0,66 na própria categoria, e a queda em outra categoria é de −0,23 no espectral ampliado aumentado, contra −0,55 no espacial.
- **O espacial aumentado ganhou F1 entre 210 e 9.000 imagens de treino.** As estimativas abaixo são diferenças pareadas.
  - 3,8 p.p. [2,4; 5,2] em automóvel;
  - 5,0 p.p. [3,7; 6,4] em avião;
  - 4,8 p.p. [3,3; 6,3] em cervo.

  Nas curvas observadas, automóvel e avião têm estimativas próximas entre 900 e 9.000 imagens. Cervo ganha F1 até 3.000 imagens e termina próximo desse valor. Cada tamanho usa um subconjunto fixo e um único ajuste por configuração.
- **O aumento de dados elevou o F1 médio transformado em cinco das seis comparações de especialistas espectrais.** O espectral de três atributos em avião perdeu 8,21 p.p., com IC de −9,72 a −6,67 p.p. O espectral ampliado ganhou entre 20,67 e 34,69 p.p. nas três categorias. No espacial, o ganho foi de 6,0 p.p. em avião. Os intervalos em automóvel e cervo incluem zero. [Diferenças pareadas](../resultados/categorias/experimento/diferencas_pareadas.csv)
- **Validação e teste ficaram próximos na própria categoria.** Nesse recorte, a maior diferença absoluta no F1 do cenário original dos especialistas foi de 0,036.

![Matriz de transferência](../resultados/categorias/experimento/figuras/01_matriz_transferencia.png)

![Especialistas e generalistas](../resultados/categorias/experimento/figuras/02_especialista_generalista.png)

![Queda na transferência entre categorias](../resultados/categorias/experimento/figuras/03_queda_transferencia.png)

![Curva de aprendizado](../resultados/categorias/experimento/figuras/04_curva_aprendizado.png)

![F1 por cenário dos especialistas](../resultados/categorias/experimento/figuras/05_f1_cenarios.png)

As tabelas completas estão em [resultados/categorias/experimento](../resultados/categorias/experimento/):

- `resumo_teste.csv`: F1, ICs e AUC por modelo e categoria;
- `diferencas_pareadas.csv`: 213 comparações;
- `medias_categorias.csv`;
- `matriz_transferencia.csv`;
- `curva_aprendizado.csv`;
- `metricas_teste.csv` e `metricas_validacao.csv`: por cenário;
- `importancias.csv`.

### Limitações do experimento multicategoria

- O CIFAKE usa um único gerador para FAKE, Stable Diffusion 1.4. O recorte mede transferência entre categorias dentro desse dataset.
- A seleção por nome representa categorias de origem ou de geração. A conferência amostral permite divergências entre o rótulo e o conteúdo visível.
- Os hiperparâmetros foram herdados do MVP, e os experimentos compartilham imagens. Replicação em outro dataset exige uma avaliação própria.
- As 213 comparações são exploratórias e não têm correção para múltiplas comparações.
- A triagem dHash cobre teste contra treino e validação. Uma checagem posterior com o mesmo limiar encontrou 21 pares suspeitos entre treino e validação, envolvendo 19 imagens de validação, e um par suspeito dentro do teste. Esses pares podem afetar a independência da validação e das reamostragens no teste. O dHash é uma triagem e pode deixar passar duplicatas perceptuais.
- As transformações avaliadas são as mesmas usadas no aumento de dados.

## Fase 3 · Controle de cor (etapa 8)

A etapa 8.1 extrai 13 características espaciais em escala de cinza para as mesmas imagens e na mesma ordem do manifesto multicategoria. Para cada JPEG, calcula-se o SHA-256 antes da decodificação. Cada um dos sete cenários parte do RGB original. Após o processamento do cenário, a imagem é convertida para luminância em `float64` pela mesma fórmula usada na extração espectral, `Y = 0,299 R + 0,587 G + 0,114 B`.

O vetor contém média e desvio padrão de intensidade, oito proporções do histograma em intervalos fixos de [0, 1], as médias das diferenças absolutas entre vizinhos horizontais e verticais e a variância do Laplaciano com repetição das bordas. A comparação entre 40 atributos RGB e 13 de luminância é exploratória. A mudança de dimensionalidade e de atributos limita a atribuição de diferenças de desempenho à cor.

Na raiz de uma cópia separada, mantenha o manifesto, `selecao.json` e o experimento multicategoria publicado em `resultados/categorias/`, além dos JPEGs CIFAKE v3. Para liberar os destinos fixos da execução completa, mova `resultados/controle_cor/caracteristicas.json` e as pastas `experimento/`, `comparacao/` e `referencia_rgb/` de `resultados/controle_cor/` para um local de preservação. Se houver artefatos locais da fase 3, use uma cópia com `data/derivados/controle_cor/` e `models/controle_cor/` livres. Para reconstruir os cinco modelos RGB, a cópia deve estar sem as predições e os modelos originais da fase 2, que têm prioridade quando presentes.

A opção de amostra extrai duas imagens por categoria, divisão e classe. A execução completa usa todo o manifesto.

```powershell
.\.venv\Scripts\python.exe -m controle_cor.caracteristicas --amostra-por-grupo 2
.\.venv\Scripts\python.exe -m controle_cor.caracteristicas
```

A amostra é gravada em `.cache/controle_cor/amostra/`. A extração completa grava a matriz `X` de dimensão `(35970, 7, 13)` em `data/derivados/controle_cor/caracteristicas.npz`, junto com IDs, classes, categorias, partições, ordens e nomes dos cenários e atributos. O [relatório da etapa 8.1](../resultados/controle_cor/caracteristicas.json) registra versões, hashes, duração e inconsistências. Saídas já existentes são protegidas. Uma divergência de entrada encerra a execução e é registrada no relatório.

### Treinamento e avaliação em cinza

A etapa 8.2 ajusta os três especialistas e os dois generalistas com as mesmas máscaras de treino e hiperparâmetros do experimento multicategoria. Todos usam os sete cenários de cada imagem de treino. A avaliação cobre validação e teste nas três categorias com FAKE como classe positiva e decisão pela maior probabilidade. A métrica principal é a média do F1 nos seis cenários transformados.

```powershell
.\.venv\Scripts\python.exe -m controle_cor.experimento --amostra-por-grupo 2
.\.venv\Scripts\python.exe -m controle_cor.experimento
```

A opção de amostra do treino também lê o NPZ da extração completa e grava saídas em `.cache/controle_cor/experimento_amostra/`. O treino completo grava os cinco modelos em `models/controle_cor/`, as predições em `data/derivados/controle_cor/predicoes.npz` e as tabelas e hashes em [resultados/controle_cor/experimento/](../resultados/controle_cor/experimento/). Cada destino é reservado sem sobrescrever saídas existentes. O [relatório](../resultados/controle_cor/experimento/relatorio.json) registra o hash de cada lista ordenada de IDs de treino, calculado sobre os IDs em UTF-8 separados por LF, sem LF final. As importâncias medem a redução de impureza nos modelos ajustados.

O NPZ mantém as chaves do experimento multicategoria `<treino>__espacial_aumentado__<divisão>__<categoria>__p` e `__classe`, com matrizes de imagens por cenário. O sufixo `__p` contém a probabilidade de FAKE. As linhas seguem os IDs em `<categoria>__<divisão>__image_id`, e as colunas seguem `cenarios`. A chave `<categoria>__<divisão>__y` registra os rótulos reais. Para comparações pareadas, confira os conjuntos de IDs e o alinhamento dos cenários entre os dois NPZs.

### Comparação pareada

A etapa 8.3 prioriza as predições RGB originais e, quando elas estão ausentes, usa os modelos originais ou reconstrói os cinco classificadores espaciais aumentados. A reconstrução extrai apenas os 40 atributos espaciais e usa as mesmas máscaras, hiperparâmetros e versões do treino em cinza. Seus modelos e NPZs ficam em subpastas `referencia_rgb/` de `models/controle_cor/` e `data/derivados/controle_cor/`.

Na execução registrada, estavam ausentes os artefatos RGB originais da etapa 7. Foram ajustados cinco modelos RGB no ambiente usado no ajuste dos cinco modelos em cinza. As métricas e matrizes de confusão coincidiram com as publicadas nas 210 combinações dos cinco regimes. A verificação teve como referência as tabelas publicadas, pois as predições originais por imagem estavam indisponíveis. Cada representação forneceu 313.950 predições pareadas por ID nas divisões de validação e teste. [Reconciliação das métricas RGB](../resultados/controle_cor/comparacao/reconciliacao_rgb.csv)

```powershell
.\.venv\Scripts\python.exe -m controle_cor.comparacao --amostra-por-classe 12
.\.venv\Scripts\python.exe -m controle_cor.comparacao
```

A amostra usa 12 imagens por classe em cada categoria e partição. Suas tabelas e figuras ficam em `.cache/controle_cor/comparacao_amostra/`. Se necessário, o primeiro comando também prepara a referência RGB para as duas execuções. A execução completa alinha os IDs com o manifesto, calcula cinza menos RGB e usa 10.000 reamostragens pareadas de imagens de teste, estratificadas por classe em cada categoria. Os sete cenários de cada imagem são reamostrados juntos. A [síntese](../resultados/controle_cor/comparacao/sintese.md) e o [relatório](../resultados/controle_cor/comparacao/relatorio.json) documentam as comparações principais, as médias entre categorias, as diferenças em relação ao RGB publicado e a procedência dos artefatos. Os intervalos são exploratórios, sem correção para múltiplas comparações, e condicionais aos modelos treinados.

## Fase 4 · Avaliação externa (etapa 10)

### Entradas locais e amostra definitiva

O perfil histórico `smoke` preservou 400 originais GenImage em `data/prepared/smoke/originals/` e seus metadados em `data/prepared/smoke/manifest.csv`. A revisão do espelho Arrow é `3f4b9f921a673be09a93b335ed728cea0c6ecf33`. A etapa 10.1 auditou os arquivos e produziu folhas cegas locais na investigação de cotas semânticas. A decisão posterior da 10.1B foi avaliar o conjunto disponível com balanceamento por classe e partição, sem cotas semânticas. Entraram 278 arquivos de `train` e 78 de `val`, metade REAL e metade FAKE em cada grupo. Todos servem apenas para avaliação. O filtro exige pelo menos 256 pixels nos dois eixos, e o sorteio dos FAKE usa seed 42 por partição. [Histórico GenImage](historico_genimage.md) · [Auditoria e decisão](../avaliacao_externa/README.md) · [Excluídos](../resultados/avaliacao_externa/exclusoes_10_1b.csv)

Use o [manifesto definitivo](../resultados/avaliacao_externa/manifesto.csv), cujo SHA-256 é `07f215769fa3d65f7c2f25c2b2b1c837e9e2fb512dd2d51aeb016dd0bf9f674f`. As imagens externas são lidas nos caminhos relativos à raiz registrados no manifesto. A execução verifica formato, dimensões e SHA-256 de cada original. Cada um dos cinco arquivos `*__espacial_aumentado.joblib` em `models/controle_cor/` tem um par RGB em `models/controle_cor/referencia_rgb/`. Os relatórios da etapa 8 fixam hashes, ordem dos atributos, classes, parâmetros e versões. O ambiente verificado usou Python 3.12.6, NumPy 2.5.5, SciPy 1.18.1, Pillow 11.3.0, codec JPEG 8.0, scikit-learn 1.9.1 e joblib 1.6.0. [Inventário de modelos](../resultados/avaliacao_externa/modelos.csv) · [Relatório de inferência](../resultados/avaliacao_externa/experimento/relatorio.json)

### Condições, análise e saídas

A aplica orientação EXIF, RGB, recorte central quadrado e Lanczos para 32 × 32. B acrescenta JPEG 95 em memória, com `subsampling=0`, `optimize=False` e `progressive=False`. C extrai da imagem inteira orientada e D extrai dos pixels do recorte central, ambas em resolução nativa. As duas condições nativas usam somente o cenário base. A e B usam a base mais os seis cenários históricos, sempre partindo independentemente da respectiva base. A e D usam a mesma caixa geométrica central. A discretização de D na grade original e o suporte do Lanczos de A preservam a região de origem aproximadamente, com diferenças de amostragem nas bordas. Os extratores espaciais usam uma opção explícita para resolução nativa. O padrão de 32 × 32 e as fórmulas e ordem de atributos do treino se mantêm. [Protocolo fixado antes da primeira predição](../avaliacao_externa/protocolo_10_2.md)

As duas matrizes `[356, 16, 40]` e `[356, 16, 13]` ficam em `data/derivados/avaliacao_externa/caracteristicas.npz`, com o eixo de 16 combinações e os IDs registrados. A inferência usa a regra original de argmax com empate em REAL e grava 56.960 predições. A análise produz 480 linhas de métricas e confusões, 60 resumos de robustez, 96 contrastes com IC bootstrap pareado, distribuições de atributos e transições de erros. Os recortes completo, `val` e `train` são reportados separadamente. Os dez modelos são avaliados em todos os recortes, com prioridade interpretativa aos quatro generalistas e sem análise dos especialistas por categoria externa. [Predições](../resultados/avaliacao_externa/experimento/predicoes.csv) · [Métricas](../resultados/avaliacao_externa/experimento/metricas.csv) · [Análise](../resultados/avaliacao_externa/experimento/analise/) · [Validação](../resultados/avaliacao_externa/experimento/validacao.json)

### Como reproduzir

Os comandos abaixo usam as entradas locais conferidas e um destino novo dentro da área ignorada. A execução reduzida usa um diretório temporário. A execução completa valida manifesto e modelos, extrai os atributos e recalcula as métricas a partir das predições gravadas. O comando de análise usa essas saídas e os resultados históricos do controle de cor. Os NPZs CIFAKE em `data/derivados/controle_cor/` e em sua subpasta `referencia_rgb/` permitem reproduzir a comparação de atributos quando disponíveis e íntegros.

```powershell
.\.venv\Scripts\python.exe -m avaliacao_externa.experimento --smoke
$reproExterna = "data/derivados/avaliacao_externa/reproducao_10_4"
.\.venv\Scripts\python.exe -m avaliacao_externa.experimento --saida "$reproExterna/resultados" --derivados "$reproExterna/matrizes"
.\.venv\Scripts\python.exe -m avaliacao_externa.comparacao --origem "$reproExterna/resultados"
```

Sem argumentos de destino, os relatórios, CSVs e seis figuras são gravados em `resultados/avaliacao_externa/experimento/`, com a etapa estatística em `analise/`. Os comandos de inferência e análise recusam destinos existentes. Leia os resultados já produzidos diretamente nos arquivos. A reconstrução da auditoria 10.1 e da seleção 10.1B é independente da reprodução da inferência sobre o manifesto consolidado. [Entradas e comandos por etapa](../avaliacao_externa/README.md)

### Contagens e limites de interpretação

O MVP registra dez configurações ajustadas. A fase multicategoria registra 50 ajustes principais e 90 ajustes adicionais para curvas de aprendizado. O controle de cor registra cinco ajustes em cinza e cinco reconstruções RGB. A avaliação externa reutiliza esses dez últimos artefatos e acrescenta zero ajustes. No MVP, as 8.400 predições citadas referem-se ao teste independente. As 313.950 por representação do controle de cor cobrem validação e teste. As 56.960 externas cobrem apenas o experimento final com as 356 imagens, sem incluir as 640 predições da execução reduzida.

O recorte GenImage resulta de streaming histórico com probabilidades desiguais de inclusão, amostra pequena e conteúdo sem controle semântico entre classes. Os REAL são JPEGs de dimensões variáveis e os FAKE são PNGs de 512 × 512 do mesmo gerador usado no CIFAKE. A recompressão em B preserva a influência de artefatos históricos. A ausência de coincidências por SHA-256 ou pares suspeitos por dHash limita a sobreposição detectada, sem garantir independência absoluta. As comparações entre datasets são descritivas e não pareadas. O CIFAKE dá pesos iguais às categorias, e o GenImage agrega as imagens de cada recorte. Os intervalos são condicionais à amostra e aos modelos e exploratórios, sem correção para múltiplas comparações. Os modelos foram treinados exclusivamente em 32 × 32 e as condições nativas avaliam transferência de escala sem ajuste específico. Outros geradores permanecem fora da avaliação. [Discussão integrada](sintese_final.md#discussão-integrada)

## Instalação e dependências

Na raiz do projeto, com Python 3.12 e PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para repetir a priorização com a ResNet-20, instale também `requirements-semantic.txt` com `.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt`. Código e pesos adicionais da revisão `786c16252c0fc58ee9adac063f8337cc4a7a497a` devem estar nos caminhos previstos em `preparacao_dados/selecao_semantica.py`. A implementação verifica seus hashes. O arquivo de pesos `cifar10_resnet20-4118986f.pt` e o código do modelo devem ser obtidos do [projeto oficial](https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a).

## Reprodução do MVP

Os manifestos fixam as 420 imagens e suas partições experimentais. Para reproduzir os experimentos, monte as duas amostras a partir desses manifestos e dos JPEGs da versão 3 do CIFAKE. Esse procedimento preserva as partições e dispensa nova seleção semântica. A publicação dos JPEGs no repositório depende de esclarecer a permissão de redistribuição das imagens REAL. [Dados, montagem e licenças](../data/README.md)

Para reconstruir a seleção semântica original, extraia os diretórios oficiais em `data/raw/cifake/`, preservando nomes e bytes. Use os CSVs de revisão e os mapas em `resultados/cifake/` e `resultados/melhorias/teste_independente/`, além do protocolo e das anotações preservadas para a amostra independente. Confira os hashes registrados. A reprodução byte a byte dos modelos pode depender do ambiente e das versões das bibliotecas.

Os comandos de preparação e revisão abaixo pertencem à reconstrução histórica. Para avaliar a amostra montada pelos manifestos, execute diretamente os dois últimos comandos, com os modelos congelados. Faça a reconstrução histórica somente em uma cópia separada e preserve as saídas existentes.

```powershell
# Reconstruir a amostra inicial a partir das anotações existentes
.\.venv\Scripts\python.exe -m preparacao_dados.cifake prepare

# Análise e extração das características iniciais
.\.venv\Scripts\python.exe -m analise_frequencias.explorar
.\.venv\Scripts\python.exe -m extracao_caracteristicas.extrair --saida data/derivados/reproducao_mvp/caracteristicas

# Preparação da amostra independente, seguida de revisão humana
.\.venv\Scripts\python.exe -m preparacao_independente.preparar preparar
.\.venv\Scripts\python.exe -m preparacao_independente.preparar revisar
.\.venv\Scripts\python.exe -m preparacao_independente.preparar status
.\.venv\Scripts\python.exe -m preparacao_independente.finalizar

# Avaliação dos modelos congelados e consolidação
.\.venv\Scripts\python.exe -m melhorias.avaliacao_independente --saida data/derivados/reproducao_mvp/avaliacao
.\.venv\Scripts\python.exe -m analise_resultados.consolidar --saida data/derivados/reproducao_mvp/analise
```

`cifake prepare` depende das anotações históricas e pode gravar no destino e resumo originais; faça backup antes. `analise_frequencias.explorar` sobrescreve `resultados/frequencias/`; a extração aceita `--saida`, mas grava nos arquivos desse destino. A preparação independente recusa candidatos existentes; a revisão altera o CSV de anotações e depende de intervenção humana; a finalização recusa destino existente e exige cotas e verificações de integridade. Avaliação e consolidação recusam pastas de saída existentes e exigem os manifestos, protocolo, modelos e resultados prévios.

Para reconstruir modelos e resultados intermediários, siga os comandos do [MVP no README principal](../README.md#2-reproduzir-as-fases-do-cifake). O treino lê os CSVs da extração em `resultados/caracteristicas/`. Gere esses CSVs com o extrator sem `--saida` na cópia separada antes do treino. Os módulos de treino e robustez podem regravar saídas padrão. A avaliação independente exige os modelos congelados. A consolidação usa esses mesmos modelos e as predições históricas em `resultados/melhorias/teste_independente/avaliacao/`, mesmo quando a avaliação independente é refeita com um destino alternativo.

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
avaliacao_externa/         auditoria, inferência congelada e análise estatística do GenImage
testes/                    testes automatizados
resultados/                resultados e relatórios por etapa
documentacao/              histórico GenImage
data/                      documentação, manifestos e dados locais
```

## Testes automatizados

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s testes -v
```

Na revisão da etapa 7.1, 55 testes passaram. Na consolidação do controle de cor, passaram 76. Na consolidação externa, **83 testes passaram** em Python 3.12.6, com `pip check` e `git diff --check` sem erros. A suíte completa também usa os dois manifestos e os JPEGs preparados do MVP nos caminhos acima. Os testes cobrem processamento, características, partições, integridade, métricas e bootstrap. Alguns ajustam classificadores pequenos em diretórios temporários.

## Limitações do MVP original

O MVP treina com 210 imagens e usa uma validação exploratória de 30. O teste independente do MVP usa outras imagens do mesmo CIFAKE. O recorte cobre automóveis de passeio selecionados por revisão humana, um gerador, resolução de 32 × 32 e JPEG histórico. As variantes de cada imagem são dependentes. Os resultados se referem às transformações testadas e ao domínio do CIFAKE. Falsos positivos podem contestar imagens autênticas e falsos negativos podem aceitar imagens sintéticas como autênticas.

## Trabalhos futuros

- Estender o experimento multicategoria a outras classes do CIFAKE e a outros geradores.
- Investigar Late Fusion, transformações não utilizadas no treinamento e amostras externas maiores com controle de conteúdo, formato e resolução.

## Referências

- Bird e Lotfi. [CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images](https://doi.org/10.1109/ACCESS.2024.3356122).
- Wang et al. [CNN-Generated Images Are Surprisingly Easy to Spot... for Now](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html), CVPR 2020.
- [Código e pesos da ResNet para CIFAR-10](https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a).
