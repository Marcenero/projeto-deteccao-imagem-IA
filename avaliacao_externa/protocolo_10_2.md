# Etapas 10.1B, 10.2 e 10.3 · Avaliação externa exploratória

O objetivo é avaliar a transferência dos classificadores congelados do CIFAKE v3 para imagens locais do GenImage SD 1.4 com conteúdos variados e dimensões de origem de pelo menos 256 pixels em cada eixo. Este protocolo estabelece o procedimento antes das predições.

## Amostra consolidada

| Recorte de avaliação | REAL | FAKE | Total |
| --- | ---: | ---: | ---: |
| Amostra completa | 178 | 178 | 356 |
| Avaliação oficial GenImage (`val`) | 39 | 39 | 78 |
| Treino oficial GenImage (`train`) | 139 | 139 | 278 |

O manifesto usa a partição oficial do GenImage. `val` corresponde a `test` no espelho Arrow. `caminho_original` é o identificador de caminho no espelho e `caminho_local` é relativo à raiz do projeto. A revisão do espelho é `3f4b9f921a673be09a93b335ed728cea0c6ecf33`. Todo o GenImage fica reservado à avaliação, incluindo os arquivos cuja partição de origem é `train`. O uso de qualquer imagem do GenImage para treino, ajuste, escolha de hiperparâmetros ou calibração de limiares fica vedado.

A amostra inclui todos os REAL elegíveis. Em cada partição, os FAKE elegíveis foram ordenados pelo identificador original e sorteados sem reposição com uma nova instância de `random.Random(42).sample` por partição em Python 3.12.6. Foram excluídos 21 REAL de `train` e um de `val` por resolução, além de 21 FAKE de `train` e um de `val` por ficarem fora do sorteio. O sorteio usa apenas registros elegíveis e os identificadores da fonte. [Manifesto](../resultados/avaliacao_externa/manifesto.csv) · [Exclusões](../resultados/avaliacao_externa/exclusoes_10_1b.csv) · [Resoluções](../resultados/avaliacao_externa/resolucoes_10_1b.csv)

Os campos de categoria preenchidos registram o rótulo ImageNet sustentado pelo WNID no caminho do REAL de treino. Esses rótulos de origem não passaram por confirmação visual e servem somente à rastreabilidade. Os campos dos REAL de avaliação e dos FAKE ficam vazios. A seleção e os recortes de análise são independentes da categoria. As folhas cegas da 10.1 ficam disponíveis como registro histórico.

Para reproduzir a consolidação a partir da raiz, indique um destino novo.

```powershell
.\.venv\Scripts\python.exe -m avaliacao_externa.consolidar --destino data/preparados/avaliacao_externa/reproducao_10_1b
```

## Condições de pré-processamento

| Condição | Procedimento | Papel |
| --- | --- | --- |
| A | Decodificar com Pillow, aplicar orientação EXIF, converter para RGB de 8 bits e reduzir para 32 × 32 com recorte central proporcional e Lanczos. Usar `preparacao_dados.imagens.preprocess_image(origem, size=(32, 32))`. | Referência principal |
| B | A partir da saída RGB da condição A, codificar uma vez em JPEG em memória e decodificar novamente em RGB. Usar qualidade 95, `subsampling=0` (4:4:4), `optimize=False` e `progressive=False`. O ramo JPEG de `experimentos.transformacoes.transformar(imagem, "jpeg_95")` já aceita esses parâmetros. | Sensibilidade à recompressão padronizada |
| C | Aplicar orientação EXIF e converter para RGB. Extrair diretamente da imagem inteira, nas dimensões orientadas, sem recorte, redimensionamento ou recompressão. | Transferência para resolução nativa e enquadramento inteiro |
| D | Aplicar orientação EXIF e converter para RGB. Extrair diretamente do quadrado central na grade original, sem redimensionamento ou recompressão. | Transferência de escala com região de origem comum a A |

O recorte central do `ImageOps.fit` usa o maior quadrado central, com centralização padrão `(0.5, 0.5)`, e preserva a proporção do conteúdo retido, sem esticar ou adicionar bordas. Lanczos reutiliza o procedimento histórico do GenImage. A condição A entrega o mesmo tamanho e modo de entrada das rotinas CIFAKE e coincide com a padronização da triagem de dHash. A condição B reutiliza a codificação em memória dos cenários JPEG do projeto, inclusive o subsampling e as opções de codificação. A qualidade 95 foi fixada antecipadamente para aplicar uma compressão mais leve que os cenários históricos de qualidade 75 e 30. Os parâmetros ficam fixos durante a avaliação. Registre as versões do Pillow e do codec JPEG na execução.

## Modelos, cenários e apresentação

As condições C e D foram acrescentadas antes da primeira execução da etapa 10.2. A continua como referência. Para A e D, a região geométrica é o quadrado de lado `min(largura, altura)` centrado na imagem orientada. A mantém a caixa contínua do `ImageOps.fit` e sua saída histórica. D conserva os pixels com centro dentro da mesma caixa, incluindo a borda esquerda/superior e excluindo a direita/inferior. Quando a diferença entre os eixos é ímpar, essa regra fixa a escolha do pixel de borda sem interpolação. O suporte do Lanczos em A pode alcançar pixels adjacentes à caixa, e bordas a meio pixel não podem ser reproduzidas por um recorte discreto sem interpolação. A comparação A–D controla o enquadramento geométrico, com essa diferença de amostragem na borda.

1. Confira o SHA-256 do manifesto e dos dez arquivos de modelo antes da execução. Use os cinco modelos em cinza e os cinco RGB reconstruídos que foram verificados na 10.1B. Preserve a ordem dos atributos registrada nos relatórios de treino e a mesma conversão para luminância do controle de cor. A classe positiva é FAKE. Preserve a regra original de argmax, com empate favorecendo REAL. [Hashes do manifesto e auditoria](../resultados/avaliacao_externa/consolidacao_10_1b.json) · [Hashes dos modelos](../resultados/avaliacao_externa/modelos.csv)
2. Priorize os quatro generalistas, com os pares RGB e cinza do generalista completo e do generalista balanceado. Apresente os seis especialistas como análise complementar agregada, sem desdobramentos nem interpretação por categoria.
3. Execute os sete cenários históricos em A e B. Cada cenário parte independentemente da base da condição. Em B, a base inclui JPEG 95 e os cenários JPEG 75/30 acrescentam uma segunda codificação. Execute apenas a base em C e D, pois os parâmetros históricos das transformações têm significado espacial em 32 × 32. Converta para luminância depois da transformação RGB. Registre as dimensões e as caixas de recorte como metadados. Os vetores contêm apenas os 40 atributos RGB ou 13 de luminância nas ordens de treino.
4. Apresente métricas e confusões para a amostra completa, `val` e `train`, usando F1, precisão, recall, especificidade, acurácia e AUC. Calcule média, mínimo e queda de F1 transformado somente em A/B. Os três recortes se sobrepõem, pois o completo reúne os outros dois.
5. Compare B−A, C−A, D−A e D−C na base por generalista e cinza−RGB em cada condição por regime. Compare também B−A e cinza−RGB para F1 médio transformado em A/B. Use 10.000 reamostragens pareadas por imagem de origem, seed 42 e intervalos percentis de 95% calculados sobre as diferenças. Estratifique por classe e partição na amostra completa e por classe em cada partição isolada. Reutilize os mesmos pesos de reamostragem para todas as séries em cada recorte. Os intervalos são exploratórios, condicionais aos modelos e à seleção, sem correção para multiplicidade.
6. Compare descritivamente o F1 dos generalistas com o teste CIFAKE da etapa 8.3, usando base com base e média transformada com média transformada. As estimativas CIFAKE ponderam igualmente as categorias. Descreva as distribuições dos atributos em A, C e D e, se as matrizes CIFAKE estiverem íntegras, apresente como referência as características base da partição de treino multicategoria. As comparações entre datasets são descritivas, sem pareamento.

## Limitações

- A amostra inclui conteúdos variados e a distribuição semântica entre REAL e FAKE não é controlada.
- Todos os REAL têm compressão JPEG histórica e todos os FAKE estão em PNG. A codificação JPEG 95 de B aplica um procedimento comum, mas preserva a influência de artefatos anteriores.
- A aquisição histórica por streaming introduziu probabilidades de inclusão desiguais. O recorte é exploratório e sua cobertura não representa todo o GenImage.
- A transferência entre CIFAKE e GenImage envolve conteúdo, origem das imagens reais, geração, compressão histórica e pré-processamento, além da resolução original.
- Os classificadores foram ajustados exclusivamente com atributos de imagens 32 × 32. C e D extraem atributos diretamente em resolução nativa, fora da distribuição espacial de treino, sem ajuste por escala. Variações de diferenças entre vizinhos e Laplaciano podem refletir a escala. C altera simultaneamente escala e enquadramento frente a A. D permite investigar a mudança de escala na região central sob as ressalvas de borda. Os resultados são condicionais aos modelos congelados e à amostra disponível.
- A verificação dos 400 originais e das 35.983 referências perceptuais dos manifestos CIFAKE encontrou zero coincidências por SHA-256 e zero pares suspeitos por dHash com distância de Hamming de até 3. A checagem não garante independência absoluta, pois recortes, recompressões e outras mudanças podem mascarar relações entre imagens.
