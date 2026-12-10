# Síntese final do projeto

## Contexto e objetivos

O projeto investiga a classificação de fotografias e imagens sintéticas em um cenário controlado. Compressão, redimensionamento e desfoque podem modificar as características que o detector usa. A mudança da categoria visual também pode alterar o desempenho, mesmo quando o gerador e o conjunto de dados continuam os mesmos.

As perguntas de pesquisa foram:

1. Como as representações espacial, espectral e híbrida se comportam sob as transformações avaliadas? Em que condições o aumento de dados melhora o desempenho?
2. Quanto desempenho os especialistas perdem ao mudar de categoria? Como os generalistas e os tamanhos de treino se comparam?
3. Como os resultados mudam ao trocar 40 atributos espaciais RGB por 13 atributos de luminância, sob os mesmos regimes de treino e teste?
4. Como esses modelos congelados se comportam no GenImage ao mudar o dataset e a escala espacial da extração?

## Metodologia das quatro fases

A investigação começou com o GenImage. A amostra exploratória revelou diferenças de formato e resolução entre as classes, e a associação entre índices sintéticos e categorias permaneceu incerta. O protocolo definitivo adotou o CIFAKE v3. As imagens REAL vêm do CIFAR-10 e as FAKE, do Stable Diffusion 1.4. Ambas são JPEGs de 32 × 32 pixels. [Histórico GenImage](historico_genimage.md) · [CIFAKE oficial](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images) · [Dados, montagem e atribuições](../data/README.md)

| Fase | Seleção e partições | Representações e modelos |
| --- | --- | --- |
| MVP original | 420 automóveis selecionados por revisão humana após priorização com ResNet-20. Treino 210, validação 30, teste inicial 60 e teste independente 120, com cotas iguais entre REAL e FAKE. | Cinco representações de 40, 3, 8, 43 e 48 atributos, cobrindo espacial, espectral e híbridas, com e sem aumento. Dez Random Forest. |
| Ampliação multicategoria | 35.970 imagens de automóvel, avião e cervo. Treino 27.000, validação 3.000 e teste 5.970. O treino e a validação são balanceados por categoria e classe. O teste contém 2.976 REAL e 2.994 FAKE. | As mesmas dez configurações em cinco regimes principais e nove subconjuntos das curvas. São 50 ajustes principais e 90 ajustes adicionais para curvas de aprendizado. |
| Controle de cor | Reutilização integral do manifesto, das partições e dos cinco regimes principais da ampliação. | Cinco Random Forest com 13 atributos de luminância e cinco ajustes RGB de 40 atributos para reconstruir a referência. Todos com aumento. |

### Quarta fase · Avaliação externa

Foram recuperados 400 originais da amostra histórica por streaming do GenImage SD 1.4, revisão `3f4b9f921a673be09a93b335ed728cea0c6ecf33` do espelho Arrow. A seleção reteve 356 imagens com pelo menos 256 pixels em ambos os eixos. Ficaram 139 REAL e 139 FAKE de `train`, mais 39 REAL e 39 FAKE de `val`. Ambas as partições foram usadas exclusivamente para avaliação. Entraram todos os REAL elegíveis e os FAKE foram sorteados dentro de cada partição com seed 42. O conteúdo variou sem controle semântico entre as classes. As 178 REAL do ImageNet são JPEGs de 303 a 1.501 pixels de largura e de 265 a 2.254 de altura. As 178 FAKE são PNGs de 512 × 512, produzidas pelo mesmo Stable Diffusion 1.4 do CIFAKE. [Histórico da aquisição](historico_genimage.md) · [Manifesto definitivo](../resultados/avaliacao_externa/manifesto.csv) · [Distribuição por resolução](../resultados/avaliacao_externa/resolucoes_10_1b.csv)

Foram reutilizados os dez modelos espaciais aumentados congelados da fase 3, cinco RGB e cinco em luminância, sem ajuste adicional. As quatro condições aplicaram orientação EXIF e conversão RGB. **A** usa o quadrado central reduzido a 32 × 32 com Lanczos e é a referência. **B** acrescenta JPEG 95 em memória, com 4:4:4 e opções de codificação fixas. **C** extrai os atributos da imagem inteira em resolução nativa. **D** extrai os atributos do quadrado central na grade nativa, preservando seus pixels. A e B têm sete cenários cada, incluindo base, JPEG 75 e 30, resize 32→24→32 e 32→16→32 e blur com sigma 0,5 e 1,0. Cada cenário parte da respectiva base. C e D têm somente o cenário base. A ordem e as fórmulas dos 40 atributos RGB e dos 13 em luminância são as mesmas do treino. [Protocolo externo](../avaliacao_externa/protocolo_10_2.md) · [Dimensões efetivas](../resultados/avaliacao_externa/experimento/dimensoes.csv)

As 16 combinações por imagem produziram 5.696 vetores por representação e 56.960 predições individuais. Foram calculados F1 com FAKE positiva, acurácia, precisão, recall, especificidade, AUC e matrizes de confusão, na amostra completa e em cada partição. Para A e B também foram calculados média, pior F1 e queda em relação à base nos cenários transformados. O bootstrap usou 10.000 reamostragens pareadas por imagem, seed 42 e intervalos percentis de 95% das diferenças. A estratificação foi por classe e partição na amostra completa e por classe dentro de cada partição. [Relatório de inferência](../resultados/avaliacao_externa/experimento/relatorio.json) · [Relatório estatístico](../resultados/avaliacao_externa/experimento/analise/relatorio.json)

### Métricas e protocolo das três fases no CIFAKE

Os cenários foram original, JPEG 75 e 30, resize 32→24→32 e 32→16→32, e blur gaussiano com sigma 0,5 e 1,0. Cada cenário parte da imagem original. Com aumento, entram no treino os sete cenários de cada imagem de origem. As florestas usam os mesmos hiperparâmetros, incluindo 300 árvores, profundidade máxima 6 e seed 42. FAKE é a classe positiva. O resultado principal é a média simples do F1 nos seis cenários transformados. As tabelas também registram o F1 original e o pior F1 transformado, acurácia, precisão, recall, especificidade e contagens de confusão. As fases 2 e 3 também registram AUC.

Os intervalos de 95% usam 10.000 reamostragens percentis, estratificadas por REAL e FAKE e pareadas por imagem de origem, preservando o conjunto de cenários da imagem. No MVP foram usadas as 120 imagens do teste independente. Nas fases 2 e 3, as reamostragens são geradas separadamente por categoria. O controle de cor estima os intervalos diretamente sobre as diferenças cinza menos RGB. Os agrupamentos usam média simples dos pares modelo e categoria. [Protocolo completo e reprodução](metodologia_reproducao.md) · [Configuração](../config.yaml)

### Seleção, sobreposição e triagem

O teste independente do MVP usa outras imagens do CIFAKE, separadas das amostras anteriores do MVP pelas verificações de ID e hash. A fase multicategoria usa uma convenção local de nomes do CIFAKE v3: arquivos sem sufixo para avião, com `(2)` para automóvel e com `(5)` para cervo. A confirmação visual foi amostral. Em FAKE, a categoria representa o conteúdo solicitado na geração e pode divergir da cena visível. A categoria cervo introduz cenas que podem conter ambientes naturais.

As fases 1 e 2 compartilham **407 das 420 imagens do MVP**, por ID e SHA-256. Na fase 2, 211 dessas imagens estão no treino, 25 na validação e 171 no teste, incluindo 114 do teste independente do MVP. O controle de cor reutiliza as mesmas 35.970 imagens da fase 2. A sequência constitui uma extensão do mesmo estudo.

Na seleção multicategoria, a triagem encontrou zero duplicatas exatas entre as 36.000 imagens candidatas. O dHash de 64 bits, com distância de Hamming de até três, excluiu 30 candidatas de teste por proximidade com a partição oficial de treino, que fornece treino e validação experimentais. Uma checagem posterior encontrou **21 pares suspeitos entre treino e validação**, envolvendo 19 imagens de validação, e **um par dentro do teste**. São sinais de proximidade perceptual segundo a triagem, com possível dependência residual.

[Manifestos do MVP](../data/README.md) · [Manifesto multicategoria](../resultados/categorias/manifesto.csv) · [Exclusões](../resultados/categorias/exclusoes.csv)

## Resultados do MVP original

No teste independente, o Data Augmentation elevou o F1 médio transformado do espectral de três atributos de **0,2951 para 0,4572**, ganho de **16,21 p.p.** (IC 95% de 10,64 a 21,73 p.p.). No espectral ampliado, passou de **0,4452 para 0,6464**, ganho de **20,13 p.p.** (12,83 a 27,61). O pior F1 do espectral ampliado subiu de 0,2133 para 0,5882. A ampliação espectral também elevou o F1 médio dentro dos regimes original e aumentado em 15,01 e 18,92 p.p., respectivamente.

| Modelo aumentado | F1 original | F1 médio transformado | Pior F1 transformado |
| --- | ---: | ---: | ---: |
| Espacial, 40 atributos | 0,8760 | 0,8568 | 0,8182 |
| Espectral, 3 atributos | 0,6281 | 0,4572 | 0,3509 |
| Espectral ampliado, 8 atributos | 0,7176 | 0,6464 | 0,5882 |
| Híbrido, 43 atributos | 0,8760 | 0,8557 | 0,8092 |
| Híbrido ampliado, 48 atributos | 0,8548 | 0,8508 | 0,8030 |

Comparados com o espacial aumentado, os híbridos de 43 e 48 atributos tiveram diferenças de **−0,10 p.p.** (−0,68 a +0,38) e **−0,60 p.p.** (−3,74 a +2,81). A vantagem numérica híbrida observada na validação exploratória ficou sem confirmação no teste independente. Intervalos que incluem zero são compatíveis com diferenças nos dois sentidos. A análise não definiu margem nem aplicou teste de equivalência.

As tabelas históricas repetem uma comparação de ampliação híbrida na ablação, no bootstrap e nas divergências por cenário. A síntese considera essa comparação uma única vez.

O espacial aumentado teve oito falsos positivos e sete falsos negativos no cenário original. No espectral sem aumento, o resize para 16 pixels seguido de retorno a 32 produziu 57 falsos negativos em 60 FAKE e oito falsos positivos em 60 REAL. A assimetria ajuda a explicar o F1 de 0,0845 nesse cenário. O impacto de JPEG variou por qualidade e modelo.

[Resumo do teste independente](../resultados/analise_final/tabelas/resumo_independente.csv) · [ICs pareados](../resultados/analise_final/tabelas/diferencas_pareadas_bootstrap.csv) · [Confusões por cenário](../resultados/analise_final/tabelas/metricas_independentes.csv)

## Resultados da ampliação multicategoria

No espacial aumentado, os especialistas passaram de **0,8443** na própria categoria para **0,2975** fora dela, −54,68 p.p. (IC 95% de −55,89 a −53,51 p.p.). O generalista completo (27.000 imagens, **0,7767**) e o balanceado (9.000 imagens, **0,7655**) ficaram entre as duas médias. Contra o especialista da própria categoria, as diferenças agregadas foram −6,76 p.p. (−7,61 a −5,94) e −7,88 p.p. (−8,74 a −7,04), respectivamente.

| Treino espacial aumentado | Teste automóvel | Teste avião | Teste cervo |
| --- | ---: | ---: | ---: |
| Especialista automóvel | 0,8651 | 0,3753 | 0,0829 |
| Especialista avião | 0,5732 | 0,8226 | 0,2584 |
| Especialista cervo | 0,3766 | 0,1187 | 0,8452 |
| Generalista completo | 0,8176 | 0,7640 | 0,7484 |
| Generalista balanceado | 0,7925 | 0,7422 | 0,7617 |

A transferência do especialista em automóvel para cervo foi o pior caso da tabela. No híbrido aumentado desse mesmo par, o cenário original teve **975 falsos negativos** entre 1.000 FAKE e **20 falsos positivos** entre 992 REAL. O recall foi 0,025 e a especificidade 0,9798, embora a AUC fosse 0,7623. Esse contraste mostra a diferença entre ordenar imagens por escore e classificá-las pela regra fixa.

O aumento favoreceu cinco das seis combinações de categoria e representação puramente espectral. Na versão ampliada os ganhos ficaram entre **20,67 e 34,69 p.p.** O espectral de três atributos em avião foi a exceção, com −8,21 p.p. (−9,72 a −6,67). Entre espacial e híbridos aumentados, 16 dos 18 ICs de F1 médio transformado incluíram zero. Os dois restantes favoreceram os híbridos generalistas em automóvel em apenas 0,14 e 0,17 p.p. Em transferência, diferenças maiores foram observadas em pares específicos, como avião → automóvel. O conjunto dos resultados não sustenta uma superioridade híbrida consistente.

[Matriz de transferência](../resultados/categorias/experimento/matriz_transferencia.csv) · [Médias por categoria](../resultados/categorias/experimento/medias_categorias.csv) · [Diferenças pareadas](../resultados/categorias/experimento/diferencas_pareadas.csv) · [Métricas de teste](../resultados/categorias/experimento/metricas_teste.csv)

### Curvas de aprendizado

F1 médio transformado dos especialistas espaciais aumentados em suas próprias categorias.

| Categoria de teste | 210 imagens | 900 imagens | 3.000 imagens | 9.000 imagens | Ganho 210 → 9.000, p.p. [IC 95%] |
| --- | ---: | ---: | ---: | ---: | --- |
| Automóvel | 0,8271 | 0,8790 | 0,8668 | 0,8651 | +3,80 [2,39 a 5,21] |
| Avião | 0,7722 | 0,8195 | 0,8150 | 0,8226 | +5,04 [3,70 a 6,40] |
| Cervo | 0,7975 | 0,8082 | 0,8408 | 0,8452 | +4,77 [3,33 a 6,27] |

Acima de 900 imagens, o espacial aumentado não teve ganho em automóvel, em que o F1 passou de 0,8790 para 0,8651, e teve ganho limitado em avião. Em cervo, o ganho mais visível ocorreu de 900 para 3.000, seguido por +0,44 p.p. entre 3.000 e 9.000. Cada ponto tem um subconjunto aninhado fixo e um ajuste por configuração. Os ICs da tabela comparam os extremos de tamanho e os pontos intermediários descrevem apenas a trajetória observada.

[Curvas completas](../resultados/categorias/experimento/curva_aprendizado.csv) · [Comparações 210 → 9.000](../resultados/categorias/experimento/diferencas_pareadas.csv)

## Resultados do controle de cor

Como os artefatos RGB originais estavam indisponíveis, a referência foi reconstruída com cinco ajustes no mesmo ambiente dos modelos em cinza. A reconstrução reproduziu as métricas e as matrizes de confusão publicadas nas 210 combinações dos cinco regimes. A verificação ocorreu no nível das tabelas, pois as predições RGB originais por imagem estavam indisponíveis. A comparação usou **313.950 predições por representação** em validação e teste. As 15 comparações principais e seus ICs usam o teste.

| Grupo no teste | F1 médio RGB | F1 médio cinza | Cinza − RGB, p.p. [IC 95%] |
| --- | ---: | ---: | --- |
| Especialistas na própria categoria | 0,8443 | 0,7947 | **−4,96** [−5,78 a −4,16] |
| Especialistas em outras categorias | 0,2975 | 0,3863 | **+8,88** [7,89 a 9,86] |
| Generalista completo | 0,7767 | 0,7006 | **−7,61** [−8,66 a −6,53] |
| Generalista balanceado | 0,7655 | 0,7015 | **−6,40** [−7,47 a −5,31] |
| Diferença entre própria e outras nos especialistas | 0,5468 | 0,4084 | **−13,84** [−15,10 a −12,57] |

O maior ganho ocorreu no especialista em cervo avaliado em avião, **+28,82 p.p.** (25,71 a 31,93). O recall de FAKE subiu 24,25 p.p. e a especificidade caiu 13,74 p.p. Nos seis cenários transformados, houve **1.448 falsos negativos a menos** e **817 falsos positivos a mais**. Cinco dos seis pares de transferência ganharam F1. Em quatro desses ganhos, a alta de recall veio acompanhada de menor especificidade.

A maior perda ocorreu no generalista completo em cervo, **−25,56 p.p.** (−27,93 a −23,27), com queda de 28,80 p.p. no recall e 1.728 falsos negativos a mais. Os dois generalistas, avaliados apenas no cenário original, ganharam F1 em média (+2,56 e +5,06 p.p. para completo e balanceado). A média sob transformação caiu. As contagens de erros somam ocorrências por cenário e podem repetir a mesma imagem de origem.

A perda dos generalistas em cinza se concentra em cervo, com −25,56 p.p. no completo e −25,10 p.p. no balanceado (−27,28 a −22,89). Em automóvel, as diferenças foram de −0,73 e +1,09 p.p., com ICs que incluem zero. Em avião houve ganho de +3,47 p.p. (1,94 a 5,05) e +4,83 p.p. (3,12 a 6,66), respectivamente.

O ganho médio de F1 fora da categoria não aparece na AUC, que não depende da regra fixa de decisão. Na média dos seis pares nos cenários transformados, a AUC foi **0,6959 em RGB e 0,6934 em cinza**, enquanto o recall subiu de 0,211 para 0,298 e a especificidade caiu de 0,921 para 0,872. Em três dos seis pares, F1 e AUC mudaram em sentidos opostos. Cervo → automóvel e automóvel → cervo ganharam F1 e perderam AUC, e avião → cervo perdeu F1 e ganhou AUC. Em média, o resultado é compatível com modelos que respondem FAKE com mais frequência, sem melhor separação entre as classes. [AUC por par](../resultados/controle_cor/comparacao/resumo.csv)

[Agregados](../resultados/controle_cor/comparacao/agregados.csv) · [15 comparações e ICs](../resultados/controle_cor/comparacao/comparacoes_pareadas.csv) · [Confusões e métricas](../resultados/controle_cor/comparacao/metricas_cenario.csv) · [Reconciliação RGB](../resultados/controle_cor/comparacao/reconciliacao_rgb.csv) · [Relatório](../resultados/controle_cor/comparacao/relatorio.json)

## Resultados da avaliação externa

O F1 base dos quatro generalistas foi menor em todas as condições externas do que no teste CIFAKE. A comparação é descritiva e sem pareamento entre datasets. O CIFAKE dá peso igual às três categorias, e o GenImage usa uma estimativa conjunta por recorte, sem controle de categorias.

| Generalista | CIFAKE base | GenImage A | B | C | D | D menos A, p.p. [IC 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Completo RGB | 0,7811 | 0,4058 | 0,4044 | 0,5640 | 0,5673 | +16,15 [+9,25 a +23,35] |
| Completo cinza | 0,8067 | 0,6247 | 0,6087 | 0,3526 | 0,3481 | −27,66 [−34,85 a −20,60] |
| Balanceado RGB | 0,7741 | 0,3806 | 0,3969 | 0,5217 | 0,5169 | +13,63 [+6,31 a +20,70] |
| Balanceado cinza | 0,8247 | 0,6897 | 0,6925 | 0,3446 | 0,3394 | −35,03 [−41,91 a −28,23] |

A direção de D menos A se repetiu em `val` e `train` para os quatro generalistas. O F1 do RGB aumentou em C e D, enquanto o de luminância caiu. A mudança de A para D reduziu falsos negativos para RGB, com aumento de falsos positivos. Em luminância, os falsos positivos diminuíram e os falsos negativos aumentaram.

| Generalista | Recall A → D | Especificidade A → D | FP A → D | FN A → D |
| --- | ---: | ---: | ---: | ---: |
| Completo RGB | 31,46% → 54,49% | 76,40% → 62,36% | 42 → 67 | 122 → 81 |
| Completo cinza | 69,66% → 30,90% | 46,63% → 53,37% | 95 → 83 | 54 → 123 |
| Balanceado RGB | 28,65% → 47,19% | 78,09% → 64,61% | 39 → 63 | 127 → 94 |
| Balanceado cinza | 84,27% → 31,46% | 39,89% → 46,07% | 107 → 96 | 28 → 122 |

A AUC mostra um padrão diferente do F1.

| AUC base no GenImage | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Completo RGB | 0,6588 | 0,6572 | 0,6601 | 0,6479 |
| Completo cinza | 0,6366 | 0,6287 | 0,4122 | 0,4068 |
| Balanceado RGB | 0,6545 | 0,6640 | 0,6346 | 0,6194 |
| Balanceado cinza | 0,6740 | 0,6615 | 0,4071 | 0,3894 |

Nos modelos RGB, o ganho de F1 de A para D não veio acompanhado de ganho de AUC, que diminuiu nos dois. Ele reflete respostas FAKE mais frequentes. Nos modelos em cinza, a queda é real. Em C e D, a AUC fica abaixo de 0,5, valor esperado de uma ordenação aleatória, e os escores de FAKE tendem a ser maiores nas imagens reais. Os valores de AUC são estimativas pontuais, sem IC calculado. [Métricas](../resultados/avaliacao_externa/experimento/metricas.csv)

Como referência, responder sempre FAKE nessa amostra balanceada resulta em F1 de **0,667**, com recall 1 e especificidade 0. No cenário base, entre os generalistas, apenas o balanceado em cinza em A e B supera esse valor. Por isso, o F1 externo isolado não indica um detector confiável.

Na base, B menos A variou de −1,60 a +1,63 p.p. e D menos C, de −0,52 a +0,33 p.p. Os oito intervalos incluíram zero. A análise não definiu margem nem aplicou teste de equivalência. As médias transformadas ficaram abaixo do F1 base em seis dos oito pares de generalista e condição. O balanceado RGB obteve média superior à base em A e B. A tabela compara a média sobre os mesmos seis cenários.

| Generalista | CIFAKE transformado | GenImage A transformado | GenImage B transformado |
| --- | ---: | ---: | ---: |
| Completo RGB | 0,7767 | 0,3870 | 0,3877 |
| Completo cinza | 0,7006 | 0,3590 | 0,3620 |
| Balanceado RGB | 0,7655 | 0,4149 | 0,4094 |
| Balanceado cinza | 0,7015 | 0,4217 | 0,4213 |

Na luminância, a mediana da variância do Laplaciano passou de 0,0720 em A para 0,0180 em C e 0,0188 em D. A mediana da diferença horizontal entre vizinhos passou de 0,0711 para 0,0309 e 0,0315, respectivamente. As referências base de 27.000 imagens de treino do CIFAKE foram 0,0367 e 0,0468. Os deslocamentos foram descritos com quartis e diferenças pareadas, sem uso para ajustar os modelos. Os seis especialistas entram como análise complementar agregada, sem interpretação por categoria semântica.

[Todos os modelos e partições](../resultados/avaliacao_externa/experimento/analise/sintese.md) · [Métricas e confusões](../resultados/avaliacao_externa/experimento/metricas.csv) · [Robustez](../resultados/avaliacao_externa/experimento/robustez.csv) · [Bootstrap](../resultados/avaliacao_externa/experimento/analise/bootstrap.csv) · [Distribuições](../resultados/avaliacao_externa/experimento/analise/distribuicoes_atributos.csv) · [Diferenças pareadas de atributos](../resultados/avaliacao_externa/experimento/analise/deltas_atributos.csv) · [Comparação com o CIFAKE](../resultados/avaliacao_externa/experimento/analise/cifake_genimage.csv)

## Discussão integrada

O aumento de dados foi especialmente importante para as características espectrais nas transformações avaliadas. O espacial aumentado e os híbridos aumentados tiveram F1 próximo no teste independente do MVP. A ampliação mostrou que essa proximidade pode variar na transferência, e que aumentar a amostra em uma categoria traz ganhos menores depois dos primeiros pontos das curvas.

O desempenho intermediário dos generalistas RGB mostra um compromisso observável entre ajustar uma única categoria e cobrir as três. A comparação entre generalista completo e balanceado também varia a quantidade de imagens por categoria. Os especialistas em cinza reduziram a diferença entre a própria categoria e as demais, tanto pelo ganho nas transferências quanto pela queda na própria categoria. O F1 médio fora da categoria ainda foi 0,3863, muito abaixo dos 0,7947 na própria categoria. Os dois generalistas em cinza perderam desempenho médio sob as transformações, com a perda concentrada em cervo e ganho em avião.

As matrizes de confusão tornam o custo das mudanças visível. Falsos positivos podem contestar imagens reais. Falsos negativos podem deixar passar imagens sintéticas. Alterações em F1 podem combinar mudanças em sentidos opostos nesses erros. As importâncias por impureza são descritivas e dependem da representação e do conjunto usado para o ajuste.

A avaliação externa estende as questões de robustez, transferência de categoria e representação a outro conjunto de dados e a outra escala espacial. O efeito de trocar RGB por luminância mudou de sinal entre A/B e C/D no cenário base desta amostra. As mudanças nas diferenças entre vizinhos e no Laplaciano são compatíveis com um deslocamento da distribuição dos atributos em relação ao treino. Os dados não identificam um atributo causal para a mudança de desempenho. A diferença entre CIFAKE e GenImage também envolve conteúdo, procedência das imagens reais, compressão histórica, processo de geração e ponderação das categorias. Os resultados em cada escala são específicos aos modelos, ao pré-processamento e à amostra avaliados.

A comparação A–D mantém aproximadamente a mesma região de origem. O Lanczos de A pode usar pixels vizinhos além da borda geométrica do recorte de D. Uma borda a meio pixel é resolvida em D pela posição dos centros dos pixels. Essa diferença de amostragem limita o isolamento da operação de redimensionar. C também altera o enquadramento frente a A.

## Limitações

- As três primeiras fases cobrem três categorias do CIFAKE v3, com JPEGs de 32 × 32 e compressão histórica. As quatro fases experimentais usam Stable Diffusion 1.4 como único gerador sintético avaliado.
- O teste independente do MVP pertence ao mesmo conjunto de dados. O MVP tem treino pequeno e validação exploratória de 30 imagens, reutilizada durante o desenvolvimento. A fase multicategoria sobrepõe 407 imagens do MVP e o controle de cor reutiliza suas partições integralmente.
- Os sufixos têm confirmação visual amostral, e o dHash pode deixar passar duplicatas perceptuais. Os pares suspeitos entre treino e validação e dentro do teste podem introduzir dependência adicional.
- A robustez foi avaliada nas mesmas seis transformações do aumento. Os testes de transformações inéditas e de outros geradores continuam em aberto.
- O bootstrap é condicional aos modelos ajustados e às imagens disponíveis. As comparações são exploratórias e sem correção para múltiplas comparações. Os intervalos não incorporam variação por novos treinos ou novos recortes.
- A troca de 40 atributos RGB por 13 de luminância muda a informação cromática e a dimensionalidade simultaneamente. O desenho não isola o efeito causal da cor. A referência RGB reconstruída reproduziu métricas publicadas e a identidade individual das predições originais permanece sem verificação.
- O streaming histórico do GenImage teve probabilidades desiguais de inclusão. O recorte externo é pequeno, sem controle semântico entre REAL e FAKE e sem representatividade garantida de todo o dataset.
- No GenImage, os REAL têm dimensões variáveis e compressão JPEG anterior, enquanto os FAKE são PNGs de 512 × 512. A recompressão padronizada em B preserva a influência dos artefatos anteriores. As verificações por ID, SHA-256 e dHash limitam a sobreposição detectável, sem garantir independência absoluta.
- A comparação entre datasets é descritiva e não pareada, com pesos iguais às categorias no CIFAKE e agregação conjunta de imagens no GenImage. O treino usou apenas atributos de 32 × 32. A extração nativa é uma avaliação fora da escala de treinamento, sem ajuste específico para essa escala.

## Conclusões e trabalhos futuros

No CIFAKE e sob as transformações testadas, o aumento de dados melhorou substancialmente a robustez dos modelos puramente espectrais, com variação por categoria e representação. Os híbridos não mostraram vantagem consistente sobre o espacial aumentado. O treino multicategoria deu desempenho intermediário no RGB, enquanto a transferência dos especialistas permaneceu limitada. A representação em cinza melhorou várias transferências, com perda média na própria categoria e nos dois generalistas sob transformação.

A avaliação externa acrescentou 356 imagens e 56.960 predições, sem novos ajustes. O desempenho dos generalistas ficou abaixo do CIFAKE em todas as condições externas. Na mesma região central aproximada, passar de 32 × 32 à extração nativa favoreceu o F1 dos generalistas RGB e prejudicou o dos generalistas em luminância nesta amostra.

Trabalhos futuros incluem outros datasets e geradores, transformações inéditas, recortes externos maiores com controle de conteúdo e formato, novas sementes para as curvas e agrupamento de imagens perceptualmente próximas. Um estudo específico de cor pode igualar dimensões ou controlar a seleção de atributos. Outra linha é avaliar Late Fusion sob um protocolo próprio.

## Referências e material de apoio

- Bird, J. J. e Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*. [Artigo](https://doi.org/10.1109/ACCESS.2024.3356122) · [Preprint](https://arxiv.org/abs/2303.14126)
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [Relatório técnico](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf)
- Wang, S.-Y. et al. (2020). *CNN-Generated Images Are Surprisingly Easy to Spot... for Now*. [CVPR](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html)
- O histórico da preparação GenImage inclui o artigo, a fonte e as decisões daquele recorte. [Histórico GenImage](historico_genimage.md)
- A seleção de figuras inclui sugestões de leitura e ressalvas. [Índice de figuras](indice_figuras.md)
