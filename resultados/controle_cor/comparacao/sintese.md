# Controle de cor e comparação pareada

Referência RGB usada nesta comparação: `novo_treino_mesmo_ambiente`.

F1 médio nos seis cenários transformados. As diferenças seguem cinza menos RGB.

| Grupo | RGB | Cinza | Diferença | IC 95% |
| --- | ---: | ---: | ---: | --- |
| especialistas_propria_categoria | 0.8443 | 0.7947 | -0.0496 | [-0.0578, -0.0416] |
| especialistas_outra_categoria | 0.2975 | 0.3863 | +0.0888 | [+0.0789, +0.0986] |
| generalista | 0.7767 | 0.7006 | -0.0761 | [-0.0866, -0.0653] |
| generalista_balanceado | 0.7655 | 0.7015 | -0.0640 | [-0.0747, -0.0531] |
| perda_transferencia | 0.5468 | 0.4084 | -0.1384 | [-0.1510, -0.1257] |

A perda de transferência é o F1 médio dos especialistas na própria categoria menos o F1 médio fora dela.

| Caso | Treino | Teste | Δ F1 médio | Δ recall | Δ especificidade | Δ FP | Δ FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Maior ganho | especialista_cervo | aviao | +0.2882 | +0.2425 | -0.1374 | +817 | -1448 |
| Maior perda | generalista | cervo | -0.2556 | -0.2880 | -0.0067 | +40 | +1728 |

Em 5 de 6 transferências entre especialistas o F1 aumentou. Dessas, 4 tiveram recall maior e especificidade menor. FP e FN somam ocorrências por cenário e podem contar a mesma imagem mais de uma vez.

## Limitações

- Comparação exploratória motivada pelos resultados anteriores e sem correção para múltiplas comparações.
- Os ICs são condicionais aos modelos ajustados e às imagens do teste CIFAKE.
- RGB e cinza têm 40 e 13 atributos. A remoção de informação cromática coincide com a mudança de dimensionalidade.
- Cenários da mesma imagem são dependentes e são reamostrados em conjunto.
- A referência RGB foi ajustada novamente no ambiente da etapa 8.2. O RGB publicado foi executado com outras versões de dependências.

Nos resultados publicados de RGB, a maior diferença absoluta de F1 por cenário em relação à referência usada foi 0.000000. A maior diferença em F1 médio transformado no teste foi 0.000000.
