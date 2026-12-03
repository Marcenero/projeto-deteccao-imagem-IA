# Etapas 10.2 e 10.3 · Avaliação externa

Foram avaliadas 356 imagens, com 78 de avaliação oficial e 278 de treino oficial usadas exclusivamente para teste. A e B usam 32 × 32. C usa a imagem inteira e D usa o quadrado central na grade de origem. FAKE é a classe positiva.

## F1 no cenário base

### Amostra completa

| Modelo | Representação | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: |
| especialista automovel | RGB | 0.1973 | 0.1751 | 0.1128 | 0.1122 |
| especialista aviao | RGB | 0.6686 | 0.6726 | 0.3265 | 0.3243 |
| especialista cervo | RGB | 0.6211 | 0.6328 | 0.3957 | 0.3873 |
| generalista | RGB | 0.4058 | 0.4044 | 0.5640 | 0.5673 |
| generalista balanceado | RGB | 0.3806 | 0.3969 | 0.5217 | 0.5169 |
| especialista automovel | cinza | 0.2785 | 0.2723 | 0.2520 | 0.2541 |
| especialista aviao | cinza | 0.3821 | 0.3636 | 0.1202 | 0.1233 |
| especialista cervo | cinza | 0.7256 | 0.7302 | 0.2344 | 0.2319 |
| generalista | cinza | 0.6247 | 0.6087 | 0.3526 | 0.3481 |
| generalista balanceado | cinza | 0.6897 | 0.6925 | 0.3446 | 0.3394 |

### Avaliação oficial

| Modelo | Representação | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: |
| especialista automovel | RGB | 0.1633 | 0.1667 | 0.0000 | 0.0000 |
| especialista aviao | RGB | 0.6750 | 0.6579 | 0.2222 | 0.2188 |
| especialista cervo | RGB | 0.6575 | 0.6667 | 0.4262 | 0.4333 |
| generalista | RGB | 0.4762 | 0.4839 | 0.6133 | 0.6216 |
| generalista balanceado | RGB | 0.3103 | 0.3860 | 0.5075 | 0.5152 |
| especialista automovel | cinza | 0.2857 | 0.2593 | 0.2182 | 0.2264 |
| especialista aviao | cinza | 0.4364 | 0.3774 | 0.0769 | 0.0800 |
| especialista cervo | cinza | 0.7500 | 0.7500 | 0.2295 | 0.2222 |
| generalista | cinza | 0.6512 | 0.6512 | 0.3014 | 0.3014 |
| generalista balanceado | cinza | 0.7021 | 0.6947 | 0.3636 | 0.3500 |

### Treino oficial, avaliado externamente

| Modelo | Representação | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: |
| especialista automovel | RGB | 0.2069 | 0.1775 | 0.1429 | 0.1419 |
| especialista aviao | RGB | 0.6667 | 0.6768 | 0.3550 | 0.3534 |
| especialista cervo | RGB | 0.6115 | 0.6241 | 0.3871 | 0.3750 |
| generalista | RGB | 0.3850 | 0.3810 | 0.5502 | 0.5522 |
| generalista balanceado | RGB | 0.4000 | 0.4000 | 0.5255 | 0.5174 |
| especialista automovel | cinza | 0.2762 | 0.2762 | 0.2618 | 0.2618 |
| especialista aviao | cinza | 0.3665 | 0.3598 | 0.1326 | 0.1356 |
| especialista cervo | cinza | 0.7188 | 0.7246 | 0.2358 | 0.2347 |
| generalista | cinza | 0.6174 | 0.5967 | 0.3682 | 0.3621 |
| generalista balanceado | cinza | 0.6862 | 0.6919 | 0.3387 | 0.3360 |

## Comparações principais e erros

| Generalista | CIFAKE base | D−A | IC 95% | A FP/FN | C FP/FN | D FP/FN |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Completo · RGB | 0.7811 | +0.1615 | [+0.0925, +0.2335] | 42/122 | 69/81 | 67/81 |
| Completo · cinza | 0.8067 | -0.2766 | [-0.3485, -0.2060] | 95/54 | 79/123 | 83/123 |
| Balanceado · RGB | 0.7741 | +0.1363 | [+0.0631, +0.2070] | 39/127 | 60/94 | 63/94 |
| Balanceado · cinza | 0.8247 | -0.3503 | [-0.4191, -0.2823] | 107/28 | 91/122 | 96/122 |

D−A compara a escala com a mesma região geométrica, sujeita à amostragem de borda do Lanczos. C−A também muda o enquadramento. D−C compara o enquadramento em escala nativa. As contagens de FP e FN detalham a direção dos erros. As mudanças entre condições podem refletir deslocamento de distribuição, diferenças semânticas e processamento da imagem.

| Generalista | Cinza−RGB A | B | C | D | F1 médio A RGB/cinza | F1 médio B RGB/cinza |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Completo | +0.2189 | +0.2043 | -0.2114 | -0.2192 | 0.3870/0.3590 | 0.3877/0.3620 |
| Balanceado | +0.3091 | +0.2955 | -0.1771 | -0.1775 | 0.4149/0.4217 | 0.4094/0.4213 |

Os intervalos são percentis de 10.000 diferenças pareadas, estratificadas por classe e, na amostra completa, por partição. São condicionais aos modelos e à amostra, sem correção para múltiplas comparações. As médias do CIFAKE ponderam igualmente as categorias. A comparação entre datasets é descritiva e usa a mesma definição de cenário ou média.

## Atributos e limites

| Representação | Atributo | Mediana C−A | Mediana D−A |
| --- | --- | ---: | ---: |
| RGB | corr_rg | +0.00040 | -0.00017 |
| RGB | dif_horizontal_r | -0.03967 | -0.03953 |
| RGB | variancia_laplaciano | -0.04691 | -0.04629 |
| cinza | desvio_intensidade | +0.02461 | +0.02366 |
| cinza | dif_horizontal | -0.03742 | -0.03646 |
| cinza | variancia_laplaciano | -0.04691 | -0.04629 |

Referências de atributos base do CIFAKE verificadas por hash e alinhadas à ordem de treino RGB (27000 registros), cinza (27000 registros).

Os modelos foram ajustados em 32 × 32, e as inferências em C e D medem transferência espacial fora da distribuição de treino. Diferenças locais e Laplaciano podem depender da escala. O conteúdo e a resolução variam, com JPEG histórico em REAL e PNG em FAKE. JPEG 95 aplica uma etapa comum e preserva a influência dos artefatos anteriores. O perfil de streaming tem probabilidades de inclusão desiguais. A amostra e as estimativas são exploratórias. A triagem de sobreposição por hash tem alcance limitado.

[Métricas completas](../metricas.csv) · [Robustez](../robustez.csv) · [Intervalos pareados](bootstrap.csv) · [CIFAKE e GenImage](cifake_genimage.csv) · [Distribuições](distribuicoes_atributos.csv) · [Diferenças de atributos](deltas_atributos.csv) · [Transições de erros](transicoes_erros.csv)
