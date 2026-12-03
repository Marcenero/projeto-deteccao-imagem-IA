# Índice de figuras para o relatório e a apresentação

Para uma apresentação curta, use a sequência **1, 2, 4, 5, 6 e 7**. As demais figuras servem para detalhar as comparações e a análise de erros no relatório. Os vínculos apontam para os arquivos produzidos nas etapas experimentais.

## Seleção principal

| Nº | Nome sugerido e arquivo | Fase | O que demonstra e como interpretar | Ressalva |
| --- | --- | --- | --- | --- |
| 1 | [Fluxo do MVP](../resultados/analise_final/figuras/01_fluxo_metodologico.png) | MVP | Identifica treino, validação e teste independente. Use para explicar a separação das amostras. | O diagrama resume a fase 1 e omite o teste inicial de 60 imagens. O teste independente usa o CIFAKE. |
| 2 | [Efeito do aumento de dados sobre a robustez](../resultados/analise_final/figuras/07_aumento.png) | MVP | Mostra a mudança de F1 médio transformado ao adicionar as variantes de treino. Destaque a resposta dos modelos espectrais. | A avaliação usa as transformações conhecidas no treino aumentado. Use os ICs da figura 9 para discutir a incerteza. |
| 3 | [F1 médio das dez configurações](../resultados/analise_final/figuras/06_f1_medio.png) | MVP | Compara os modelos no mesmo teste independente. Mostra a proximidade entre espacial e híbridos aumentados. | Barras próximas são estimativas pontuais. As diferenças pareadas e seus ICs estão na figura 9. |
| 4 | [Transferência multicategoria por regime de treino](../resultados/categorias/experimento/figuras/01_matriz_transferencia.png) | Multicategoria | Compare a diagonal dos especialistas com as células fora da diagonal e com as linhas dos dois generalistas. | Os painéis mostram configurações selecionadas, todas no CIFAKE. A fase compartilha 407 imagens com o MVP. |
| 5 | [Curvas de aprendizado por categoria](../resultados/categorias/experimento/figuras/04_curva_aprendizado.png) | Multicategoria | Mostra as trajetórias entre 210 e 9.000 imagens. Em automóvel e avião, observe os ganhos limitados do espacial aumentado além de 900 imagens. | O eixo de tamanho é logarítmico. Cada ponto usa um subconjunto fixo. As faixas são ICs por ponto e não ICs para diferenças entre pontos. |
| 6 | [Transferência em RGB e cinza](../resultados/controle_cor/comparacao/figuras/01_matrizes_transferencia.png) | Controle de cor | Mostra o F1 médio transformado de cada par treino e teste e a diferença cinza menos RGB. Compare os especialistas fora da diagonal e as perdas dos generalistas em cervo. | O RGB foi reconstruído. A comparação troca 40 atributos RGB por 13 de luminância. |
| 7 | [Diferenças agregadas entre RGB e cinza](../resultados/controle_cor/comparacao/figuras/02_agregados.png) | Controle de cor | Destaca o ganho fora da categoria e as perdas na própria categoria e nos generalistas, com ICs. | As médias dão o mesmo peso aos pares dentro de cada grupo. Os ICs são condicionais e exploratórios. |
| 8 | [Recall e especificidade nos casos extremos](../resultados/controle_cor/comparacao/figuras/05_recall_especificidade.png) | Controle de cor | Mostra o aumento de recall acompanhado de perda de especificidade no especialista de cervo avaliado em avião. Compare com a queda de recall do generalista em cervo. | Os casos foram selecionados pelos extremos observados de F1 médio transformado. São exemplos descritivos. |

## Figuras de apoio

| Nº | Nome sugerido e arquivo | Fase | Leitura sugerida | Ressalva |
| --- | --- | --- | --- | --- |
| 9 | [Diferenças pareadas entre modelos](../resultados/analise_final/figuras/11_diferencas_pareadas.png) | MVP | Leia a escala de diferença de F1 médio para interpretar aumento de dados e abordagens. | Um IC que inclui zero não estabelece equivalência. Uma comparação de ampliação híbrida aparece repetida na tabela histórica. |
| 10 | [Matrizes de confusão do espacial aumentado](../resultados/analise_final/figuras/12_matrizes_espacial_aumentado.png) | MVP | Compare falsos positivos e falsos negativos nos sete cenários, com 60 imagens de cada classe. | Os painéis reutilizam as mesmas imagens de origem. Somar cenários conta a mesma imagem mais de uma vez. |
| 11 | [Queda fora da categoria](../resultados/categorias/experimento/figuras/03_queda_transferencia.png) | Multicategoria | Compara o especialista transferido com o especialista da categoria avaliada, usando ICs pareados. | Os intervalos são exploratórios e condicionais aos modelos. |
| 12 | [Diferenças pareadas nos 15 pares](../resultados/controle_cor/comparacao/figuras/03_intervalos_pareados.png) | Controle de cor | Compare os dois painéis, F1 original e F1 médio transformado. | Os ICs são percentis de bootstrap sem ajuste para múltiplas comparações. |
| 13 | [Diferenças por cenário de transformação](../resultados/controle_cor/comparacao/figuras/04_diferencas_por_cenario.png) | Controle de cor | Identifica quais cenários alteram o sinal ou a magnitude da diferença de F1 entre RGB e cinza. | As linhas agregam diferentes pares modelo e categoria. As versões da mesma imagem são dependentes. |

## Tabelas de origem

- MVP. [F1 por modelo](../resultados/analise_final/tabelas/resumo_independente.csv) · [Diferenças pareadas](../resultados/analise_final/tabelas/diferencas_pareadas_bootstrap.csv) · [Confusões por cenário](../resultados/analise_final/tabelas/metricas_independentes.csv)
- Multicategoria. [Transferência](../resultados/categorias/experimento/matriz_transferencia.csv) · [Curvas](../resultados/categorias/experimento/curva_aprendizado.csv) · [Diferenças pareadas](../resultados/categorias/experimento/diferencas_pareadas.csv)
- Controle de cor. [Agregados](../resultados/controle_cor/comparacao/agregados.csv) · [Comparações pareadas](../resultados/controle_cor/comparacao/comparacoes_pareadas.csv) · [Métricas e confusões por cenário](../resultados/controle_cor/comparacao/metricas_cenario.csv)
