# Etapa 10 · Avaliação externa no GenImage

A avaliação externa está concluída. Dos 400 originais recuperados na etapa 10.1, a etapa 10.1B selecionou 356 imagens, sendo 139 REAL e 139 FAKE de `train` e 39 REAL e 39 FAKE de `val`. As duas partições foram usadas exclusivamente para avaliação. O desenho definitivo dispensou cotas e revisão semânticas. As etapas 10.2 e 10.3 produziram 56.960 predições e 96 contrastes com intervalos pareados. A etapa 10.4 reconferiu as entradas e saídas e consolidou a documentação. [Manifesto](../resultados/avaliacao_externa/manifesto.csv) · [Síntese e resultados](../resultados/avaliacao_externa/experimento/analise/sintese.md)

## Reprodução da avaliação

Para a inferência da etapa 10.2, obtenha os 356 arquivos pelo campo `caminho_original` e coloque seus bytes no `caminho_local` relativo à raiz, sob `data/prepared/smoke/originals/`. Cada arquivo precisa corresponder ao SHA-256, ao formato e às dimensões do manifesto definitivo. Os dez modelos espaciais aumentados são arquivos `*__espacial_aumentado.joblib` em `models/controle_cor/`, com os cinco RGB reconstruídos em `models/controle_cor/referencia_rgb/`. Originais, modelos e NPZs ficam fora do Git. A inferência usa os modelos já ajustados e verifica os hashes registrados. A análise da etapa 10.3 lê as saídas da inferência e os resultados CIFAKE versionados. Os NPZs CIFAKE são necessários para recuperar a comparação de atributos. [Verificação dos modelos](../resultados/avaliacao_externa/modelos.csv) · [Comandos, versões e destinos](../documentacao/metodologia_reproducao.md#fase-4--avaliação-externa-etapa-10)

Na raiz do projeto, use `.\.venv\Scripts\python.exe -m avaliacao_externa.experimento --smoke` para a verificação reduzida em diretórios temporários. Na execução completa, passe `--saida` e `--derivados` com diretórios novos para a inferência e `--origem` com a nova pasta de resultados para `.\.venv\Scripts\python.exe -m avaliacao_externa.comparacao`. Nos destinos padrão, o NPZ externo fica em `data/derivados/avaliacao_externa/caracteristicas.npz`, e os CSVs, relatórios e gráficos ficam em `resultados/avaliacao_externa/experimento/`. [Protocolo](protocolo_10_2.md) · [Relatório de inferência](../resultados/avaliacao_externa/experimento/relatorio.json) · [Relatório estatístico](../resultados/avaliacao_externa/experimento/analise/relatorio.json)

## Histórico da etapa 10.1

A auditoria começou na branch `avaliacao-externa`, com árvore limpa e o commit `5d79f0f` em comum com `main` e a referência local `origin/main`. O MVP, a ampliação multicategoria e o controle de cor estão integrados nesse commit.

A etapa 10.1 investigou cotas por categoria e produziu fichas cegas para uma possível revisão humana. O protocolo definitivo da etapa 10.1B dispensou cotas por categoria e revisão semântica e balanceou REAL e FAKE dentro de cada partição oficial. Para repetir a avaliação, basta recuperar as entradas do manifesto definitivo e seguir o procedimento acima.

## Acervo local

O único conjunto GenImage com imagens encontrado nos locais examinados é `data/prepared/smoke/originals/`. Os 400 arquivos preservam os bytes coletados do espelho Arrow na revisão `3f4b9f921a673be09a93b335ed728cea0c6ecf33`. O manifesto ao lado registra os caminhos na fonte. A pasta `.venv/` contém índices JSON, a tabela de rótulos ImageNet, um mapeamento de caminhos para posições de registros e um cabeçalho Arrow da investigação antiga. Os índices também descrevem arquivos ausentes da amostra local. [Histórico de aquisição](../documentacao/historico_genimage.md) · [Estrutura oficial do GenImage](https://github.com/GenImage-Dataset/GenImage#dataset)

| Partição oficial | Classe e procedência | Arquivos | Formato | Largura × altura originais | ≥ 256 nos dois eixos |
| --- | --- | ---: | --- | --- | ---: |
| `train` | REAL · ImageNet | 160 | JPEG | 141–1.501 × 119–2.254 | 139 |
| `train` | FAKE · Stable Diffusion 1.4 | 160 | PNG | 512 × 512 | 160 |
| `val` | REAL · ImageNet | 40 | JPEG | 164–640 × 250–500 | 39 |
| `val` | FAKE · Stable Diffusion 1.4 | 40 | PNG | 512 × 512 | 40 |

As faixas correspondem aos extremos de cada eixo. A tabela de resoluções registra cada par de dimensões observado. O espelho chama a avaliação oficial `val` de `test`. A validação interna do perfil `smoke` foi retirada de `train`. O filtro de resolução retira 22 REAL. A diferença de formato original e o redimensionamento podem influenciar os resultados por classe. O perfil `smoke` tem cobertura limitada e probabilidades desiguais de inclusão. [Distribuição exata](../resultados/avaliacao_externa/resolucoes.csv) · [Relatório de auditoria](../resultados/avaliacao_externa/inventario.json)

## Triagem semântica histórica

Os 160 REAL do treino trazem 146 WNIDs distintos, que podem ser associados a rótulos ImageNet com a tabela local. Há um `convertible` de 500 × 206, abaixo do mínimo, e um `car_mirror`, cujo rótulo descreve uma peça. Os 40 REAL de avaliação têm nomes `ILSVRC2012_val_…` e categoria vazia. A associação exigiria uma tabela oficial para esses IDs ou revisão visual. Os 200 FAKE têm prefixos sintéticos, com 142 valores distintos em treino e 26 em avaliação. A correspondência desses prefixos com o índice ImageNet carece de validação. Os sufixos usados no CIFAKE v3 pertencem a outra convenção.

Uma triagem visual das miniaturas mostrou poucos possíveis automóveis e aviões. A busca por cervos encontrou animais parecidos com antílopes, sem evidência suficiente para contá-los como cervos. Os rótulos ficaram pendentes de confirmação humana. O roteiro abaixo registra a revisão proposta na etapa 10.1.

1. Abra as oito folhas PNG em `data/preparados/avaliacao_externa/revisao_cega/`. As 378 imagens habilitadas pelo filtro de resolução e pela verificação de integridade foram embaralhadas juntas com seed 42. Cada miniatura mostra um ID opaco.
2. Preencha `anotacoes.csv` com `automovel`, `aviao`, `cervo`, `fora_do_escopo` ou `ambiguo`. Deixe em branco os itens ainda pendentes. Considere o objeto principal e anote incertezas. Componentes isolados, miniaturas de veículos, caminhões, helicópteros e antílopes ficam fora das respectivas categorias. Se a miniatura for insuficiente, peça uma visualização maior pelo ID cego.
3. Depois de concluir as anotações, use `chave_revisao.csv` para ligar a ficha ao inventário. Conte os confirmados por partição, classe e categoria. Se houver cota suficiente, priorize `val` e use sorteio reprodutível dentro de cada grupo. Qualquer uso de treino, mudança no mínimo de resolução ou redução de cota deve ser acordado antes da seleção.

## Sobreposição com os experimentos anteriores

Os 400 originais foram decodificados e comparados com seu manifesto. A auditoria registrou zero divergências de dimensões, formato, caminho de origem, classe ou SHA-256, zero IDs ou hashes duplicados e zero colisões de ID ou SHA-256 com os três manifestos CIFAKE. O ID é específico à convenção de cada dataset. A comparação por SHA-256 só detecta bytes idênticos.

A triagem perceptual usou dHash de 64 bits e distância de Hamming de até 3, como no multicategoria. Cada original externo foi orientado por EXIF, convertido em RGB, recortado ao centro e reduzido com Lanczos para 32 × 32 em memória. A comparação cobriu os pares internos do GenImage e as 35.983 referências únicas dos três manifestos anteriores. Para o multicategoria foram reutilizados os dHashes registrados. Para os dois manifestos do MVP, os dHashes foram recalculados após conferência do SHA-256. A triagem encontrou zero pares suspeitos. Mudanças de recorte, perspectiva ou redimensionamento podem ocultar semelhanças, e o teste cobre somente os registros dos manifestos. [Cobertura por manifesto](../resultados/avaliacao_externa/inventario.json)

## Desenho semântico investigado inicialmente

A avaliação oficial local tinha 39 REAL e 40 FAKE elegíveis, abaixo dos 60 por classe necessários antes mesmo de confirmar categorias. O treino oficial acrescentava 139 REAL e 160 FAKE elegíveis, e a triagem foi insuficiente para sustentar cotas de 20 por categoria e classe. A auditoria deixou o inventário e as fichas locais. As alternativas discutidas na etapa 10.1 foram as seguintes.

- Para preservar as seis cotas e o mínimo de resolução, complemente o acervo com um recorte direcionado do GenImage SD 1.4, preferencialmente de `val`, a partir de uma cópia disponível que tenha procedência e mapeamento verificáveis.
- Se houver interesse em usar somente os dados atuais, revise as folhas e proponha um piloto pela menor cota confirmada. Se alguma combinação ficar vazia, um piloto com menos categorias requer aprovação explícita.
- Se faltarem poucos itens após a revisão, avalie o ganho de incluir `train` como partição registrada separadamente ou flexibilizar a resolução. Retirar o corte de 256 acrescentaria só 22 REAL e recuperaria o `convertible` de 500 × 206. Isso ainda deixaria a avaliação oficial abaixo de 60 por classe.

O desenho inicial previa pixels de 32 × 32 para as duas representações. O protocolo definitivo mantém essa referência em A e B e acrescenta as condições nativas C e D.

## Arquivos da auditoria e da seleção

- `avaliacao_externa/auditar.py` lê as fontes locais e confere a integridade. A execução a partir da raiz usa `.\.venv\Scripts\python.exe -m avaliacao_externa.auditar`. O script recusa destinos já existentes para preservar as anotações.
- `resultados/avaliacao_externa/` contém `inventario.json`, `resolucoes.csv` e `modelos.csv`.
- `data/preparados/avaliacao_externa/` contém `inventario.csv`, `pares_perceptuais.csv`, `chave_revisao.csv`, oito folhas e a ficha de anotações. A regra existente do Git ignora essa pasta e os originais históricos.
- `.\.venv\Scripts\python.exe -m avaliacao_externa.consolidar --destino data/preparados/avaliacao_externa/reproducao_10_1b` reconstrói a seleção em um destino novo, usando o inventário e os originais da auditoria, os índices locais e os manifestos CIFAKE. [Exclusões](../resultados/avaliacao_externa/exclusoes_10_1b.csv) · [Contagens e hash](../resultados/avaliacao_externa/consolidacao_10_1b.json)
