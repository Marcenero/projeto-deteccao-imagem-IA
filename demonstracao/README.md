# Demonstração local dos classificadores

Interface Streamlit para apresentar as predições dos Random Forests existentes em imagens individuais. A interface mostra a classe REAL ou FAKE, os escores de `predict_proba` e, quando há rótulo no manifesto, o acerto ou erro. Os escores não são probabilidades calibradas de autenticidade. Os casos escolhidos para a apresentação são ilustrativos.

## Instalação e execução

Execute na raiz do repositório em PowerShell, com o ambiente `.venv` do projeto. O ambiente histórico usa Python 3.12.6. Em outra máquina, crie `.venv` com essa versão antes de instalar.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\demonstracao\requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run .\demonstracao\app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

Abra `http://127.0.0.1:8501`. Instale as dependências antes da apresentação. Com os artefatos locais legíveis, a interface funciona sem conexão com a internet. Use **Upload** para enviar um JPEG ou PNG de até 20 MB. A interface informa o caminho quando um arquivo está ausente ou sem permissão de leitura. Os exemplos pela interface dependem dos manifestos e dos arquivos de imagem nos caminhos ali informados.

Se a versão anterior da demonstração estiver aberta, encerre o servidor com `Ctrl+C` antes de reinstalar as dependências e iniciá-lo de novo. O Streamlit 1.68.0 corrige a incompatibilidade do middleware GZip do Streamlit 1.58.0 com Starlette 1.10.0, que causava HTTP 500 nas requisições `/media/…` de imagens e gráficos.

## Revisão dos componentes

| Componente | Implementação reutilizada |
| --- | --- |
| Pré-processamento CIFAKE | `preparacao_dados.cifake.preprocess_cifake` decodifica em RGB, aplica orientação EXIF e exige 32 × 32. Nos modos 1 e 2, uploads com outras dimensões passam pelo recorte central e redimensionamento Lanczos de `preparacao_dados.imagens.preprocess_image`. |
| Espacial | `extracao_caracteristicas.espaciais.extrair` fornece 40 atributos RGB. `controle_cor.espaciais.extrair` fornece 13 atributos de luminância. Ambos incluem histogramas, diferenças entre vizinhos e variância do Laplaciano. |
| Espectral | `extracao_caracteristicas.espectrais.extrair` fornece E1, E2 e E3. `melhorias.espectro_ampliado.extrair` acrescenta B2, B3, B4, centroide e entropia. Os dois extratores usam `analise_frequencias.espectro.spectrum`. |
| Transformações | `experimentos.transformacoes.transformar` aplica o cenário original, JPEG 75 e 30, reduções a 24 e 16 px com retorno a 32 px e blur gaussiano com σ 0,5 e 1,0. Cada cenário parte da mesma base. |
| Condições externas | `avaliacao_externa.caracteristicas.preparar_bases` gera A, o recorte central a 32 × 32, B, A com JPEG 95, C, a imagem inteira na resolução nativa, e D, o recorte central na resolução nativa. |
| Ambiente | Python 3.12.6, NumPy 2.5.5, scikit-learn 1.9.1, joblib 1.6.0, SciPy 1.18.1, Pillow 11.3.0, Matplotlib 3.10.8 e codec JPEG 8.0 na avaliação externa. A interface usa Streamlit 1.68.0, validado com Starlette 1.10.0. |

### Manifestos locais

| Seletor | Manifesto | Exemplos encontrados |
| --- | --- | --- |
| CIFAKE · teste do MVP | `data/preparados/cifake/manifest.csv` | 60 imagens de teste entre 300 registros. |
| CIFAKE · teste independente | `data/preparados/cifake_teste_independente/manifest.csv` | 120 imagens de teste. |
| GenImage · avaliação externa | `resultados/avaliacao_externa/manifesto.csv` | 356 imagens da avaliação externa. A interface identifica a partição oficial `train` ou `val`, tal como consta no manifesto. |

Na avaliação externa, os generalistas foram treinados sobre CIFAKE. Os registros GenImage de ambas as partições pertencem à amostra externa do projeto. A interface confere o SHA-256 de cada imagem selecionada no manifesto.

### Modelos

| Modo | Artefatos |
| --- | --- |
| Classificação básica | Os três modelos do MVP em `resultados/treinamento/modelos/`. Espacial RGB (40 atributos), espectral original (3) e híbrido (43). |
| Robustez | Para a representação original, usa o espectral do MVP e `modelo_espectral_aumentado.joblib` da etapa de aumento de dados. Para a representação ampliada, usa `modelo_espectral_ampliado_original.joblib` e `modelo_espectral_ampliado_aumentado.joblib`. Cada par recebe os mesmos vetores de atributos. |
| Avaliação externa | Generalista ou generalista balanceado, em pares RGB e cinza. Os pesos RGB ficam em `models/controle_cor/referencia_rgb/` e os pesos cinza em `models/controle_cor/`. |

O inventário local contém 10 artefatos nas pastas históricas de treinamento e melhorias, incluindo os híbridos ampliados, e 10 artefatos de controle de cor, incluindo os especialistas. A aplicação carrega sob demanda os modelos da tabela. Confere SHA-256 antes da desserialização, versões registradas de inferência, ordem e quantidade de atributos e mapeamento das classes.

### Leitura das visualizações

Os histogramas mostram a frequência relativa de pixels em oito intervalos. A FFT usa a luminância em 32 × 32 e mostra `log(1 + potência)`. Ao inspecionar C ou D, o histograma usa a imagem nativa da condição selecionada e a FFT rotulada usa a condição A. Os generalistas usam atributos espaciais. O painel A/D mostra os valores de variância do Laplaciano e diferenças horizontais e verticais entre vizinhos, com a diferença D − A. A comparação é descritiva.

## Roteiro de quatro minutos

| Tempo | O que mostrar |
| --- | --- |
| 0:00–0:25 | Abra a interface. Explique que ela aplica classificadores treinados anteriormente e mostra escores brutos de `predict_proba`. |
| 0:25–1:30 | Em **Classificação básica**, escolha **Espacial RGB**. Selecione `test/REAL/0424 (2).jpg` e mostre o acerto REAL, as dimensões, o histograma e a FFT. Abra a tabela de atributos. Em seguida, selecione `test/REAL/0573 (2).jpg`, um REAL classificado como FAKE. |
| 1:30–2:35 | Em **Robustez**, use **CIFAKE · teste independente**, representação **Original** e `test/REAL/0456 (2).jpg`. Compare Original e JPEG 30. No JPEG 30, o modelo sem aumento prevê FAKE e o com aumento prevê REAL. Mostre os demais cenários ou troque para a representação ampliada se houver tempo. |
| 2:35–3:45 | Em **Avaliação externa e resolução**, use **Generalista** e procure `597_sdv4_00039.png` no manifesto GenImage. Mostre A e D lado a lado. Para RGB, A prevê FAKE e D prevê REAL para essa imagem rotulada FAKE. Aponte as linhas RGB e cinza, as condições B e C e os valores D − A. |
| 3:45–4:00 | Encerre destacando que a demonstração usa casos individuais e que os resultados experimentais do projeto fornecem a avaliação estatística. |

## Conferência local

```powershell
.\.venv\Scripts\python.exe -m demonstracao.verificar
.\.venv\Scripts\python.exe -m unittest discover -s testes
git diff --check
```

O verificador recalcula as predições do roteiro e compara as classes e os escores com os CSVs históricos com tolerância absoluta de `1e-12`. São 6 verificações no MVP, 28 na robustez e 16 no GenImage. A verificação da interface navega nos três modos e testa um upload JPEG e um PNG com imagens locais.
