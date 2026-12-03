# Dados dos experimentos CIFAKE

A amostra experimental contém 420 JPEGs de 32 × 32 pixels da categoria `automobile`, selecionados da versão 3 do CIFAKE. A classe REAL (0) vem do CIFAR-10 e a classe FAKE (1) foi gerada com Stable Diffusion 1.4. [CIFAKE v3 no Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/versions/3)

| Partição experimental | Partição no CIFAKE | REAL | FAKE | Total |
| --- | --- | ---: | ---: | ---: |
| Treinamento | `train` | 105 | 105 | 210 |
| Validação | `train` | 15 | 15 | 30 |
| Teste inicial | `test` | 30 | 30 | 60 |
| Teste independente | `test` | 60 | 60 | 120 |
| **Total** | | **210** | **210** | **420** |

## Como montar a amostra

Os manifestos registram os arquivos e as partições usadas nos experimentos. As imagens devem ser obtidas da fonte oficial enquanto a permissão para redistribuir as fotos da classe REAL estiver em aberto.

- [Manifesto de treinamento, validação e teste inicial](preparados/cifake/manifest.csv). Os JPEGs ficam em `preparados/cifake/originals/`.
- [Manifesto do teste independente](preparados/cifake_teste_independente/manifest.csv). Os JPEGs ficam em `preparados/cifake_teste_independente/originais/`.

Para reproduzir os experimentos com as partições fixadas, obtenha a versão 3 do CIFAKE. Para cada linha de cada manifesto, localize o JPEG pelo caminho `image_id` dentro da distribuição original e copie seus bytes para `local_path`, relativo ao diretório do manifesto. Confira se o SHA-256 da cópia corresponde à coluna `sha256`. Execute os scripts a partir da raiz do projeto. A montagem por manifesto dispensa as etapas de seleção semântica e revisão humana.

## Licença e atribuição

Jordan J. Bird e Ahmad Lotfi declaram licença MIT para o CIFAKE. O aviso MIT exige que cópias ou porções substanciais sejam acompanhadas do aviso de copyright e de permissão. O arquivo de licença citado pelos autores é de um repositório de código de terceiros e traz o copyright de Baptiste Wicht. [Aviso oficial do CIFAKE](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images#license) · [Licença citada](https://github.com/wichtounet/cifar-10/blob/master/LICENSE)

A página oficial do CIFAR-10 disponibiliza o dataset e informa sua origem no 80 Million Tiny Images, sem declarar uma licença explícita para redistribuir as fotos. A publicação da amostra completa depende de esclarecer a permissão para as imagens REAL. [Página oficial do CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html)

- Bird, J. J. e Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*. IEEE Access. [Artigo](https://doi.org/10.1109/ACCESS.2024.3356122)
- CIFAR-10, de Alex Krizhevsky, Vinod Nair e Geoffrey Hinton. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [Relatório técnico](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf)
