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

Com a distribuição já extraída sob `data/raw/cifake/` e as pastas `train` e `test` diretamente nesse diretório, rode na raiz do projeto em PowerShell. O script preserva os manifestos e só copia imagens ausentes. Ele para se um original ou uma cópia existente divergir do hash esperado.

```powershell
foreach ($manifesto in @(
    'data/preparados/cifake/manifest.csv',
    'data/preparados/cifake_teste_independente/manifest.csv'
)) {
    $pasta = Split-Path -Parent $manifesto
    foreach ($linha in (Import-Csv -LiteralPath $manifesto)) {
        $origem = Join-Path 'data/raw/cifake' $linha.image_id
        $destino = Join-Path $pasta $linha.local_path
        if ((Get-FileHash -LiteralPath $origem -Algorithm SHA256 -ErrorAction Stop).Hash -ne $linha.sha256) {
            throw "Original com SHA-256 divergente em $origem"
        }
        if (-not (Test-Path -LiteralPath $destino)) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destino) -ErrorAction Stop | Out-Null
            Copy-Item -LiteralPath $origem -Destination $destino -ErrorAction Stop
        }
        if ((Get-FileHash -LiteralPath $destino -Algorithm SHA256 -ErrorAction Stop).Hash -ne $linha.sha256) {
            throw "Cópia com SHA-256 divergente em $destino"
        }
    }
}
```

As fases multicategoria e de controle de cor leem os JPEGs diretamente em `data/raw/cifake/`, pelos caminhos `image_id` do [manifesto multicategoria](../resultados/categorias/manifesto.csv). O [relatório de aquisição](../resultados/cifake/resumo_dataset.json) registra a versão 3 e o SHA-256 do ZIP usado no projeto.

## Licença e atribuição

Jordan J. Bird e Ahmad Lotfi declaram licença MIT para o CIFAKE. O aviso MIT exige que cópias ou porções substanciais sejam acompanhadas do aviso de copyright e de permissão. O arquivo de licença citado pelos autores é de um repositório de código de terceiros e traz o copyright de Baptiste Wicht. [Aviso oficial do CIFAKE](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images#license) · [Licença citada](https://github.com/wichtounet/cifar-10/blob/master/LICENSE)

A página oficial do CIFAR-10 disponibiliza o dataset e informa sua origem no 80 Million Tiny Images, sem declarar uma licença explícita para redistribuir as fotos. A publicação da amostra completa depende de esclarecer a permissão para as imagens REAL. [Página oficial do CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html)

- Bird, J. J. e Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*. IEEE Access. [Artigo](https://doi.org/10.1109/ACCESS.2024.3356122)
- CIFAR-10, de Alex Krizhevsky, Vinod Nair e Geoffrey Hinton. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [Relatório técnico](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf)
