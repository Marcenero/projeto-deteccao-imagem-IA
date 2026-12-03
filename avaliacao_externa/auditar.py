"""Audita o GenImage smoke local e prepara a revisão semântica cega."""

import csv
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageOps

from categorias.selecao import dhash_bytes
from preparacao_dados.imagens import inspect_image, preprocess_image


SMOKE = Path("data/prepared/smoke")
LOCAL = Path("data/preparados/avaliacao_externa")
RESULTADOS = Path("resultados/avaliacao_externa")
REVISAO = LOCAL / "revisao_cega"
SEED = 42
MVP = (
    Path("data/preparados/cifake/manifest.csv"),
    Path("data/preparados/cifake_teste_independente/manifest.csv"),
)
MULTICATEGORIA = Path("resultados/categorias/manifesto.csv")
RELATORIOS = {
    "cinza": Path("resultados/controle_cor/experimento/relatorio.json"),
    "RGB": Path("resultados/controle_cor/referencia_rgb/experimento/relatorio.json"),
}


def ler_csv(caminho):
    with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def gravar_csv(caminho, linhas, campos):
    with caminho.open("x", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas)


def ler_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def sha256(dados):
    return hashlib.sha256(dados).hexdigest()


def verificar_modelos():
    modelos = []
    for cor, relatorio in RELATORIOS.items():
        registrados = ler_json(relatorio)["modelos"]
        for nome, modelo in registrados.items():
            caminho = Path(modelo["arquivo"])
            observado = sha256(caminho.read_bytes()) if caminho.is_file() else None
            modelos.append(dict(
                representacao=cor, modelo=nome, arquivo=caminho.as_posix(),
                relatorio=relatorio.as_posix(), sha256_esperado=modelo["sha256"],
                sha256_observado=observado,
                confere=observado == modelo["sha256"],
            ))
    return modelos


def inventariar(fonte):
    classes = {"0": "REAL", "1": "FAKE"}
    mapa = dict(ler_json(Path(".venv/imagenet-class-index.json")).values())
    linhas = []
    problemas = []
    originais = set((SMOKE / "originals").iterdir())
    referenciados = set()
    for registro in ler_csv(SMOKE / "manifest.csv"):
        caminho = SMOKE / registro["local_path"]
        referenciados.add(caminho)
        try:
            dados = caminho.read_bytes()
            largura, altura, formato = inspect_image(dados)
        except (OSError, ValueError, Image.DecompressionBombError) as erro:
            problemas.append(dict(arquivo=caminho.as_posix(), motivo=str(erro)))
            continue
        digest = sha256(dados)
        classe = classes[registro["class"]]
        pasta = "nature" if classe == "REAL" else "ai"
        estrutura = registro["image_id"].split("/")
        categoria = registro["semantic_category"]
        confere = (
            digest == registro["sha256"] == caminho.stem
            and (largura, altura, formato) == (
                int(registro["original_width"]), int(registro["original_height"]),
                registro["original_format"],
            )
            and len(estrutura) == 4
            and estrutura[:3] == [fonte["subset"], registro["original_split"], pasta]
            and registro["origin"] == ("ImageNet" if classe == "REAL" else fonte["subset"])
        )
        if not confere:
            problemas.append(dict(arquivo=caminho.as_posix(), motivo="Diverge do manifesto"))
        linhas.append(dict(
            image_id=registro["image_id"], caminho=caminho.as_posix(), dataset=fonte["name"],
            versao=fonte["version"], particao_espelho=registro["original_split"],
            particao_oficial=fonte["official_partitions"].get(registro["original_split"],
                                                            registro["original_split"]),
            particao_experimental_smoke=registro["experimental_split"], classe=classe,
            gerador=fonte["subset"] if classe == "FAKE" else "",
            formato=formato, largura=largura, altura=altura, sha256=digest,
            metadado_semantico=categoria, nome_wnid=mapa.get(categoria, ""),
            categoria_confirmada="", revisao_semantica="pendente",
            min_256=min(largura, altura) >= 256, integridade_ok=confere,
        ))
    problemas.extend(dict(arquivo=p.as_posix(), motivo="Arquivo sem linha no manifesto")
                     for p in sorted(originais - referenciados))
    return linhas, problemas


def perceptual_externa(caminho):
    # Usa o recorte Lanczos histórico em 32 x 32 e evita outra compressão.
    dados = BytesIO()
    preprocess_image(caminho, size=(32, 32)).save(dados, format="PNG")
    return dhash_bytes(dados.getvalue())


def comparar(linhas):
    ids, hashes, referencias = set(), set(), {}
    cobertura, erros = {}, []
    for manifesto in (*MVP, MULTICATEGORIA):
        registros = ler_csv(manifesto)
        cobertura[manifesto.as_posix()] = dict(linhas=len(registros), dhash=0)
        for registro in registros:
            identificador, digest = registro["image_id"], registro["sha256"]
            ids.add(identificador)
            hashes.add(digest)
            try:
                if registro.get("dhash"):
                    valor = int(registro["dhash"], 16)
                else:
                    dados = (manifesto.parent / registro["local_path"]).read_bytes()
                    if sha256(dados) != digest:
                        raise ValueError("SHA-256 divergente")
                    valor = dhash_bytes(dados)
            except (OSError, ValueError) as erro:
                erros.append(dict(manifesto=manifesto.as_posix(), image_id=identificador,
                                  motivo=str(erro)))
                continue
            referencias[(identificador, digest)] = valor
            cobertura[manifesto.as_posix()]["dhash"] += 1
    pares = []
    vetores = {}
    for linha in linhas:
        identificador = linha["image_id"]
        linha["id_em_manifesto_cifake"] = identificador in ids
        linha["sha256_em_manifesto_cifake"] = linha["sha256"] in hashes
        if not linha["integridade_ok"]:
            continue
        consulta = perceptual_externa(linha["caminho"])
        for origem, conjunto in (("CIFAKE", referencias), ("GenImage", vetores)):
            for (outro, digest), vetor in conjunto.items():
                distancia = (consulta ^ vetor).bit_count()
                if distancia <= 3:
                    pares.append(dict(image_id=identificador, image_id_referencia=outro,
                                      sha256_referencia=digest, origem_referencia=origem,
                                      distancia_dhash=distancia, revisao=""))
        vetores[(identificador, linha["sha256"])] = consulta
    return pares, cobertura, erros, len(referencias)


def folhas_cegas(candidatos):
    # Como na revisão do CIFAKE, cada folha liga posições a IDs em CSV separado.
    candidatos = sorted(candidatos, key=lambda linha: linha["image_id"])
    Random(SEED).shuffle(candidatos)
    chave, fichas = [], []
    REVISAO.mkdir()
    for inicio in range(0, len(candidatos), 50):
        pagina = candidatos[inicio:inicio + 50]
        nome = f"folha_{inicio // 50 + 1:02d}.png"
        tela = Image.new("RGB", (1300, ((len(pagina) + 9) // 10) * 140), "white")
        desenho = ImageDraw.Draw(tela)
        for i, linha in enumerate(pagina):
            id_cego = f"G{inicio + i + 1:04d}"
            x, y = (i % 10) * 130, (i // 10) * 140
            with Image.open(linha["caminho"]) as original:
                miniatura = ImageOps.exif_transpose(original).convert("RGB")
                miniatura.thumbnail((120, 112), Image.Resampling.LANCZOS)
            tela.paste(miniatura, (x + (130 - miniatura.width) // 2, y))
            desenho.text((x + 5, y + 115), id_cego, fill="black")
            ficha = dict(id_cego=id_cego, folha=nome, posicao=i + 1)
            fichas.append(dict(**ficha, categoria="", observacao=""))
            chave.append(dict(**ficha, image_id=linha["image_id"], caminho=linha["caminho"]))
        tela.save(REVISAO / nome)
    gravar_csv(REVISAO / "anotacoes.csv", fichas,
               ("id_cego", "folha", "posicao", "categoria", "observacao"))
    gravar_csv(LOCAL / "chave_revisao.csv", chave,
               ("id_cego", "folha", "posicao", "image_id", "caminho"))
    return len({ficha["folha"] for ficha in fichas})


def main():
    if any((LOCAL.exists(), RESULTADOS.exists())):
        raise SystemExit("Já há saídas da auditoria. Preserve a revisão antes de executar novamente.")
    fonte = ler_json(Path("resultados/resumo_dataset.json"))["dataset"]
    modelos = verificar_modelos()
    linhas, problemas = inventariar(fonte)
    pares, cobertura, erros, referencias = comparar(linhas)
    hashes = Counter(linha["sha256"] for linha in linhas)
    ids = Counter(linha["image_id"] for linha in linhas)
    candidatos = [
        linha for linha in linhas if linha["integridade_ok"] and linha["min_256"]
        and not linha["sha256_em_manifesto_cifake"] and not linha["id_em_manifesto_cifake"]
        and hashes[linha["sha256"]] == 1 and ids[linha["image_id"]] == 1
    ]
    LOCAL.mkdir(parents=True)
    RESULTADOS.mkdir(parents=True)
    gravar_csv(LOCAL / "inventario.csv", linhas, tuple(linhas[0]))
    gravar_csv(LOCAL / "pares_perceptuais.csv", pares, (
        "image_id", "image_id_referencia", "sha256_referencia", "origem_referencia",
        "distancia_dhash", "revisao"))
    modelos_path = RESULTADOS / "modelos.csv"
    gravar_csv(modelos_path, modelos, tuple(modelos[0]))
    distribuicao = Counter((l["particao_oficial"], l["classe"], l["formato"],
                            l["largura"], l["altura"]) for l in linhas)
    gravar_csv(RESULTADOS / "resolucoes.csv", (
        dict(particao=p, classe=c, formato=f, largura=w, altura=h, total=n)
        for (p, c, f, w, h), n in sorted(distribuicao.items())
    ), ("particao", "classe", "formato", "largura", "altura", "total"))
    particoes = Counter(f'{l["particao_oficial"]}/{l["classe"]}' for l in linhas)
    elegiveis = Counter(f'{l["particao_oficial"]}/{l["classe"]}' for l in candidatos)
    resumo = dict(
        origem=fonte, diretorio=SMOKE.as_posix(), total=len(linhas),
        particoes=particoes, elegiveis=elegiveis, problemas=problemas,
        sha256_duplicados=sum(n > 1 for n in hashes.values()),
        ids_duplicados=sum(n > 1 for n in ids.values()),
        ids_em_manifestos_cifake=sum(l["id_em_manifesto_cifake"] for l in linhas),
        hashes_em_manifestos_cifake=sum(l["sha256_em_manifesto_cifake"] for l in linhas),
        comparacao_perceptual=dict(cobertura=cobertura, referencias_unicas=referencias,
                                   erros=erros,
                                   pares=Counter(p["origem_referencia"] for p in pares)),
        folhas_cegas=folhas_cegas(candidatos), seed_revisao=SEED,
    )
    with (RESULTADOS / "inventario.json").open("x", encoding="utf-8") as arquivo:
        json.dump(resumo, arquivo, indent=2, ensure_ascii=False)
        arquivo.write("\n")


if __name__ == "__main__":
    main()
