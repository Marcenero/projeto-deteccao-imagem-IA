"""Consolida a amostra exploratória GenImage com a auditoria local da etapa 10.1."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from avaliacao_externa.auditar import (
    LOCAL,
    RESULTADOS,
    SEED,
    comparar,
    gravar_csv,
    inventariar,
    ler_csv,
    ler_json,
    sha256,
    verificar_modelos,
)


COTAS = {"train": 139, "val": 39}
ARQUIVOS = ("manifesto.csv", "exclusoes_10_1b.csv", "resolucoes_10_1b.csv", "consolidacao_10_1b.json")


def conferir_auditoria(auditoria):
    linhas, problemas = inventariar(auditoria["origem"])
    if problemas or len(linhas) != auditoria["total"]:
        raise ValueError(f"Originais divergentes da etapa 10.1: {problemas}")
    ids = {linha["image_id"] for linha in linhas}
    hashes = {linha["sha256"] for linha in linhas}
    if len(ids) != len(linhas) or len(hashes) != len(linhas):
        raise ValueError("Há IDs ou SHA-256 duplicados no acervo.")

    pares, cobertura, erros, referencias = comparar(linhas)
    perceptual = auditoria["comparacao_perceptual"]
    if (erros or pares or cobertura != perceptual["cobertura"]
            or referencias != perceptual["referencias_unicas"]
            or ler_csv(LOCAL / "pares_perceptuais.csv")):
        raise ValueError("A triagem perceptual divergiu da etapa 10.1.")
    if any(l["id_em_manifesto_cifake"] or l["sha256_em_manifesto_cifake"] for l in linhas):
        raise ValueError("Há coincidências de ID ou SHA-256 com os manifestos CIFAKE.")

    anteriores = ler_csv(LOCAL / "inventario.csv")
    atuais = [{campo: str(valor) for campo, valor in linha.items()} for linha in linhas]
    if sorted(anteriores, key=chave_id) != sorted(atuais, key=chave_id):
        raise ValueError("O inventário revalidado divergiu dos registros da etapa 10.1.")
    contagens = Counter(f'{l["particao_oficial"]}/{l["classe"]}' for l in linhas if l["min_256"])
    if contagens != auditoria["elegiveis"]:
        raise ValueError("As contagens elegíveis divergiram da etapa 10.1.")
    return linhas


def chave_id(linha):
    return linha["image_id"]


def campos_de_origem(linha):
    return {
        "image_id": linha["image_id"],
        "caminho_original": linha["image_id"],
        "caminho_local": linha["caminho"],
        "classe": linha["classe"],
        "dataset": linha["dataset"],
        "revisao": linha["versao"],
        "gerador": linha["gerador"],
        "particao_oficial": linha["particao_oficial"],
        "formato": linha["formato"],
        "largura": linha["largura"],
        "altura": linha["altura"],
        "sha256": linha["sha256"],
    }


def selecionar(linhas):
    metodos = {}
    for particao, cota in COTAS.items():
        elegiveis = [l for l in linhas if l["particao_oficial"] == particao and l["min_256"]]
        reais = [l for l in elegiveis if l["classe"] == "REAL"]
        falsas = sorted((l for l in elegiveis if l["classe"] == "FAKE"), key=chave_id)
        if len(reais) != cota or len(falsas) < cota:
            raise ValueError(f"Cota inviável em {particao}: {len(reais)} REAL, {len(falsas)} FAKE.")
        metodos.update((l["image_id"], "todos_real_elegiveis") for l in reais)
        metodos.update((l["image_id"], "sorteio_sem_reposicao_seed_42")
                       for l in Random(SEED).sample(falsas, cota))

    manifesto, exclusoes = [], []
    for linha in sorted(linhas, key=chave_id):
        origem = campos_de_origem(linha)
        metodo = metodos.get(linha["image_id"])
        if metodo:
            categoria = linha["nome_wnid"] if linha["classe"] == "REAL" else ""
            manifesto.append(dict(
                **origem,
                categoria_semantica=categoria,
                wnid=linha["metadado_semantico"] if categoria else "",
                evidencia_categoria="wnid_origem_mapeado_imagenet" if categoria else "",
                metodo_selecao=metodo,
            ))
        else:
            motivo = "resolucao_abaixo_de_256" if not linha["min_256"] else "fora_do_sorteio_fake"
            exclusoes.append(dict(**origem, motivo=motivo))
    return manifesto, exclusoes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=Path, default=RESULTADOS)
    destino = parser.parse_args().destino
    if any((destino / arquivo).exists() for arquivo in ARQUIVOS):
        raise SystemExit("O destino contém arquivos da etapa 10.1B. Informe um destino novo.")

    auditoria = ler_json(RESULTADOS / "inventario.json")
    linhas = conferir_auditoria(auditoria)
    modelos = verificar_modelos()
    if (Counter(m["representacao"] for m in modelos if m["confere"]) != {"RGB": 5, "cinza": 5}
            or len(modelos) != 10
            or [{campo: str(valor) for campo, valor in m.items()} for m in modelos]
            != ler_csv(RESULTADOS / "modelos.csv")):
        raise ValueError("Os dez modelos não coincidem com a auditoria da etapa 10.1.")

    manifesto, exclusoes = selecionar(linhas)
    distribuicao = Counter((l["particao_oficial"], l["classe"], l["formato"],
                            l["largura"], l["altura"]) for l in manifesto)
    contagens = Counter(f'{l["particao_oficial"]}/{l["classe"]}' for l in manifesto)
    destino.mkdir(parents=True, exist_ok=True)
    arquivo_manifesto = destino / ARQUIVOS[0]
    gravar_csv(arquivo_manifesto, manifesto, tuple(manifesto[0]))
    gravar_csv(destino / ARQUIVOS[1], exclusoes, tuple(exclusoes[0]))
    gravar_csv(destino / ARQUIVOS[2], (
        dict(particao=p, classe=c, formato=f, largura=w, altura=h, total=n)
        for (p, c, f, w, h), n in sorted(distribuicao.items())
    ), ("particao", "classe", "formato", "largura", "altura", "total"))

    resumo = dict(
        manifesto=ARQUIVOS[0], manifesto_sha256=sha256(arquivo_manifesto.read_bytes()),
        seed=SEED, total=len(manifesto), particoes_e_classes=contagens,
        total_excluidos=len(exclusoes),
        motivos_exclusao=Counter(l["motivo"] for l in exclusoes),
        categorias_com_wnid=sum(bool(l["wnid"]) for l in manifesto),
        originais_revalidados=len(linhas), modelos_sha256_conferidos=len(modelos),
        duplicatas_exatas=0, coincidencias_cifake_id_ou_sha256=0,
        pares_suspeitos_dhash=0,
        referencias_perceptuais=auditoria["comparacao_perceptual"]["referencias_unicas"],
        correspondencia_etapa_10_1=True,
    )
    with (destino / ARQUIVOS[3]).open("x", encoding="utf-8") as arquivo:
        json.dump(resumo, arquivo, indent=2, ensure_ascii=False)
        arquivo.write("\n")
    print(f"{len(manifesto)} imagens | SHA-256 {resumo['manifesto_sha256']}")


if __name__ == "__main__":
    main()
