"""Verifica as predições dos exemplos do roteiro contra os CSVs históricos."""

from math import isclose

from streamlit.testing.v1 import AppTest

from categorias import ler_csv
from demonstracao import inferencia as demo

ACERTO_MVP = 'test/REAL/0424 (2).jpg'
ERRO_MVP = 'test/REAL/0573 (2).jpg'
ROBUSTEZ = 'test/REAL/0456 (2).jpg'
GENIMAGE = 'stable_diffusion_v_1_4/test/ai/597_sdv4_00039.png'
TOLERANCIA = 1e-12


def exemplo(fonte, identificador):
    registro = next(e for e in demo.listar_exemplos(fonte) if e.identificador == identificador)
    return demo.ler_exemplo(registro), registro.classe


def conferir(predicao, historico, classe, *, externa=False):
    prevista, real, fake = predicao
    if externa:
        esperada, verdadeira = historico['classe_predita'], historico['classe_verdadeira']
    else:
        esperada = demo.CLASSES[int(historico['classe_prevista'])]
        verdadeira = demo.CLASSES[int(historico['classe_verdadeira'])]
    fake_historico = float(historico['probabilidade_fake'])
    if (prevista != esperada or classe != verdadeira
            or not isclose(fake, fake_historico, rel_tol=0, abs_tol=TOLERANCIA)
            or not isclose(real, 1 - fake_historico, rel_tol=0, abs_tol=TOLERANCIA)):
        raise ValueError(f'Predição divergente: {historico}, atual={predicao}')
    return prevista == classe


def basico(fonte):
    caminho = demo.RAIZ / 'resultados/robustez/predicoes.csv'
    historico = {(r['image_id'], r['modelo']): r for r in ler_csv(caminho) if r['cenario'] == 'original'}
    total = 0
    acertos_rgb = []
    for tipo in demo.BASICOS:
        modelo = demo.modelo_basico(tipo)
        for identificador in (ACERTO_MVP, ERRO_MVP):
            dados, classe = exemplo(fonte, identificador)
            base = demo.base_32(dados, demo.original(dados).size)
            _, vetor = demo.atributos_basicos(base, tipo)
            acertou = conferir(demo.prever(modelo, [vetor])[0], historico[identificador, tipo], classe)
            if tipo == 'espacial':
                acertos_rgb.append(acertou)
            total += 1
    if acertos_rgb != [True, False]:
        raise ValueError('O roteiro do MVP deve incluir um acerto e um erro no modelo espacial.')
    return total


def robustez(fonte):
    caminho = demo.INDEPENDENTE / 'avaliacao/predicoes.csv'
    historico = {(r['modelo'], r['cenario']): r for r in ler_csv(caminho) if r['image_id'] == ROBUSTEZ}
    dados, classe = exemplo(fonte, ROBUSTEZ)
    base = demo.base_32(dados, demo.original(dados).size)
    total = 0
    acertos_jpeg = []
    for representacao in ('Original', 'Ampliada'):
        imagens, _, vetores = demo.cenarios_espectrais(base, representacao)
        for aumentado in (False, True):
            chave = 'espectral_aumentado' if aumentado else 'espectral_original'
            if representacao == 'Ampliada':
                chave += '_ampliado'
            modelo = demo.modelo_robustez(representacao, aumentado)
            for cenario, predicao in zip(imagens, demo.prever(modelo, vetores)):
                acertou = conferir(predicao, historico[chave, cenario], classe)
                if representacao == 'Original' and cenario == 'jpeg_30':
                    acertos_jpeg.append(acertou)
                total += 1
    if acertos_jpeg != [False, True]:
        raise ValueError('O roteiro de JPEG 30 deve incluir um erro e um acerto.')
    return total


def externa(fonte):
    historico = {
        (r['representacao'], r['modelo'], r['condicao']): r
        for r in ler_csv(demo.EXTERNA / 'predicoes.csv')
        if r['image_id'] == GENIMAGE and r['cenario'] == 'original'
    }
    dados, classe = exemplo(fonte, GENIMAGE)
    bases = demo.bases_externas(dados)
    total = 0
    acertos_rgb = {}
    for cor in ('RGB', 'cinza'):
        _, vetores = demo.atributos_externos(bases, cor)
        for regime in ('generalista', 'generalista_balanceado'):
            modelo = demo.modelo_externo(cor, regime)
            for condicao, predicao in zip(vetores, demo.prever(modelo, list(vetores.values()))):
                acertou = conferir(predicao, historico[cor, regime, condicao], classe, externa=True)
                if cor == 'RGB' and regime == 'generalista':
                    acertos_rgb[condicao] = acertou
                total += 1
    if not acertos_rgb['A'] or acertos_rgb['D']:
        raise ValueError('O roteiro GenImage deve mostrar um acerto em A e um erro em D.')
    return total


def conferir_interface():
    app = AppTest.from_file(str(demo.RAIZ / 'demonstracao/app.py'), default_timeout=60).run()
    modos = app.radio[0].options
    fontes = list(demo.MANIFESTOS)

    for indice, (identificador, classe, metricas, tabelas) in enumerate((
        (ERRO_MVP, 'FAKE', 1, 1),
        (ROBUSTEZ, 'REAL', 14, 1),
        (GENIMAGE, None, 0, 3),
    )):
        modo, fonte = modos[indice], fontes[indice]
        app.radio[0].set_value(modo).run()
        widget = app.selectbox(key=f'exemplo-{modo}-{fonte}')
        registro = next(e for e in demo.listar_exemplos(fonte) if e.identificador == identificador)
        widget.set_value(registro).run()
        if app.exception or app.error or len(app.metric) != metricas or len(app.dataframe) != tabelas:
            raise ValueError(f'Fluxo da interface divergente em {modo}: {app.error}, {app.exception}')
        if classe and app.metric[0].value != classe:
            raise ValueError(f'Classe exibida divergente em {modo}.')

    for indice, (identificador, nome, mime) in enumerate((
        (ACERTO_MVP, 'cifake.jpg', 'image/jpeg'),
        (GENIMAGE, 'genimage.png', 'image/png'),
    )):
        modo = modos[0 if indice == 0 else 2]
        fonte = fontes[0 if indice == 0 else 2]
        app.radio[0].set_value(modo).run()
        app.radio(key=f'fonte-{modo}').set_value('Upload').run()
        dados, _ = exemplo(fonte, identificador)
        app.file_uploader[0].set_value((nome, dados, mime)).run()
        if app.exception or app.error or not app.dataframe:
            raise ValueError(f'Upload de {nome} falhou: {app.error}, {app.exception}')
    print('Interface Streamlit: três modos e uploads JPEG e PNG verificados.', flush=True)


def main():
    for verificar, fonte in zip((basico, robustez, externa), demo.MANIFESTOS):
        print(f'{fonte}: {verificar(fonte)} predições coincidem com o histórico.', flush=True)
    conferir_interface()


if __name__ == '__main__':
    main()
