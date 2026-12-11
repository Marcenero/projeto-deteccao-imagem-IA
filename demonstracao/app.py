"""Interface local da demonstração dos classificadores."""

import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from PIL import Image
from sklearn.exceptions import InconsistentVersionWarning

from analise_frequencias.espectro import spectrum
from demonstracao import inferencia as demo
from extracao_caracteristicas.espaciais import cinza, histograma_normalizado, rgb_float

MODOS = ('Classificação básica', 'Robustez', 'Avaliação externa e resolução')
MODELOS = {'espacial': 'Espacial RGB', 'espectral': 'Espectral original', 'hibrido': 'Híbrido'}
CENARIOS = {
    'original': 'Original', 'jpeg_75': 'JPEG 75', 'jpeg_30': 'JPEG 30',
    'resize_75': 'Resize 32 → 24 → 32', 'resize_50': 'Resize 32 → 16 → 32',
    'blur_05': 'Blur gaussiano σ 0,5', 'blur_10': 'Blur gaussiano σ 1,0',
}
CONDICOES = {
    'A': 'A · Recorte central a 32 × 32', 'D': 'D · Recorte central nativo',
    'B': 'B · A com JPEG 95', 'C': 'C · Imagem inteira em resolução nativa',
}
ERROS_LOCAIS = (OSError, ValueError, KeyError, InconsistentVersionWarning, Image.DecompressionBombError)

modelo_basico = st.cache_resource(demo.modelo_basico)
modelo_robustez = st.cache_resource(demo.modelo_robustez)
modelo_externo = st.cache_resource(demo.modelo_externo)


def selecionar_imagem(modo):
    cifake, independente, genimage = demo.MANIFESTOS
    fontes = ((cifake, 'Upload') if modo == MODOS[0]
              else (independente, cifake, 'Upload') if modo == MODOS[1]
              else (genimage, 'Upload'))
    fonte = st.sidebar.radio('Origem da imagem', fontes, key=f'fonte-{modo}')
    if fonte == 'Upload':
        arquivo = st.sidebar.file_uploader('Imagem JPEG ou PNG', type=['jpeg', 'jpg', 'png'], max_upload_size=20)
        if arquivo is None:
            st.info('Carregue uma imagem JPEG ou PNG para começar.')
            st.stop()
        return arquivo.getvalue(), None

    exemplos = demo.listar_exemplos(fonte)
    existentes = {e for e in exemplos if e.caminho.is_file()}
    st.sidebar.caption(f'{len(existentes)} de {len(exemplos)} arquivos encontrados')
    if not existentes:
        st.warning(f'Imagens locais indisponíveis para {fonte}. Confira os caminhos do manifesto ou use Upload.')
        st.stop()
    exemplo = st.sidebar.selectbox(
        'Exemplo do manifesto', exemplos, index=next(i for i, e in enumerate(exemplos) if e in existentes),
        format_func=lambda e: (
            f'{e.identificador} · {e.classe} · {e.particao}'
            + (' · indisponível' if e not in existentes else '')
        ),
        key=f'exemplo-{modo}-{fonte}',
    )
    return demo.ler_exemplo(exemplo), exemplo


def dimensoes(imagem):
    return f'{imagem.width} × {imagem.height}'


def exibir_imagem(imagem, titulo):
    st.image(imagem, caption=f'{titulo} · {dimensoes(imagem)} px', width=240)


def exibir_escores(predicao, classe):
    prevista, real, fake = predicao
    st.metric('Classe prevista', prevista)
    st.write(f'Escore REAL **{real:.4f}** · Escore FAKE **{fake:.4f}**')
    if classe:
        if prevista == classe:
            st.success(f'Correta · classe verdadeira {classe}')
        else:
            st.warning(f'Incorreta · classe verdadeira {classe}')


def tabela_atributos(nomes, vetor):
    st.dataframe([{'Atributo': nome, 'Valor': float(valor)} for nome, valor in zip(nomes, vetor)],
                 hide_index=True)


def graficos(imagem, *, rgb=True, imagem_fft=None):
    pixels = rgb_float(imagem, resolucao_nativa=True)
    fig = Figure(figsize=(8, 3), layout='constrained')
    hist, fft = fig.subplots(1, 2)
    series = [(cinza(pixels), 'Luminância', '#555555')]
    if rgb:
        series = [(pixels[:, :, i], nome, cor) for i, (nome, cor) in enumerate(
            (('R', '#b63445'), ('G', '#24804e'), ('B', '#3462af')))]
    for canal, nome, cor in series:
        hist.stairs(histograma_normalizado(canal), np.linspace(0, 1, 9), label=nome, color=cor)
    hist.set(title='Histograma normalizado', xlabel='Intensidade', ylabel='Fração de pixels')
    hist.legend()
    base_fft = imagem if imagem_fft is None else imagem_fft
    resultado = spectrum(cinza(rgb_float(base_fft)))
    titulo = 'FFT da condição A' if imagem_fft is not None else 'FFT de luminância'
    fft.set_title(titulo)
    fft.set_axis_off()
    if resultado is None:
        fft.text(0.5, 0.5, 'Energia espectral nula', ha='center', va='center', transform=fft.transAxes)
    else:
        mapa = fft.imshow(np.log1p(resultado['power']), cmap='magma', interpolation='nearest')
        fig.colorbar(mapa, ax=fft, label='log(1 + potência)')
    st.pyplot(fig)


def basico(imagem, base, classe):
    tipo = st.sidebar.selectbox('Classificador do MVP', MODELOS, format_func=MODELOS.get)
    nomes, vetor = demo.atributos_basicos(base, tipo)
    col_original, col_base, col_resultado = st.columns(3)
    with col_original:
        exibir_imagem(imagem, 'Original')
    with col_base:
        exibir_imagem(base, 'Processada em RGB')
    with col_resultado:
        exibir_escores(demo.prever(modelo_basico(tipo), [vetor])[0], classe)
    graficos(base)
    with st.expander(f'Atributos do classificador · {len(nomes)}'):
        tabela_atributos(nomes, vetor)


def robustez(imagem, base, classe):
    representacao = st.sidebar.radio('Representação espectral', ('Original', 'Ampliada'))
    selecionados = st.multiselect('Cenários para comparar', CENARIOS, default=list(CENARIOS),
                                  format_func=CENARIOS.get)
    col_original, col_base = st.columns(2)
    with col_original:
        exibir_imagem(imagem, 'Original')
    with col_base:
        exibir_imagem(base, 'Base RGB comum aos sete cenários')
    imagens, nomes, vetores = demo.cenarios_espectrais(base, representacao)
    predicoes = {
        rotulo: dict(zip(imagens, demo.prever(modelo_robustez(representacao, aumentado), vetores)))
        for aumentado, rotulo in ((False, 'Sem aumento'), (True, 'Com aumento'))
    }
    for cenario in CENARIOS:
        if cenario not in selecionados:
            continue
        col_imagem, *col_modelos = st.columns(3)
        with col_imagem:
            exibir_imagem(imagens[cenario], CENARIOS[cenario])
        for coluna, (rotulo, resultados) in zip(col_modelos, predicoes.items()):
            with coluna:
                st.markdown(f'**{rotulo}**')
                exibir_escores(resultados[cenario], classe)
    if selecionados:
        with st.expander(f'Atributos compartilhados · {len(nomes)} por cenário'):
            cenario = st.selectbox('Cenário para inspecionar', selecionados, format_func=CENARIOS.get)
            tabela_atributos(nomes, vetores[list(imagens).index(cenario)])
            graficos(imagens[cenario])


def avaliacao_externa(imagem, dados, classe):
    regime = st.sidebar.selectbox('Par de generalistas congelados', ('generalista', 'generalista_balanceado'),
                                 format_func=lambda r: r.replace('_', ' ').capitalize())
    bases = demo.bases_externas(dados)
    exibir_imagem(imagem, 'Arquivo original')
    for par in (('A', 'D'), ('B', 'C')):
        for condicao, coluna in zip(par, st.columns(2)):
            with coluna:
                exibir_imagem(bases[condicao], CONDICOES[condicao])

    tabela, variacoes, atributos = [], [], {}
    for cor in ('RGB', 'cinza'):
        nomes, vetores = demo.atributos_externos(bases, cor)
        atributos[cor] = nomes, vetores
        predicoes = demo.prever(modelo_externo(cor, regime), [vetores[c] for c in CONDICOES])
        for condicao, (prevista, real, fake) in zip(CONDICOES, predicoes):
            linha = {'Representação': cor, 'Condição experimental': CONDICOES[condicao],
                     'Dimensões (px)': dimensoes(bases[condicao]), 'Atributos': len(nomes),
                     'Classe prevista': prevista, 'Escore REAL': real, 'Escore FAKE': fake}
            if classe:
                linha['Resultado'] = 'Acerto' if classe == prevista else 'Erro'
            tabela.append(linha)
        for i, nome in enumerate(nomes):
            if nome == 'variancia_laplaciano' or nome.startswith('dif_'):
                a, d = float(vetores['A'][i]), float(vetores['D'][i])
                variacoes.append({'Representação': cor, 'Atributo': nome, 'A': a, 'D': d, 'D − A': d - a})
    if classe:
        st.write(f'Classe verdadeira **{classe}**')
    st.dataframe(tabela, hide_index=True)
    st.subheader('Variação dos atributos entre A e D')
    st.caption('Diferenças observadas nesta imagem. A comparação é descritiva.')
    st.dataframe(variacoes, hide_index=True)

    with st.expander('Inspecionar atributos, histograma e FFT'):
        col_cor, col_condicao = st.columns(2)
        cor = col_cor.selectbox('Representação', atributos)
        condicao = col_condicao.selectbox('Condição', CONDICOES, format_func=CONDICOES.get)
        nomes, vetores = atributos[cor]
        tabela_atributos(nomes, vetores[condicao])
        referencia_fft = bases['A'] if condicao in ('C', 'D') else None
        graficos(bases[condicao], rgb=cor == 'RGB', imagem_fft=referencia_fft)


def main():
    st.set_page_config(page_title='Detecção de imagens geradas por IA', layout='wide')
    st.title('Detecção de imagens geradas por IA')
    modo = st.sidebar.radio('Modo de demonstração', MODOS)
    st.header(modo)
    st.caption('Os escores de predict_proba são saídas do Random Forest e não são probabilidades '
               'calibradas de autenticidade. Os exemplos individuais são ilustrativos.')
    try:
        dados, exemplo = selecionar_imagem(modo)
        imagem = demo.original(dados)
        classe = exemplo.classe if exemplo else None
        if modo == MODOS[2]:
            avaliacao_externa(imagem, dados, classe)
        else:
            base = demo.base_32(dados, imagem.size)
            if modo == MODOS[0]:
                basico(imagem, base, classe)
            else:
                robustez(imagem, base, classe)
    except (FileNotFoundError, PermissionError) as erro:
        st.error(f'Arquivo local indisponível para leitura: {erro.filename} · {erro.strerror}')
    except ERROS_LOCAIS as erro:
        st.error(f'Não foi possível executar a demonstração: {erro}')


if __name__ == '__main__':
    main()
