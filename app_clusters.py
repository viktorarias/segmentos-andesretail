"""AndesRetail · Exploración de clústeres y clasificación de clientes nuevos."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from tema import COLORES, TEXTO_SUAVE, aplicar_estilo, encabezado, estilizar, pill

CARPETA = Path(__file__).parent
st.set_page_config(page_title='AndesRetail · Segmentos de clientes', page_icon='🛍️', layout='wide')
aplicar_estilo()


@st.cache_resource
def cargar_modelo():
    return joblib.load(CARPETA / 'modelo_segmentacion.pkl')


@st.cache_data
def cargar_clientes():
    return pd.read_csv(CARPETA / 'clientes_segmentados.csv')


modelo = cargar_modelo()
clientes = cargar_clientes()
PERFILES, VARIABLES = modelo['perfiles'], modelo['variables']
ORDEN = ['Clientes VIP', 'Clientes activos en desarrollo', 'Clientes en riesgo']

ETIQUETAS = {
    'Recencia_Dias': 'Días desde la última compra',
    'Gasto_Total_USD': 'Gasto total (USD)',
    'Articulos_Por_Orden': 'Artículos por orden',
    'Descuento_Promedio_Pct': 'Descuento promedio (%)',
    'Puntaje_Satisfaccion': 'Satisfacción (1 a 5)',
    'Frecuencia_Compras': 'Número de compras',
    'Antiguedad_Meses': 'Antigüedad (meses)',
}
EJES = list(ETIQUETAS)


def miles(x, dec=0):
    return f'{x:,.{dec}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


encabezado('AndesRetail · Segmentación de clientes',
           'Tres tipos de cliente. Una estrategia para cada uno.',
           'Explora cómo se agrupan los 1.196 clientes según su comportamiento de compra, o ingresa los datos de un '
           'cliente nuevo para saber a qué segmento pertenece y qué oferta darle.')

with st.sidebar:
    st.header('Segmentos')
    conteo = clientes['Segmento'].value_counts()
    for seg in ORDEN:
        st.markdown(f"{pill(seg)}<div style='color:{TEXTO_SUAVE};font-size:.85rem;margin:.35rem 0 1rem .2rem'>"
                    f"{miles(conteo.get(seg, 0))} clientes · {miles(conteo.get(seg, 0) / len(clientes) * 100, 0)} %</div>",
                    unsafe_allow_html=True)
    st.divider()
    st.caption('Modelo K-means (k = 3) entrenado con recencia, gasto, artículos por orden, descuento y '
               'satisfacción, estandarizadas con Z-score.')

tab_explorar, tab_clasificar = st.tabs(['Explorar segmentos', 'Clasificar un cliente'])

# ----------------------------------------------------------------- Exploración
with tab_explorar:
    st.write('')
    c1, c2, c3, c4 = st.columns([1, 2, 2, 2])
    vista = c1.radio('Vista', ['2D', '3D'], horizontal=True)
    eje_x = c2.selectbox('Eje X', EJES, index=0, format_func=ETIQUETAS.get)
    eje_y = c3.selectbox('Eje Y', EJES, index=1, format_func=ETIQUETAS.get)
    eje_z = c4.selectbox('Eje Z', EJES, index=4, format_func=ETIQUETAS.get, disabled=vista == '2D')

    comunes = dict(color='Segmento', color_discrete_map=COLORES, category_orders={'Segmento': ORDEN},
                   opacity=0.75, labels=ETIQUETAS, hover_data=['CustomerID', 'Pais', 'Categoria_Favorita', 'Canal_Principal'])
    if vista == '2D':
        fig = px.scatter(clientes, x=eje_x, y=eje_y, **comunes)
        fig.update_traces(marker=dict(size=7, line=dict(width=0)))
    else:
        fig = px.scatter_3d(clientes, x=eje_x, y=eje_y, z=eje_z, **comunes)
        fig.update_traces(marker=dict(size=3, line=dict(width=0)))
    st.plotly_chart(estilizar(fig, 620), width='stretch')

    st.subheader('Cómo es cada segmento')
    st.caption('Promedio de cada variable por segmento.')
    resumen = clientes.groupby('Segmento')[EJES].mean().reindex(ORDEN).round(1).rename(columns=ETIQUETAS)
    resumen.insert(0, 'Clientes', conteo.reindex(ORDEN))
    st.dataframe(resumen, width='stretch')

# --------------------------------------------------------------- Clasificación
with tab_clasificar:
    st.write('')
    st.caption('Ingresa el comportamiento del cliente. Se aplican el mismo escalamiento y el mismo modelo '
               'del entrenamiento para asignarle un segmento.')
    with st.form('cliente_nuevo', border=True):
        a, b = st.columns(2, gap='large')
        recencia = a.number_input('Días desde la última compra', min_value=0, max_value=3720, value=30, step=1)
        gasto = a.number_input('Gasto total acumulado (USD)', min_value=1.0, max_value=10000.0, value=500.0, step=50.0)
        articulos = a.slider('Artículos por orden (promedio)', 1.0, 20.0, 2.5, 0.1)
        descuento = b.slider('Descuento promedio aprovechado (%)', 0.0, 100.0, 12.0, 0.5)
        satisfaccion = b.slider('Satisfacción (1 a 5)', 1.0, 5.0, 4.0, 0.1)
        enviar = st.form_submit_button('Clasificar cliente')

    if enviar:
        nuevo = pd.DataFrame([[recencia, gasto, articulos, descuento, satisfaccion]], columns=VARIABLES)
        cluster = int(modelo['kmeans'].predict(modelo['scaler'].transform(nuevo))[0])
        perfil = PERFILES[cluster]
        seg = perfil['Segmento']

        with st.container(border=True):
            st.markdown(f"<div style='color:{TEXTO_SUAVE};font-size:.85rem;margin-bottom:.4rem'>Segmento asignado</div>"
                        f"<div style='font-size:1.9rem;font-weight:700;letter-spacing:-0.03em;color:{COLORES[seg]}'>{seg}</div>",
                        unsafe_allow_html=True)
            izq, der = st.columns(2, gap='large')
            izq.markdown(f"**Perfil**  \n{perfil['Descripcion']}")
            der.markdown(f"**Oferta comercial recomendada**  \n{perfil['Oferta']}")

        promedio = clientes.loc[clientes['Cluster'] == cluster, VARIABLES].mean()
        comparacion = pd.DataFrame({'Cliente nuevo': nuevo.iloc[0], 'Promedio del segmento': promedio}).round(1)
        st.dataframe(comparacion.rename(index=ETIQUETAS), width='stretch')
