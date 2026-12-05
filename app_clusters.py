"""AndesRetail · Exploración de clústeres y clasificación de clientes nuevos."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

CARPETA = Path(__file__).parent
st.set_page_config(page_title='AndesRetail · Segmentos de clientes', page_icon='🛍️', layout='wide')


@st.cache_resource
def cargar_modelo():
    return joblib.load(CARPETA / 'modelo_segmentacion.pkl')


@st.cache_data
def cargar_clientes():
    return pd.read_csv(CARPETA / 'clientes_segmentados.csv')


modelo = cargar_modelo()
clientes = cargar_clientes()
PERFILES, COLORES, VARIABLES = modelo['perfiles'], modelo['colores'], modelo['variables']

ETIQUETAS = {
    'Recencia_Dias': 'Recencia (días)',
    'Gasto_Total_USD': 'Gasto total (USD)',
    'Articulos_Por_Orden': 'Artículos por orden',
    'Descuento_Promedio_Pct': 'Descuento promedio (%)',
    'Puntaje_Satisfaccion': 'Satisfacción (1 a 5)',
    'Frecuencia_Compras': 'Frecuencia de compras',
    'Antiguedad_Meses': 'Antigüedad (meses)',
}
EJES = list(ETIQUETAS)

st.title('🛍️ AndesRetail · Segmentos de clientes')
st.caption('Segmentación con K-means (k = 3) sobre 1.196 clientes. Variables del modelo: recencia, gasto, '
           'artículos por orden, descuento y satisfacción, estandarizadas con Z-score.')

with st.sidebar:
    st.header('Segmentos')
    conteo = clientes['Segmento'].value_counts()
    for c, p in PERFILES.items():
        st.markdown(f"<span style='color:{COLORES[p['Segmento']]}'>●</span> **{p['Segmento']}**: "
                    f"{conteo.get(p['Segmento'], 0)} clientes", unsafe_allow_html=True)

tab_explorar, tab_clasificar = st.tabs(['📊 Exploración de clústeres', '🧭 Clasificar un cliente nuevo'])

# ----------------------------------------------------------------- Exploración
with tab_explorar:
    c1, c2, c3, c4 = st.columns(4)
    vista = c1.radio('Tipo de gráfico', ['2D', '3D'], horizontal=True)
    eje_x = c2.selectbox('Eje X', EJES, index=0, format_func=ETIQUETAS.get)
    eje_y = c3.selectbox('Eje Y', EJES, index=1, format_func=ETIQUETAS.get)
    eje_z = c4.selectbox('Eje Z', EJES, index=4, format_func=ETIQUETAS.get, disabled=vista == '2D')

    comunes = dict(color='Segmento', color_discrete_map=COLORES, opacity=0.7, labels=ETIQUETAS,
                   hover_data=['CustomerID', 'Pais', 'Categoria_Favorita', 'Canal_Principal'])
    if vista == '2D':
        fig = px.scatter(clientes, x=eje_x, y=eje_y, **comunes)
    else:
        fig = px.scatter_3d(clientes, x=eje_x, y=eje_y, z=eje_z, **comunes)
        fig.update_traces(marker_size=3)
    fig.update_layout(height=600, legend_title_text='Segmento')
    st.plotly_chart(fig, width='stretch')

    st.subheader('Perfil promedio de cada segmento')
    resumen = clientes.groupby('Segmento')[EJES].mean().round(1).rename(columns=ETIQUETAS)
    resumen.insert(0, 'Clientes', conteo)
    st.dataframe(resumen, width='stretch')

# --------------------------------------------------------------- Clasificación
with tab_clasificar:
    st.write('Ingrese los datos de comportamiento del cliente. Se aplican el mismo escalamiento y el mismo '
             'modelo del entrenamiento para asignarle un segmento.')
    with st.form('cliente_nuevo'):
        a, b = st.columns(2)
        recencia = a.number_input('Recencia: días desde la última compra', min_value=0, max_value=3720, value=30, step=1)
        gasto = a.number_input('Gasto total acumulado (USD)', min_value=1.0, max_value=10000.0, value=500.0, step=50.0)
        articulos = a.slider('Artículos por orden (promedio)', 1.0, 20.0, 2.5, 0.1)
        descuento = b.slider('Descuento promedio aprovechado (%)', 0.0, 100.0, 12.0, 0.5)
        satisfaccion = b.slider('Puntaje de satisfacción', 1.0, 5.0, 4.0, 0.1)
        enviar = st.form_submit_button('Clasificar cliente', type='primary')

    if enviar:
        nuevo = pd.DataFrame([[recencia, gasto, articulos, descuento, satisfaccion]], columns=VARIABLES)
        cluster = int(modelo['kmeans'].predict(modelo['scaler'].transform(nuevo))[0])
        perfil = PERFILES[cluster]
        color = COLORES[perfil['Segmento']]

        st.markdown(f"### Segmento asignado: <span style='color:{color}'>{perfil['Segmento']}</span>",
                    unsafe_allow_html=True)
        izq, der = st.columns(2)
        izq.info(f"**Perfil del segmento**\n\n{perfil['Descripcion']}")
        der.success(f"**Oferta comercial recomendada**\n\n{perfil['Oferta']}")

        promedio = clientes.loc[clientes['Cluster'] == cluster, VARIABLES].mean()
        comparacion = pd.DataFrame({'Cliente nuevo': nuevo.iloc[0], 'Promedio del segmento': promedio}).round(1)
        st.dataframe(comparacion.rename(index=ETIQUETAS), width='stretch')
