# AndesRetail · Segmentos de clientes

Aplicación en Streamlit para **explorar los segmentos de clientes** de AndesRetail y **clasificar clientes nuevos** en tiempo real.

## Funcionalidades
- **Exploración de clústeres:** gráfico de dispersión interactivo de Plotly en 2D o 3D. Los ejes se eligen entre las variables numéricas y los puntos se colorean por segmento.
- **Clasificación de clientes nuevos:** formulario (`st.form`) con las variables de comportamiento. Aplica el mismo escalamiento del entrenamiento (escalador serializado), predice el segmento con el modelo K-means y muestra la descripción del perfil y la oferta comercial recomendada.

## Modelo
- 1.196 clientes después de la limpieza (duplicados, reglas de calidad e imputación de nulos).
- Variables: recencia, gasto total, artículos por orden, descuento promedio y satisfacción, estandarizadas con Z-score.
- K-means con k = 3, elegido con el método del codo y el coeficiente de silueta (0,339). Validación cruzada de 10 particiones: ARI = 1,000.

| Segmento | Clientes | Perfil |
|---|---|---|
| Clientes VIP | 228 | Compras recientes, gasto alto (2.546 USD) y satisfacción de 4,7 |
| Clientes activos en desarrollo | 680 | Activos y satisfechos, pero con ticket bajo (422 USD) |
| Clientes en riesgo | 288 | Sin comprar hace 197 días y con la satisfacción más baja (3,1) |

## Archivos
| Archivo | Contenido |
|---|---|
| `app_clusters.py` | Aplicación Streamlit (archivo principal) |
| `modelo_segmentacion.pkl` | Escalador, modelo K-means, variables y perfiles de los segmentos |
| `clientes_segmentados.csv` | Base limpia con el segmento de cada cliente |
| `requirements.txt` | Dependencias con versiones fijas |

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app_clusters.py
```
