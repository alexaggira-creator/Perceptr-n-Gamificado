import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Perceptrón Gamificado", layout="wide")

st.title("🧠 Perceptrón Gamificado")
st.markdown("""
¡Bienvenido al Perceptrón Interactivo! Inspirado en la máquina física de Welch Labs.
Tu objetivo es **ajustar manualmente las perillas (pesos y bias)** para que la máquina clasifique correctamente todos los patrones.
**¡No hay algoritmo de aprendizaje automático aquí! Tú eres el algoritmo.**
""")

# Definir las 4 combinaciones posibles
entradas = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

st.sidebar.header("1. Define el Problema (Etiquetas)")
st.sidebar.markdown("Define la etiqueta deseada para cada combinación de entradas:")

etiquetas_deseadas = []
for i, (x1, x2) in enumerate(entradas):
    # Usamos 1 (Positivo) y 0 (Negativo)
    val = st.sidebar.radio(f"Entrada ({x1}, {x2})", options=[1, 0], format_func=lambda x: "Positivo (1)" if x == 1 else "Negativo (0)", key=f"label_{i}", horizontal=True)
    etiquetas_deseadas.append(val)

etiquetas_deseadas = np.array(etiquetas_deseadas)

st.sidebar.divider()

st.sidebar.header("2. Ajusta las Perillas")
st.sidebar.markdown("Juega con los pesos y el bias para separar los puntos positivos de los negativos.")
w1 = st.sidebar.slider("Peso 1 ($w_1$)", min_value=-10.0, max_value=10.0, value=1.0, step=0.1)
w2 = st.sidebar.slider("Peso 2 ($w_2$)", min_value=-10.0, max_value=10.0, value=1.0, step=0.1)
b = st.sidebar.slider("Bias ($b$)", min_value=-10.0, max_value=10.0, value=-1.0, step=0.1)

# Cálculos
sumas_ponderadas = np.dot(entradas, np.array([w1, w2])) + b
salidas_perceptron = np.where(sumas_ponderadas >= 0, 1, 0)
correctos = np.sum(salidas_perceptron == etiquetas_deseadas)

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("📊 Resultados en Tiempo Real")
    
    # Mostrar tabla de resultados
    st.markdown("### Tabla de Verdad y Predicciones")
    st.markdown("""
    | $x_1$ | $x_2$ | Deseado | Suma Ponderada | Salida | Correcto? |
    |---|---|---|---|---|---|
    """)
    
    for i in range(4):
        x1, x2 = entradas[i]
        deseado = etiquetas_deseadas[i]
        suma = sumas_ponderadas[i]
        salida = salidas_perceptron[i]
        es_correcto = "✅" if salida == deseado else "❌"
        st.markdown(f"| {x1} | {x2} | {deseado} | {suma:.2f} | **{salida}** | {es_correcto} |")
        
    st.markdown("---")
    st.metric("Patrones Clasificados Correctamente", f"{correctos} / 4")
    
    if correctos == 4:
        st.success("¡Felicidades! Has encontrado una solución para este problema.")
    else:
        st.warning("Aún hay errores. Sigue ajustando las perillas.")

with col2:
    st.subheader("📈 Visualización 2D")
    
    # Gráfica con Plotly
    fig = go.Figure()

    # Separar puntos por etiqueta deseada
    idx_pos = np.where(etiquetas_deseadas == 1)[0]
    idx_neg = np.where(etiquetas_deseadas == 0)[0]

    # Puntos positivos deseados
    if len(idx_pos) > 0:
        fig.add_trace(go.Scatter(
            x=entradas[idx_pos, 0],
            y=entradas[idx_pos, 1],
            mode='markers+text',
            marker=dict(size=20, color='blue', symbol='circle', line=dict(width=2, color='white')),
            name='Deseado: Positivo (1)',
            text=["(1)" for _ in idx_pos],
            textposition="top center"
        ))

    # Puntos negativos deseados
    if len(idx_neg) > 0:
        fig.add_trace(go.Scatter(
            x=entradas[idx_neg, 0],
            y=entradas[idx_neg, 1],
            mode='markers+text',
            marker=dict(size=20, color='red', symbol='square', line=dict(width=2, color='white')),
            name='Deseado: Negativo (0)',
            text=["(0)" for _ in idx_neg],
            textposition="top center"
        ))

    # Generar la línea de frontera de decisión: w1*x1 + w2*x2 + b = 0
    # x2 = (-w1/w2)*x1 - (b/w2)
    x_vals = np.array([-0.5, 1.5])
    
    if w2 != 0:
        y_vals = (-w1/w2) * x_vals - (b/w2)
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode='lines',
            line=dict(color='green', width=3, dash='dash'),
            name='Frontera de Decisión'
        ))
        
        # Sombreado de las regiones (Opcional, para mostrar dónde es > 0)
        # Vamos a colorear el fondo sutilmente
        # Creamos un grid
        xg, yg = np.meshgrid(np.linspace(-0.5, 1.5, 50), np.linspace(-0.5, 1.5, 50))
        zg = w1*xg + w2*yg + b
        
        fig.add_trace(go.Contour(
            x=np.linspace(-0.5, 1.5, 50),
            y=np.linspace(-0.5, 1.5, 50),
            z=zg,
            colorscale=[[0, 'rgba(255,0,0,0.1)'], [0.5, 'rgba(255,255,255,0)'], [1, 'rgba(0,0,255,0.1)']],
            showscale=False,
            hoverinfo='skip',
            zmin=-10, zmax=10
        ))
    else:
        if w1 != 0:
            x_val = -b/w1
            fig.add_trace(go.Scatter(
                x=[x_val, x_val],
                y=[-0.5, 1.5],
                mode='lines',
                line=dict(color='green', width=3, dash='dash'),
                name='Frontera de Decisión'
            ))

    fig.update_layout(
        xaxis_title="Entrada $x_1$",
        yaxis_title="Entrada $x_2$",
        xaxis=dict(range=[-0.5, 1.5], tickvals=[0, 1]),
        yaxis=dict(range=[-0.5, 1.5], tickvals=[0, 1]),
        height=500,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("""
### Instrucciones para el Reporte
1. **Configura un problema fácil:** Por ejemplo, la compuerta AND (Deseado: 1 solo cuando $x_1=1$ y $x_2=1$, el resto 0). Ajusta los pesos y toma captura.
2. **Configura otro problema:** Por ejemplo, la compuerta OR. Ajusta y toma captura.
3. **El problema de XOR:** Intenta configurar (0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0. ¿Puedes trazar una línea recta que separe los unos de los ceros? Explícalo en tu reporte.
""")
