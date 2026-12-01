import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================
st.set_page_config(
    page_title="EFILOGIK | Inteligencia de Negocios",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 750;
        margin-bottom: 0.15rem;
    }
    .sub-header {
        color: #64748b;
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 14px 16px;
        border-radius: 12px;
    }
    .small-note {
        color: #64748b;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATASET: 30 ÓRDENES ORIGINALES
# ============================================================
@st.cache_data
def cargar_datos():
    registros = [
        ("ORD-01", "Norte", "E-Commerce", 19.8, 131.00),
        ("ORD-02", "Centro", "Mayorista", 24.1, 145.50),
        ("ORD-03", "Occidente", "B2B Corporativo", 27.6, 158.00),
        ("ORD-04", "Norte", "B2B Corporativo", 20.5, 134.00),
        ("ORD-05", "Centro", "E-Commerce", 22.8, 140.50),
        ("ORD-06", "Occidente", "E-Commerce", 34.5, 192.00),
        ("ORD-07", "Norte", "Mayorista", 21.4, 136.50),
        ("ORD-08", "Centro", "B2B Corporativo", 23.0, 142.00),
        ("ORD-09", "Occidente", "Mayorista", 25.1, 151.00),
        ("ORD-10", "Norte", "E-Commerce", 18.2, 126.00),
        ("ORD-11", "Centro", "E-Commerce", 23.5, 143.50),
        ("ORD-12", "Occidente", "B2B Corporativo", 29.8, 172.00),
        ("ORD-13", "Norte", "Mayorista", 22.1, 138.00),
        ("ORD-14", "Centro", "Mayorista", 24.5, 147.50),
        ("ORD-15", "Norte", "B2B Corporativo", 20.5, 133.50),
        ("ORD-16", "Occidente", "E-Commerce", 25.4, 152.00),
        ("ORD-17", "Norte", "Mayorista", 20.2, 134.00),
        ("ORD-18", "Centro", "B2B Corporativo", 19.0, 130.50),
        ("ORD-19", "Occidente", "B2B Corporativo", 24.8, 149.00),
        ("ORD-20", "Norte", "E-Commerce", 17.8, 124.50),
        ("ORD-21", "Centro", "E-Commerce", 22.9, 141.00),
        ("ORD-22", "Occidente", "Mayorista", 28.6, 168.50),
        ("ORD-23", "Norte", "B2B Corporativo", 21.0, 137.00),
        ("ORD-24", "Centro", "Mayorista", 24.0, 145.00),
        ("ORD-25", "Occidente", "E-Commerce", 36.2, 198.50),
        ("ORD-26", "Norte", "E-Commerce", 19.6, 132.00),
        ("ORD-27", "Centro", "B2B Corporativo", 21.5, 138.00),
        ("ORD-28", "Occidente", "B2B Corporativo", 25.9, 153.50),
        ("ORD-29", "Norte", "Mayorista", 23.2, 143.00),
        ("ORD-30", "Centro", "E-Commerce", 22.4, 139.00),
    ]
    columnas = ["ID_Orden", "Centro", "Canal", "Tiempo_h", "Costo_mil_COP"]
    return pd.DataFrame(registros, columns=columnas)

df = cargar_datos()
META_SLA = 24.0
UMBRAL_ATIPICOS_REFERENCIA = 32.26

# ============================================================
# BARRA LATERAL Y FILTROS
# ============================================================
st.sidebar.title("⚙️ Filtros del tablero")
st.sidebar.caption("Los filtros actualizan las métricas, tablas y gráficos.")

centros = ["Norte", "Centro", "Occidente"]
canales = ["E-Commerce", "Mayorista", "B2B Corporativo"]

centros_sel = st.sidebar.multiselect(
    "Centro de distribución",
    options=centros,
    default=centros
)
canales_sel = st.sidebar.multiselect(
    "Canal de venta",
    options=canales,
    default=canales
)

filtrado = df[
    df["Centro"].isin(centros_sel) &
    df["Canal"].isin(canales_sel)
].copy()

st.sidebar.divider()
st.sidebar.metric("Órdenes seleccionadas", f"{len(filtrado)} de {len(df)}")
if st.sidebar.button("Restablecer filtros", use_container_width=True):
    st.rerun()

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def formato_cop_mil(valor):
    return f"${valor:,.2f} mil"

def porcentaje_sla(data):
    if data.empty:
        return 0.0
    return float((data["Tiempo_h"] <= META_SLA).mean() * 100)

def color_sla(valor):
    if pd.isna(valor):
        return "background-color: #f1f5f9; color: #475569"
    if valor >= 80:
        return "background-color: #dcfce7; color: #166534; font-weight: 700"
    if valor >= 50:
        return "background-color: #fef3c7; color: #92400e; font-weight: 700"
    return "background-color: #fee2e2; color: #991b1b; font-weight: 700"

def tabla_sla(data):
    if data.empty:
        return pd.DataFrame()
    resumen = (
        data.groupby(["Centro", "Canal"], observed=True)
        .agg(
            Ordenes=("ID_Orden", "count"),
            Tiempo_promedio_h=("Tiempo_h", "mean"),
            Cumplimiento_SLA_pct=("Tiempo_h", lambda s: (s <= META_SLA).mean() * 100)
        )
        .reset_index()
    )
    return resumen

# Regresión calculada sobre los datos originales, sin depender de filtros.
pendiente_real, intercepto_real = np.polyfit(df["Tiempo_h"], df["Costo_mil_COP"], 1)
correlacion_real = df["Tiempo_h"].corr(df["Costo_mil_COP"])
r2_real = correlacion_real ** 2

# Parámetros de referencia solicitados para presentación y simulación.
intercepto_ref = 51.65
pendiente_ref = 4.00
r_ref = 0.9946
r2_ref = 0.9892

# ============================================================
# ENCABEZADO
# ============================================================
st.markdown('<div class="main-header">📊 EFILOGIK | Tablero de Inteligencia de Negocios</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Análisis del desempeño operativo, costos y cumplimiento del SLA de órdenes.</div>',
    unsafe_allow_html=True
)

if filtrado.empty:
    st.warning("No hay órdenes que coincidan con los filtros seleccionados. Modifica los filtros de la barra lateral.")
    st.stop()

# ============================================================
# PESTAÑAS
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Resumen Ejecutivo",
    "2. Exploración Estadística",
    "3. KPIs y Desempeño",
    "4. Decisiones e Impacto"
])

# ------------------------------------------------------------
# PESTAÑA 1: RESUMEN EJECUTIVO
# ------------------------------------------------------------
with tab1:
    st.subheader("Resumen ejecutivo y contexto")
    total_ordenes = len(filtrado)
    tiempo_promedio = filtrado["Tiempo_h"].mean()
    costo_promedio = filtrado["Costo_mil_COP"].mean()
    cumplimiento = porcentaje_sla(filtrado)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de órdenes", f"{total_ordenes:,}")
    c2.metric("Tiempo promedio", f"{tiempo_promedio:.2f} h")
    c3.metric("Costo promedio", formato_cop_mil(costo_promedio))
    c4.metric("% Cumplimiento SLA", f"{cumplimiento:.1f}%", delta=f"Meta: {META_SLA:.0f} h")

    st.markdown("#### Tabla maestra de órdenes")
    st.dataframe(
        filtrado.sort_values("ID_Orden"),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Tiempo_h": st.column_config.NumberColumn("Tiempo (h)", format="%.1f h"),
            "Costo_mil_COP": st.column_config.NumberColumn("Costo (miles COP)", format="$%.2f")
        }
    )

    st.markdown("#### Diccionario de variables")
    diccionario = pd.DataFrame([
        ("ID_Orden", "Identificador único", "Texto", "ORD-01, ORD-02..."),
        ("Centro", "Centro de distribución asociado a la orden", "Categórica", "Norte, Centro, Occidente"),
        ("Canal", "Canal comercial por el que se gestiona la orden", "Categórica", "E-Commerce, Mayorista, B2B Corporativo"),
        ("Tiempo_h", "Tiempo requerido para procesar la orden", "Numérica continua", "Horas"),
        ("Costo_mil_COP", "Costo asociado a la orden", "Numérica continua", "Miles de pesos colombianos"),
    ], columns=["Variable", "Descripción", "Tipo", "Unidad / valores"])
    st.dataframe(diccionario, use_container_width=True, hide_index=True)

    st.caption(
        f"Regla SLA: una orden cumple cuando su tiempo de procesamiento es menor o igual a {META_SLA:.1f} horas."
    )

# ------------------------------------------------------------
# PESTAÑA 2: EXPLORACIÓN Y ANALÍTICA ESTADÍSTICA
# ------------------------------------------------------------
with tab2:
    st.subheader("Exploración y analítica estadística")
    serie = filtrado["Tiempo_h"]

    medidas = pd.DataFrame({
        "Medida": [
            "Media", "Mediana", "Desviación estándar", "Primer cuartil (Q1)",
            "Tercer cuartil (Q3)", "Rango intercuartílico (RIC)",
            "Límite superior de atípicos (referencia)"
        ],
        "Valor": [
            serie.mean(), serie.median(), serie.std(),
            serie.quantile(0.25), serie.quantile(0.75),
            serie.quantile(0.75) - serie.quantile(0.25),
            UMBRAL_ATIPICOS_REFERENCIA
        ],
        "Unidad": ["horas"] * 7
    })
    st.dataframe(
        medidas.style.format({"Valor": "{:.2f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Regresión lineal: costo en función del tiempo")
    r1, r2, r3 = st.columns(3)
    r1.metric("Ecuación de referencia", "Costo = 51,65 + 4,00 × Tiempo")
    r2.metric("Correlación r (referencia)", "0,9946")
    r3.metric("Coeficiente R² (referencia)", "0,9892")

    with st.expander("Ver regresión recalculada con las 30 órdenes"):
        st.write(
            f"**Costo = {intercepto_real:.2f} + {pendiente_real:.2f} × Tiempo**"
        )
        st.write(f"Correlación recalculada: **r = {correlacion_real:.4f}**")
        st.write(f"Coeficiente de determinación recalculado: **R² = {r2_real:.4f}**")
        st.caption(
            "Los parámetros recalculados pueden diferir de los valores de referencia suministrados."
        )

    graf = filtrado.copy()
    graf["Es_atipico"] = graf["ID_Orden"].isin(["ORD-06", "ORD-25"])
    graf["Tipo"] = np.where(graf["Es_atipico"], "Atípico identificado", "Orden regular")

    fig = px.scatter(
        graf,
        x="Tiempo_h",
        y="Costo_mil_COP",
        color="Tipo",
        symbol="Tipo",
        hover_name="ID_Orden",
        hover_data={"Centro": True, "Canal": True, "Tiempo_h": ":.1f", "Costo_mil_COP": ":.2f"},
        color_discrete_map={
            "Orden regular": "#2563eb",
            "Atípico identificado": "#dc2626"
        },
        title="Relación entre tiempo de procesamiento y costo"
    )

    x_linea = np.linspace(graf["Tiempo_h"].min(), graf["Tiempo_h"].max(), 100)
    y_linea = intercepto_real + pendiente_real * x_linea
    fig.add_trace(go.Scatter(
        x=x_linea,
        y=y_linea,
        mode="lines",
        name="Tendencia lineal (datos originales)",
        line=dict(color="#111827", dash="dash", width=2)
    ))
    fig.update_layout(
        xaxis_title="Tiempo de procesamiento (horas)",
        yaxis_title="Costo (miles de COP)",
        legend_title="Clasificación",
        height=520
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "ORD-06 (34,5 h) y ORD-25 (36,2 h) se resaltan como los dos casos atípicos señalados. "
        f"El umbral de referencia indicado es {UMBRAL_ATIPICOS_REFERENCIA:.2f} h."
    )

# ------------------------------------------------------------
# PESTAÑA 3: TABLERO DE KPIs Y DESEMPEÑO
# ------------------------------------------------------------
with tab3:
    st.subheader("Tablero de KPIs y desempeño")
    st.markdown("#### Matriz de cumplimiento SLA por centro y canal")

    matriz_base = tabla_sla(filtrado)
    if matriz_base.empty:
        st.info("No hay datos disponibles para construir la matriz.")
    else:
        matriz = matriz_base.pivot(
            index="Centro",
            columns="Canal",
            values="Cumplimiento_SLA_pct"
        ).reindex(index=centros, columns=canales)
        st.dataframe(
            matriz.style
                .format("{:.1f}%")
                .map(color_sla)
                .set_properties(**{"text-align": "center"}),
            use_container_width=True
        )

    st.markdown("#### Desempeño general por centro")
    resumen_centro = (
        filtrado.groupby("Centro", observed=True)
        .agg(
            Ordenes=("ID_Orden", "count"),
            Tiempo_promedio_h=("Tiempo_h", "mean"),
            Cumplimiento_SLA_pct=("Tiempo_h", lambda s: (s <= META_SLA).mean() * 100),
            Costo_total_mil_COP=("Costo_mil_COP", "sum")
        )
        .reindex(centros)
        .dropna(how="all")
        .reset_index()
    )

    if not resumen_centro.empty:
        fig_bar = px.bar(
            resumen_centro,
            x="Centro",
            y="Cumplimiento_SLA_pct",
            color="Centro",
            text=resumen_centro["Cumplimiento_SLA_pct"].map(lambda x: f"{x:.0f}%"),
            title="Cumplimiento SLA por centro",
            range_y=[0, 105],
            color_discrete_sequence=["#2563eb", "#0f766e", "#d97706"]
        )
        fig_bar.add_hline(y=80, line_dash="dash", line_color="#16a34a",
                          annotation_text="Umbral objetivo: 80%")
        fig_bar.update_layout(
            xaxis_title="Centro",
            yaxis_title="Órdenes dentro del SLA (%)",
            showlegend=False,
            height=420
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.dataframe(
            resumen_centro.style.format({
                "Tiempo_promedio_h": "{:.2f}",
                "Cumplimiento_SLA_pct": "{:.1f}%",
                "Costo_total_mil_COP": "${:,.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

    occidente_completo = df[df["Centro"] == "Occidente"]
    if len(occidente_completo) > 0:
        st.warning(
            f"Occidente registra un cumplimiento SLA de {porcentaje_sla(occidente_completo):.1f}% "
            f"en sus {len(occidente_completo)} órdenes originales. Ninguna cumple la meta de 24 horas."
        )

    st.caption(
        "Semáforo: verde ≥ 80%; amarillo entre 50% y 79,9%; rojo < 50%. "
        "La matriz se calcula con las órdenes que permanecen después de aplicar los filtros."
    )

# ------------------------------------------------------------
# PESTAÑA 4: DECISIONES Y CALCULADORA DE IMPACTO
# ------------------------------------------------------------
with tab4:
    st.subheader("Decisiones y calculadora de impacto")

    st.markdown("#### Hallazgos clave y plan de recomendaciones")
    hallazgos = pd.DataFrame([
        ("1 - Crítica", "Occidente presenta 0% de cumplimiento SLA.", "Priorizar un diagnóstico de capacidad, rutas y tiempos de preparación en Occidente.", "Operaciones"),
        ("2 - Alta", "ORD-06 y ORD-25 superan el umbral de atipicidad de referencia.", "Revisar causas particulares de ambas órdenes y establecer alertas para tiempos extraordinarios.", "Analítica + Operaciones"),
        ("3 - Alta", "El tiempo de procesamiento está fuertemente asociado con el costo.", "Monitorear conjuntamente tiempo y costo; intervenir demoras para controlar el costo operativo.", "Finanzas + Operaciones"),
        ("4 - Media", "Norte y Centro muestran mejor desempeño SLA que Occidente.", "Documentar prácticas de los centros con mejor cumplimiento y evaluar su adaptación.", "Gerencia de centros"),
    ], columns=["Prioridad", "Hallazgo", "Recomendación", "Responsable sugerido"])
    st.dataframe(hallazgos, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Calculadora de sensibilidad: centro Occidente")
    st.write(
        "Ajusta el tiempo promedio objetivo de las 9 órdenes de Occidente. "
        "La proyección utiliza la ecuación de costo indicada para el escenario de sensibilidad."
    )

    occ = df[df["Centro"] == "Occidente"].copy()
    n_occ = len(occ)
    tiempo_actual_occ = occ["Tiempo_h"].mean()
    costo_real_occ = occ["Costo_mil_COP"].sum()
    costo_referencia_actual = 1499.25

    st.caption(
        f"Datos observados: {n_occ} órdenes · tiempo promedio {tiempo_actual_occ:.2f} h · "
        f"suma de costos del dataset {formato_cop_mil(costo_real_occ)}."
    )

    tiempo_objetivo = st.slider(
        "Meta de tiempo promedio para Occidente (horas)",
        min_value=20.0,
        max_value=28.7,
        value=28.7,
        step=0.1,
        help="Mueve el control para simular distintos tiempos promedio objetivo."
    )

    costo_nuevo_por_orden = intercepto_ref + pendiente_ref * tiempo_objetivo
    costo_total_proyectado = costo_nuevo_por_orden * n_occ
    ahorro_vs_referencia = costo_referencia_actual - costo_total_proyectado

    m1, m2, m3 = st.columns(3)
    m1.metric("Costo proyectado por orden", formato_cop_mil(costo_nuevo_por_orden))
    m2.metric("Costo total proyectado (9 órdenes)", formato_cop_mil(costo_total_proyectado))
    m3.metric(
        "Ahorro frente a referencia",
        formato_cop_mil(ahorro_vs_referencia),
        delta=f"{(ahorro_vs_referencia / costo_referencia_actual * 100):.1f}% de la referencia"
    )

    comparacion = pd.DataFrame({
        "Escenario": ["Referencia actual", "Escenario proyectado"],
        "Costo total (miles COP)": [costo_referencia_actual, costo_total_proyectado]
    })
    fig_impacto = px.bar(
        comparacion,
        x="Escenario",
        y="Costo total (miles COP)",
        color="Escenario",
        text=comparacion["Costo total (miles COP)"].map(lambda x: f"${x:,.2f}"),
        title="Comparación de costo total: referencia vs. escenario proyectado",
        color_discrete_sequence=["#64748b", "#0f766e"]
    )
    fig_impacto.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_impacto, use_container_width=True)

    if ahorro_vs_referencia >= 0:
        st.success(
            f"Con una meta de {tiempo_objetivo:.1f} h, el ahorro estimado frente al costo de referencia "
            f"es {formato_cop_mil(ahorro_vs_referencia)}."
        )
    else:
        st.error(
            f"Con una meta de {tiempo_objetivo:.1f} h, el costo proyectado supera la referencia "
            f"en {formato_cop_mil(abs(ahorro_vs_referencia))}."
        )

    st.info(
        "Nota metodológica: el valor de referencia de $1.499,25 mil COP se conserva tal como fue solicitado. "
        f"Sin embargo, la suma de los costos registrados en las 9 órdenes de Occidente es "
        f"{formato_cop_mil(costo_real_occ)}. La diferencia se muestra para mantener trazabilidad "
        "y evitar presentar ambos valores como si fueran iguales."
    )

# ============================================================
# PIE DE PÁGINA
# ============================================================
st.divider()
st.caption(
    "EFILOGIK · Fuente: dataset de 30 órdenes suministrado para el proyecto. "
    "Los resultados de las pestañas 1 a 3 responden a los filtros activos de la barra lateral."
)
