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
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {font-size: 2rem; font-weight: 750; margin-bottom: .15rem;}
        .sub-header {color: #64748b; margin-bottom: 1.2rem;}
        div[data-testid="stMetric"] {
            background: #f8fafc; border: 1px solid #e2e8f0;
            padding: 14px 16px; border-radius: 12px;
        }
        [data-testid="stMetricValue"] {font-weight: 700;}
        .small-note {color: #64748b; font-size: .85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# DATASET DEFINITIVO: 30 ÓRDENES
# ============================================================
@st.cache_data
def cargar_datos():
    datos = [
        ("ORD-01", "Norte", "B2B Corporativo", 18.5, 128.0),
        ("ORD-02", "Centro", "E-Commerce", 22.0, 139.5),
        ("ORD-03", "Occidente", "Mayorista", 27.8, 164.0),
        ("ORD-04", "Norte", "E-Commerce", 21.4, 136.0),
        ("ORD-05", "Centro", "Mayorista", 23.6, 144.0),
        ("ORD-06", "Occidente", "E-Commerce", 34.5, 192.0),
        ("ORD-07", "Norte", "B2B Corporativo", 19.2, 131.0),
        ("ORD-08", "Centro", "B2B Corporativo", 20.8, 135.5),
        ("ORD-09", "Occidente", "B2B Corporativo", 26.1, 155.0),
        ("ORD-10", "Norte", "Mayorista", 22.5, 140.0),
        ("ORD-11", "Centro", "E-Commerce", 23.1, 142.5),
        ("ORD-12", "Occidente", "Mayorista", 29.4, 171.0),
        ("ORD-13", "Norte", "E-Commerce", 18.9, 129.0),
        ("ORD-14", "Centro", "Mayorista", 24.5, 147.5),
        ("ORD-15", "Norte", "B2B Corporativo", 20.5, 133.5),
        ("ORD-16", "Occidente", "E-Commerce", 25.4, 152.0),
        ("ORD-17", "Norte", "Mayorista", 20.2, 134.0),
        ("ORD-18", "Centro", "B2B Corporativo", 19.0, 130.5),
        ("ORD-19", "Occidente", "B2B Corporativo", 24.8, 149.0),
        ("ORD-20", "Norte", "E-Commerce", 17.8, 124.5),
        ("ORD-21", "Centro", "E-Commerce", 22.9, 141.0),
        ("ORD-22", "Occidente", "Mayorista", 28.6, 168.5),
        ("ORD-23", "Norte", "B2B Corporativo", 21.0, 137.0),
        ("ORD-24", "Centro", "Mayorista", 24.0, 145.0),
        ("ORD-25", "Occidente", "E-Commerce", 36.2, 198.5),
        ("ORD-26", "Norte", "E-Commerce", 19.6, 132.0),
        ("ORD-27", "Centro", "B2B Corporativo", 21.5, 138.0),
        ("ORD-28", "Occidente", "B2B Corporativo", 25.9, 153.5),
        ("ORD-29", "Norte", "Mayorista", 23.2, 143.0),
        ("ORD-30", "Centro", "E-Commerce", 22.4, 139.0),
    ]
    columnas = ["ID_Orden", "Centro", "Canal", "Tiempo_h", "Costo_mil_COP"]
    return pd.DataFrame(datos, columns=columnas)


df = cargar_datos()
META_SLA = 24.0
CENTROS = ["Norte", "Centro", "Occidente"]
CANALES = ["E-Commerce", "Mayorista", "B2B Corporativo"]

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def formato_cop_mil(valor):
    return f"${valor:,.2f} mil COP"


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
        return pd.DataFrame(
            columns=["Centro", "Canal", "Ordenes", "Tiempo_promedio_h", "Cumplimiento_SLA_pct"]
        )
    return (
        data.groupby(["Centro", "Canal"], observed=True)
        .agg(
            Ordenes=("ID_Orden", "count"),
            Tiempo_promedio_h=("Tiempo_h", "mean"),
            Cumplimiento_SLA_pct=("Tiempo_h", lambda s: (s <= META_SLA).mean() * 100),
        )
        .reset_index()
    )


def calcular_regresion(data):
    """Devuelve pendiente, intercepto, r y R²; evita errores con muestras insuficientes."""
    if len(data) < 2 or data["Tiempo_h"].nunique() < 2:
        return None
    pendiente, intercepto = np.polyfit(data["Tiempo_h"], data["Costo_mil_COP"], 1)
    correlacion = data["Tiempo_h"].corr(data["Costo_mil_COP"])
    correlacion = float(correlacion) if pd.notna(correlacion) else 0.0
    return float(pendiente), float(intercepto), correlacion, float(correlacion**2)


# ============================================================
# BARRA LATERAL Y FILTROS
# ============================================================
st.sidebar.title("⚙️ Filtros del tablero")
st.sidebar.caption("Los filtros actualizan las métricas, tablas y gráficos.")


def restablecer_filtros():
    st.session_state["centros_sel"] = CENTROS
    st.session_state["canales_sel"] = CANALES


st.sidebar.button("Restablecer filtros", on_click=restablecer_filtros, use_container_width=True)
centros_sel = st.sidebar.multiselect(
    "Centro de distribución", options=CENTROS, default=CENTROS, key="centros_sel"
)
canales_sel = st.sidebar.multiselect(
    "Canal de venta", options=CANALES, default=CANALES, key="canales_sel"
)

filtrado = df[df["Centro"].isin(centros_sel) & df["Canal"].isin(canales_sel)].copy()
st.sidebar.divider()
st.sidebar.metric("Órdenes seleccionadas", f"{len(filtrado)} de {len(df)}")

# ============================================================
# ENCABEZADO
# ============================================================
st.markdown(
    '<div class="main-header">📊 EFILOGIK | Inteligencia de Negocios</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Análisis del desempeño operativo, costos y cumplimiento del SLA de órdenes.</div>',
    unsafe_allow_html=True,
)

# Mantener las cuatro pestañas incluso cuando no hay registros seleccionados.
tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Resumen Ejecutivo", "2. Exploración Estadística", "3. KPIs y Desempeño", "4. Decisiones e Impacto"]
)

# ------------------------------------------------------------
# PESTAÑA 1: RESUMEN EJECUTIVO
# ------------------------------------------------------------
with tab1:
    st.subheader("Resumen ejecutivo y contexto")
    if filtrado.empty:
        st.warning("No hay órdenes que coincidan con los filtros. Selecciona al menos un centro y un canal.")
    else:
        total_ordenes = len(filtrado)
        tiempo_promedio = filtrado["Tiempo_h"].mean()
        costo_promedio = filtrado["Costo_mil_COP"].mean()
        cumplimiento = porcentaje_sla(filtrado)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total de órdenes", f"{total_ordenes:,}")
        c2.metric("Tiempo promedio", f"{tiempo_promedio:.2f} h")
        c3.metric("Costo promedio", formato_cop_mil(costo_promedio))
        c4.metric("Cumplimiento SLA", f"{cumplimiento:.1f}%", delta=f"Meta: ≤ {META_SLA:.0f} h")

        st.markdown("#### Tabla maestra de órdenes")
        st.dataframe(
            filtrado.sort_values("ID_Orden"),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Tiempo_h": st.column_config.NumberColumn("Tiempo (h)", format="%.1f h"),
                "Costo_mil_COP": st.column_config.NumberColumn("Costo (miles COP)", format="$%.2f"),
            },
        )

    st.markdown("#### Diccionario de variables")
    diccionario = pd.DataFrame(
        [
            ("ID_Orden", "Identificador único de la orden", "Texto", "ORD-01 a ORD-30"),
            ("Centro", "Centro de distribución asociado a la orden", "Categórica", "Norte, Centro, Occidente"),
            ("Canal", "Canal comercial por el que se gestiona la orden", "Categórica", "E-Commerce, Mayorista, B2B Corporativo"),
            ("Tiempo_h", "Tiempo requerido para procesar la orden", "Numérica continua", "Horas"),
            ("Costo_mil_COP", "Costo asociado a la orden", "Numérica continua", "Miles de pesos colombianos"),
        ],
        columns=["Variable", "Descripción", "Tipo", "Unidad / valores"],
    )
    st.dataframe(diccionario, use_container_width=True, hide_index=True)
    st.caption(f"Regla SLA: una orden cumple cuando su tiempo de procesamiento es ≤ {META_SLA:.1f} horas.")

# ------------------------------------------------------------
# PESTAÑA 2: EXPLORACIÓN Y ANALÍTICA ESTADÍSTICA
# ------------------------------------------------------------
with tab2:
    st.subheader("Exploración y analítica estadística")
    if filtrado.empty:
        st.warning("No hay datos para calcular estadísticas. Modifica los filtros de la barra lateral.")
    else:
        serie = filtrado["Tiempo_h"]
        q1 = float(serie.quantile(0.25))
        q3 = float(serie.quantile(0.75))
        ric = q3 - q1
        limite_superior = q3 + 1.5 * ric
        medidas = pd.DataFrame(
            {
                "Medida": [
                    "Media", "Mediana", "Desviación estándar", "Primer cuartil (Q1)",
                    "Tercer cuartil (Q3)", "Rango intercuartílico (RIC)",
                    "Límite superior de atípicos (Q3 + 1,5 × RIC)",
                ],
                "Valor": [serie.mean(), serie.median(), serie.std(), q1, q3, ric, limite_superior],
                "Unidad": ["horas"] * 7,
            }
        )
        st.dataframe(medidas.style.format({"Valor": "{:.2f}"}), use_container_width=True, hide_index=True)

        st.markdown("#### Regresión lineal real: costo en función del tiempo")
        regresion = calcular_regresion(filtrado)
        if regresion is None:
            st.info("Se necesitan al menos dos órdenes con tiempos diferentes para calcular la regresión.")
        else:
            pendiente, intercepto, correlacion, r2 = regresion
            r1, r2_col, r3, r4 = st.columns(4)
            r1.metric("Intercepto", f"{intercepto:.4f}")
            r2_col.metric("Pendiente", f"{pendiente:.4f}")
            r3.metric("Correlación (r)", f"{correlacion:.4f}")
            r4.metric("Determinación (R²)", f"{r2:.4f}")
            st.caption(f"Ecuación estimada: Costo = {intercepto:.4f} + {pendiente:.4f} × Tiempo")

            graf = filtrado.copy()
            graf["Tipo"] = np.where(
                graf["ID_Orden"].isin(["ORD-06", "ORD-25"]),
                "Orden destacada (ORD-06 / ORD-25)",
                "Orden regular",
            )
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
                    "Orden destacada (ORD-06 / ORD-25)": "#dc2626",
                },
                title="Relación entre tiempo de procesamiento y costo",
            )
            x_linea = np.linspace(graf["Tiempo_h"].min(), graf["Tiempo_h"].max(), 100)
            fig.add_trace(
                go.Scatter(
                    x=x_linea,
                    y=intercepto + pendiente * x_linea,
                    mode="lines",
                    name="Regresión lineal (filtros activos)",
                    line={"color": "#111827", "dash": "dash", "width": 2},
                )
            )
            fig.update_layout(
                xaxis_title="Tiempo de procesamiento (horas)",
                yaxis_title="Costo (miles de COP)",
                legend_title="Clasificación",
                height=520,
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "ORD-06 y ORD-25 se resaltan como órdenes de interés definidas para el análisis; "
                "el límite estadístico de atipicidad se recalcula con los registros filtrados."
            )

# ------------------------------------------------------------
# PESTAÑA 3: TABLERO DE KPIs Y DESEMPEÑO
# ------------------------------------------------------------
with tab3:
    st.subheader("Tablero de KPIs y desempeño")
    if filtrado.empty:
        st.warning("No hay datos para construir los indicadores. Modifica los filtros de la barra lateral.")
    else:
        st.markdown("#### Matriz de cumplimiento SLA por centro y canal")
        matriz_base = tabla_sla(filtrado)
        matriz = matriz_base.pivot(index="Centro", columns="Canal", values="Cumplimiento_SLA_pct").reindex(
            index=CENTROS, columns=CANALES
        )
        st.dataframe(
            matriz.style.format("{:.1f}%", na_rep="—").map(color_sla).set_properties(**{"text-align": "center"}),
            use_container_width=True,
        )
        st.caption("Las celdas muestran el porcentaje de órdenes que cumplen el SLA en cada combinación.")

        st.markdown("#### Detalle por centro y canal")
        detalle = matriz_base.copy()
        detalle["Cumplimiento_SLA_pct"] = detalle["Cumplimiento_SLA_pct"].round(1)
        detalle["Tiempo_promedio_h"] = detalle["Tiempo_promedio_h"].round(2)
        st.dataframe(detalle, use_container_width=True, hide_index=True)

        st.markdown("#### Desempeño general por centro")
        resumen_centro = (
            filtrado.groupby("Centro", observed=True)
            .agg(
                Ordenes=("ID_Orden", "count"),
                Tiempo_promedio_h=("Tiempo_h", "mean"),
                Cumplimiento_SLA_pct=("Tiempo_h", lambda s: (s <= META_SLA).mean() * 100),
                Costo_total_mil_COP=("Costo_mil_COP", "sum"),
            )
            .reindex(CENTROS)
            .dropna(how="all")
            .reset_index()
        )
        if not resumen_centro.empty:
            fig_bar = px.bar(
                resumen_centro,
                x="Centro",
                y="Cumplimiento_SLA_pct",
                color="Centro",
                text=resumen_centro["Cumplimiento_SLA_pct"].map(lambda x: f"{x:.1f}%"),
                title="Cumplimiento SLA por centro",
                range_y=[0, 105],
                color_discrete_map={"Norte": "#2563eb", "Centro": "#0f766e", "Occidente": "#d97706"},
            )
            fig_bar.add_hline(y=80, line_dash="dash", line_color="#16a34a", annotation_text="Objetivo: 80%")
            fig_bar.update_layout(
                xaxis_title="Centro", yaxis_title="Órdenes dentro del SLA (%)",
                showlegend=False, height=420, template="plotly_white",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.dataframe(
                resumen_centro.style.format(
                    {"Tiempo_promedio_h": "{:.2f}", "Cumplimiento_SLA_pct": "{:.1f}%", "Costo_total_mil_COP": "${:,.2f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

        occidente = filtrado[filtrado["Centro"] == "Occidente"]
        if not occidente.empty:
            cumplimiento_occ = porcentaje_sla(occidente)
            st.warning(
                f"Occidente: {cumplimiento_occ:.1f}% de cumplimiento SLA en {len(occidente)} órdenes "
                f"(promedio: {occidente['Tiempo_h'].mean():.2f} h). "
                + ("Ninguna orden cumple la meta de 24 horas." if cumplimiento_occ == 0 else "")
            )

        st.caption(
            "Semáforo: verde ≥ 80%; amarillo ≥ 50% y < 80%; rojo < 50%. "
            "Los resultados responden a los filtros activos."
        )

# ------------------------------------------------------------
# PESTAÑA 4: DECISIONES Y CALCULADORA DE IMPACTO
# ------------------------------------------------------------
with tab4:
    st.subheader("Decisiones y calculadora de impacto")
    st.markdown("#### Hallazgos clave y plan de recomendaciones")

    # Hallazgos calculados sobre el dataset completo para mantener contexto operativo.
    resumen_completo = df.groupby("Centro").agg(
        Ordenes=("ID_Orden", "count"),
        Tiempo_promedio_h=("Tiempo_h", "mean"),
        Cumplimiento_SLA_pct=("Tiempo_h", lambda s: (s <= META_SLA).mean() * 100),
    )
    occ_full = df[df["Centro"] == "Occidente"]
    hallazgos = pd.DataFrame(
        [
            (
                "1 - Crítica",
                f"Occidente presenta {porcentaje_sla(occ_full):.1f}% de cumplimiento SLA.",
                "Diagnosticar capacidad, rutas y tiempos de preparación; establecer un plan de reducción de demoras.",
                "Operaciones",
            ),
            (
                "2 - Alta",
                "ORD-06 y ORD-25 registran los mayores tiempos de procesamiento del conjunto.",
                "Revisar las causas particulares de ambas órdenes y establecer alertas para tiempos extraordinarios.",
                "Analítica + Operaciones",
            ),
            (
                "3 - Alta",
                "El tiempo y el costo operativo presentan una asociación positiva en los datos.",
                "Monitorear conjuntamente tiempo y costo; evaluar intervenciones para controlar demoras y costos.",
                "Finanzas + Operaciones",
            ),
            (
                "4 - Media",
                "Norte y Centro registran un cumplimiento SLA superior al de Occidente.",
                "Documentar prácticas operativas de los centros con mejor cumplimiento y evaluar su adaptación.",
                "Gerencia de centros",
            ),
        ],
        columns=["Prioridad", "Hallazgo", "Recomendación", "Responsable sugerido"],
    )
    st.dataframe(hallazgos, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Calculadora de sensibilidad: centro Occidente")
    st.write(
        "Ajusta el tiempo promedio objetivo de las nueve órdenes de Occidente. "
        "La proyección utiliza Costo por orden = 51.65 + 4.00 × tiempo."
    )
    occ = df[df["Centro"] == "Occidente"].copy()
    n_occ = len(occ)
    tiempo_actual_occ = float(occ["Tiempo_h"].mean())
    costo_real_occ = float(occ["Costo_mil_COP"].sum())

    st.caption(
        f"Datos observados: {n_occ} órdenes · tiempo promedio {tiempo_actual_occ:.2f} h · "
        f"costo real total {formato_cop_mil(costo_real_occ)}."
    )
    tiempo_objetivo = st.slider(
        "Meta de tiempo promedio para Occidente (horas)",
        min_value=20.0,
        max_value=float(tiempo_actual_occ),
        value=float(tiempo_actual_occ),
        step=0.1,
        help="Simula el costo total si el tiempo promedio de las nueve órdenes alcanza el valor seleccionado.",
    )

    costo_nuevo_por_orden = 51.65 + 4.00 * tiempo_objetivo
    costo_total_proyectado = costo_nuevo_por_orden * n_occ
    ahorro_vs_real = costo_real_occ - costo_total_proyectado
    porcentaje_ahorro = (ahorro_vs_real / costo_real_occ * 100) if costo_real_occ else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Costo proyectado por orden", formato_cop_mil(costo_nuevo_por_orden))
    m2.metric("Costo total proyectado (9 órdenes)", formato_cop_mil(costo_total_proyectado))
    m3.metric(
        "Ahorro frente al costo real",
        formato_cop_mil(ahorro_vs_real),
        delta=f"{porcentaje_ahorro:.1f}% del costo real",
        delta_color="normal",
    )

    comparacion = pd.DataFrame(
        {
            "Escenario": ["Costo real actual", "Escenario proyectado"],
            "Costo total (miles COP)": [costo_real_occ, costo_total_proyectado],
        }
    )
    fig_impacto = px.bar(
        comparacion,
        x="Escenario",
        y="Costo total (miles COP)",
        color="Escenario",
        text=comparacion["Costo total (miles COP)"].map(lambda x: f"${x:,.2f}"),
        title="Comparación del costo real y el escenario proyectado",
        color_discrete_map={"Costo real actual": "#64748b", "Escenario proyectado": "#0f766e"},
    )
    fig_impacto.update_layout(showlegend=False, height=380, template="plotly_white")
    st.plotly_chart(fig_impacto, use_container_width=True)

    if ahorro_vs_real >= 0:
        st.success(
            f"Con una meta de {tiempo_objetivo:.1f} h, el ahorro estimado frente al costo real "
            f"es {formato_cop_mil(ahorro_vs_real)}."
        )
    else:
        st.error(
            f"Con una meta de {tiempo_objetivo:.1f} h, el costo proyectado supera el costo real "
            f"en {formato_cop_mil(abs(ahorro_vs_real))}."
        )
    st.info(
        "Nota metodológica: la proyección aplica la fórmula lineal solicitada a cada una de las nueve órdenes "
        "usando el tiempo promedio objetivo. El ahorro se calcula contra la suma de los nueve costos reales "
        "del dataset definitivo."
    )

# ============================================================
# PIE DE PÁGINA
# ============================================================
st.divider()
st.caption(
    "EFILOGIK · Fuente: dataset definitivo de 30 órdenes suministrado para el proyecto. "
    "Las pestañas 1 a 3 responden a los filtros activos; la calculadora utiliza las nueve órdenes "
    "completas de Occidente, según el alcance solicitado."
)
