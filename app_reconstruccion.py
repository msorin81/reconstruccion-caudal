r"""
Herramienta de reconstrucción de series de caudal diario.

Usa el modelo final del trabajo de grado (versión v1.2): red recurrente v4.2 sin fuga de datos
(relleno amortiguado + corrección con BiLSTM o CNN-BiLSTM) en ensamble con el método de árboles
(IterativeImputer + XGBoost). El método está en metodo_v42.py y es el mismo de la carpeta dl_v4_2.

Ejecutar localmente:
    streamlit run app_reconstruccion.py
"""

import io
import json
import os
import threading
import traceback

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

import metodo_v42 as M

# ── Constantes del modelo ────────────────────────────────────────────────────

WINDOW = M.WINDOW
HORIZON = M.HORIZON
TOTAL_LEN = M.TOTAL_LEN
FEATURES_V2 = M.FEATURES
TARGET_STD = M.TARGET

COLUMNAS_CLIMA = M.CLIMA

MODELOS_DIR = os.path.join(os.path.dirname(__file__), "modelos")

_HP_XGB_BUGA = dict(subsample=0.7, reg_lambda=5, reg_alpha=0.5, n_estimators=100, max_depth=4,
                    learning_rate=0.05, colsample_bytree=1.0)
_HP_XGB_CAUCA = dict(subsample=0.8, reg_lambda=2, reg_alpha=0.1, n_estimators=200, max_depth=4,
                     learning_rate=0.05, colsample_bytree=0.8)

# Métricas validadas sin fuga (validación cruzada de 10 particiones, días aislados).
# "nse" = resultado oficial con todos los días; "nse_mejor" = mismo modelo final con una condición (no es un máximo elegido).
ESTACIONES = {
    "Buga": {
        "archivo": "modelo_final_BiLSTM_v2_Buga.keras",
        "escaladores": "escaladores_Buga.json",
        "arquitectura": "BiLSTM",
        "metodo": "promedio",
        "hp_xgb": _HP_XGB_BUGA,
        "umbral": 100,
        "descripcion": "Valle del Cauca",
        "nse": "0,49",
        "nse_mejor": "0,74 en 2016–2018",
    },
    "Santander de Quilichao": {
        "archivo": "modelo_final_CNN_BiLSTM_v2_Santander.keras",
        "escaladores": "escaladores_Santander.json",
        "arquitectura": "CNN-BiLSTM",
        "metodo": "promedio",
        "hp_xgb": _HP_XGB_CAUCA,
        "umbral": 30,
        "descripcion": "Cauca",
        "nse": "0,66",
        "nse_mejor": "0,74 sin picos aislados",
    },
    "Totoró": {
        "archivo": "modelo_final_CNN_BiLSTM_v2_Totoro.keras",
        "escaladores": "escaladores_Totoro.json",
        "arquitectura": "CNN-BiLSTM",
        "metodo": "promedio",
        "hp_xgb": _HP_XGB_CAUCA,
        "umbral": 100,
        "descripcion": "Cauca",
        "nse": "0,78",
        "nse_mejor": "0,79 sin picos aislados",
    },
}
NOMBRE_METODO = {"promedio": "ensamble 50 % red + 50 % árboles",
                 "distancia": "ensamble por distancia al dato observado"}

# ── Paleta de colores ────────────────────────────────────────────────────────

COLOR_PRIMARY = "#DC143C"
COLOR_OBSERVED = "#1f77b4"
COLOR_RECONSTRUCTED = "#DC143C"
COLOR_BG_CARD = "#f8f9fa"

# ── Configuracion de pagina ──────────────────────────────────────────────────

st.set_page_config(
    page_title="Reconstrucción de Caudal",
    page_icon=":material/waves:",
    layout="wide",
)

# ── CSS personalizado ────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Header principal */
    .main-header {
        padding: 1.5rem 0 1rem 0;
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        font-size: 0.95rem;
        color: #666;
        margin: 0;
    }

    /* Tarjetas de metrica */
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 12px 16px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #fafbfc;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 8px 20px;
    }

    /* Ocultar hamburger y footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Funciones auxiliares ─────────────────────────────────────────────────────


def detectar_columna_caudal(columnas: list[str]) -> str | None:
    """Detecta automáticamente la columna de caudal en el dataset."""
    candidatos = [
        "Caudal (m^3/s)",
        "caudal (m^3/s)",
        "Caudal(m^3/s)",
        "m^3/s",
        "Caudal",
        "caudal",
        "Q_m3s",
        "Q",
    ]
    for c in candidatos:
        if c in columnas:
            return c

    for col in columnas:
        col_lower = col.lower().strip()
        if "caudal" in col_lower or "m^3/s" in col_lower or "m3/s" in col_lower:
            return col
    return None


def estandarizar_columnas(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Estandariza nombres de columnas. Retorna (df, nombre_original_caudal)."""
    df = df.copy()
    original = None

    col_caudal = detectar_columna_caudal(df.columns.tolist())
    if col_caudal and col_caudal != TARGET_STD:
        original = col_caudal
        df = df.rename(columns={col_caudal: TARGET_STD})
    elif col_caudal == TARGET_STD:
        original = TARGET_STD

    if "tmp_minma" in df.columns and "tmp_minnma" not in df.columns:
        df = df.rename(columns={"tmp_minma": "tmp_minnma"})

    return df, original


def imputar_promedio_historico(df: pd.DataFrame, columna: str) -> pd.DataFrame:
    if columna not in df.columns:
        return df
    df = df.sort_values("Fecha_").copy()
    col_dia = "Dia"
    if "Dia" not in df.columns and "Día" in df.columns:
        col_dia = "Día"
    if col_dia not in df.columns:
        df["Dia"] = pd.to_datetime(df["Fecha_"]).dt.day
        col_dia = "Dia"
    if "Mes" not in df.columns:
        df["Mes"] = pd.to_datetime(df["Fecha_"]).dt.month
    df["ph"] = df.groupby(["Mes", col_dia])[columna].transform(
        lambda x: x.shift().expanding().mean()
    )
    df[columna] = df[columna].fillna(df["ph"])
    return df.drop(columns=["ph"])


def calcular_nse(obs, pred):
    """Nash-Sutcliffe Efficiency en escala original (m³/s)."""
    mean_obs = np.mean(obs)
    ss_res = np.sum((obs - pred) ** 2)
    ss_tot = np.sum((obs - mean_obs) ** 2)
    if ss_tot == 0:
        return np.nan
    return 1 - ss_res / ss_tot


@st.cache_resource(show_spinner=False)
def cargar_modelo_preentrenado(estacion):
    """Modelo final de la estación y sus escaladores (exportados del entrenamiento final)."""
    info = ESTACIONES[estacion]
    path = os.path.join(MODELOS_DIR, info["archivo"])
    path_esc = os.path.join(MODELOS_DIR, info["escaladores"])
    if not (os.path.exists(path) and os.path.exists(path_esc)):
        return None, None
    with open(path_esc, encoding="utf-8") as f:
        esc = {k: np.array(v) for k, v in json.load(f).items() if k.startswith(("sx_", "sp_", "sr_"))}
    return tf.keras.models.load_model(path), esc


def tabla_metricas(filas):
    df = pd.DataFrame(filas).set_index("Método")
    return df.style.format({"NSE": "{:.3f}", "KGE": "{:.3f}", "MAE (m³/s)": "{:.3f}", "Días": "{:,.0f}"})


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/water.png",
        width=48,
    )
    st.markdown("### Reconstrucción de Caudal")
    st.caption("Red v4.2 + árboles | Proyecto de Maestría")
    st.divider()

    st.markdown("**1. Cargar datos**")
    archivo = st.file_uploader(
        "Dataset (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**2. Seleccionar modelo**")

    modelo_opcion = st.radio(
        "Fuente del modelo",
        ["Modelo preentrenado", "Entrenar nuevo modelo"],
        label_visibility="collapsed",
    )

    umbral_defecto = 100
    if modelo_opcion == "Modelo preentrenado":
        estacion = st.selectbox(
            "Estación hidrológica",
            list(ESTACIONES.keys()),
            label_visibility="collapsed",
        )
        info_est = ESTACIONES[estacion]
        umbral_defecto = info_est["umbral"]
        st.caption(f":material/location_on: {info_est['descripcion']}")
        st.caption(f":material/neurology: {info_est['arquitectura']} v4.2 · {NOMBRE_METODO[info_est['metodo']]}")
        st.caption(f":material/monitoring: NSE días aislados: {info_est['nse']} "
                   f"(con condición: {info_est['nse_mejor']})")

    st.divider()
    st.markdown("**3. Parámetros**")

    umbral_gap = st.slider(
        "Umbral máximo de gap (días)",
        min_value=10,
        max_value=500,
        value=umbral_defecto,
        step=10,
        help="Solo se reconstruyen vacíos internos (con caudal observado antes y después) de hasta este largo.",
    )

    if modelo_opcion == "Entrenar nuevo modelo":
        arquitectura_nueva = st.selectbox(
            "Arquitectura de la red", ["CNN_BiLSTM_v2", "BiLSTM_v2", "LSTM_v2"], index=0,
            help=("La red elegida siempre se combina 50/50 con el modelo de árboles (XGBoost). "
                  "CNN-BiLSTM (recomendada): una convolución detecta patrones cortos (crecientes, "
                  "recesiones) antes de la BiLSTM; fue la elegida en Santander y Totoró. "
                  "BiLSTM: lee la ventana hacia adelante y hacia atrás; fue la elegida en Buga. "
                  "LSTM: solo hacia adelante; es la más rápida pero la de menor NSE en las tres estaciones. "
                  "En el protocolo de evaluación las tres difieren en 0,02 NSE o menos en vacíos cortos."),
        )
        epochs = st.slider("Épocas máximas", 20, 150, 60, 10,
                           help="El entrenamiento se detiene antes si la validación deja de mejorar. "
                                "En la nube, más épocas tardan más y Streamlit puede limitar la CPU.")
        batch_size = st.selectbox("Batch size", [16, 32, 64, 128], index=2,
                                  help="Lotes más grandes entrenan más rápido en la nube.")

    st.divider()
    st.caption(
        "Sube un dataset con columnas climáticas y de caudal. "
        "La columna de caudal se detecta automáticamente."
    )

# ── Header principal ─────────────────────────────────────────────────────────

def _logo_base64():
    ruta_logo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "logo_javeriana_cali.png")
    if not os.path.exists(ruta_logo):
        return ""
    import base64
    with open(ruta_logo, "rb") as f:
        return base64.b64encode(f.read()).decode()


_logo = _logo_base64()
_img_logo = (f'<img src="data:image/png;base64,{_logo}" alt="Pontificia Universidad Javeriana Cali" '
             'style="height:76px;width:76px;border-radius:6px;flex-shrink:0;">') if _logo else ""
st.markdown(
    '<div class="main-header" style="display:flex;align-items:center;gap:1.1rem;">'
    f"{_img_logo}"
    "<div><h1>Reconstrucción de Series de Caudal Diario</h1>"
    "<p>Red recurrente v4.2 + árboles &mdash; Proyecto Aplicado de Maestría &middot; "
    "Pontificia Universidad Javeriana Cali</p></div>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Funcion de portada (reutilizable) ────────────────────────────────────────


def render_arquitectura():
    """Arquitectura final: flujo del modelo y capas de la red de cada estación (verificadas en los .keras)."""
    st.markdown(
        "El modelo final de cada estación es un **ensamble** de dos componentes que reciben "
        "la misma información sin fuga. La red no predice el caudal directamente: predice la "
        "**corrección** sobre el relleno amortiguado."
    )
    st.graphviz_chart(
        """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#EAF2FB", color="#2E74B5", fontname="Helvetica", fontsize=11];
  edge [color="#555555"];
  serie [label="Serie diaria\\n(día t oculto)"];
  relleno [label="Relleno amortiguado\\nclimatología + anomalía·e^(-d/15)"];
  ventana [label="Ventana 23 días × 15 canales\\n(15 antes, t, 7 después)"];
  red [label="Red recurrente v4.2\\nBuga: BiLSTM\\nSantander y Totoró: CNN-BiLSTM", fillcolor="#D6E4F0"];
  suma [label="Relleno + corrección"];
  arboles [label="Árboles: IterativeImputer\\n+ XGBoost (rezagos sin t)", fillcolor="#D6E4F0"];
  ens [label="Ensamble (regla única)\\npromedio 50/50 en log(1+Q)", fillcolor="#FCE9D6", color="#C55A11"];
  q [label="Caudal reconstruido\\nen el día t", shape=ellipse];
  serie -> relleno -> ventana -> red -> suma -> ens;
  relleno -> suma;
  serie -> arboles -> ens -> q;
}
"""
    )

    capas_bilstm = pd.DataFrame({
        "Capa": ["Entrada", "BiLSTM (64 por sentido)", "Dropout 0,10", "BiLSTM (32 por sentido)",
                 "Dropout 0,10", "Densa ReLU", "Salida lineal"],
        "Salida": ["23 × 15", "23 × 128", "23 × 128", "64", "64", "32", "1"],
        "Parámetros": [0, 40_960, 0, 41_216, 0, 2_080, 33],
    })
    capas_cnn = pd.DataFrame({
        "Capa": ["Entrada", "Conv1D (32 filtros, núcleo 7, ReLU)", "Dropout 0,05",
                 "BiLSTM (64 por sentido)", "Dropout 0,10", "BiLSTM (32 por sentido)",
                 "Dropout 0,10", "Densa ReLU", "Salida lineal"],
        "Salida": ["23 × 15", "23 × 32", "23 × 32", "23 × 128", "23 × 128", "64", "64", "16", "1"],
        "Parámetros": [0, 3_392, 0, 49_664, 0, 41_216, 0, 1_040, 17],
    })

    col_b, col_c = st.columns(2)
    with col_b:
        st.markdown("**Buga: BiLSTM v4.2** (84 289 parámetros)")
        st.dataframe(capas_bilstm, hide_index=True, use_container_width=True)
    with col_c:
        st.markdown("**Santander y Totoró: CNN-BiLSTM v4.2** (95 329 parámetros)")
        st.dataframe(capas_cnn, hide_index=True, use_container_width=True)

    resumen = pd.DataFrame({
        "Estación": ["Buga", "Santander de Quilichao", "Totoró"],
        "Red": ["BiLSTM", "CNN-BiLSTM", "CNN-BiLSTM"],
        "Ensamble": ["Promedio 50/50", "Promedio 50/50", "Promedio 50/50"],
        "XGBoost": ["100 árboles, prof. 4, η 0,05", "200 árboles, prof. 4, η 0,05",
                    "200 árboles, prof. 4, η 0,05"],
        "Umbral de vacío": ["100 días", "30 días", "100 días"],
    })
    st.markdown("**Configuración del ensamble por estación**")
    st.dataframe(resumen, hide_index=True, use_container_width=True)
    st.caption(
        "Entrenamiento de la red: Adam (tasa 0,001, reducida a la mitad si se estanca), pérdida MSE "
        "sobre la corrección log(1+Q) − relleno, escalada; EarlyStopping (paciencia 25) con ~10 % "
        "de días observados ocultos en bloques de 1–3 días, "
        "y tres modos de ocultamiento (día t, bloques de 2–23 días, disperso 5–35 %). "
        "Los 15 canales: caudal rellenado, lluvia, temperatura, humedad, evaporación, radiación, "
        "4 de calendario, máscara, lluvia acumulada de 7 y 30 días, y distancia al observado "
        "anterior y siguiente. La arquitectura de cada estación se eligió con un criterio fijado de "
        "antemano (puesto medio en NSE de vacíos de 1, 3 y 100 días) aplicado al protocolo de "
        "bloque cronológico; en ese protocolo las arquitecturas difieren en 0,02 NSE o menos en "
        "vacíos de 1 y 3 días. Auditoría de fuga: al alterar el caudal de todos los días ocultos, "
        "nada de lo que ve el modelo cambia (0,000000)."
    )


def render_portada():
    """Renderiza la pagina de bienvenida / inicio."""
    # ── Ilustracion hero ─────────────────────────────────────────────────
    t = np.linspace(0, 6 * np.pi, 300)
    np.random.seed(42)
    y_base = (
        8 + 3 * np.sin(t) + 1.5 * np.sin(2.3 * t + 0.5)
        + 5 * np.exp(-((t - 4.5) ** 2) / 0.3)
        + 4 * np.exp(-((t - 10.5) ** 2) / 0.4)
        + 6 * np.exp(-((t - 16) ** 2) / 0.5)
        + 0.4 * np.random.randn(300)
    )
    y_base = np.clip(y_base, 1, None)

    gap_start, gap_end = 105, 165
    y_obs = y_base.copy()
    y_obs[gap_start:gap_end] = np.nan
    y_rec = np.full_like(y_base, np.nan)
    y_rec[gap_start - 1 : gap_end + 1] = y_base[gap_start - 1 : gap_end + 1]

    fig_hero = go.Figure()
    fig_hero.add_vrect(
        x0=t[gap_start], x1=t[gap_end - 1],
        fillcolor="rgba(220,20,60,0.08)", line_width=0, layer="below",
    )
    fig_hero.add_trace(go.Scatter(
        x=t, y=y_obs, mode="lines", name="Observado",
        line=dict(color=COLOR_OBSERVED, width=2),
    ))
    fig_hero.add_trace(go.Scatter(
        x=t, y=y_rec, mode="lines", name="Reconstruido (ensamble)",
        line=dict(color=COLOR_RECONSTRUCTED, width=2, dash="dash"),
    ))
    fig_hero.add_annotation(
        x=t[(gap_start + gap_end) // 2], y=max(y_base[gap_start:gap_end]) + 1.5,
        text="Gap reconstruido", showarrow=False,
        font=dict(size=11, color=COLOR_RECONSTRUCTED),
    )
    fig_hero.update_layout(
        template="plotly_white",
        height=220,
        margin=dict(t=10, b=30, l=40, r=20),
        xaxis=dict(showticklabels=False, title=""),
        yaxis=dict(title="Caudal (m³/s)", title_font_size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="center", x=0.5),
        showlegend=True,
    )
    st.plotly_chart(fig_hero, use_container_width=True)

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("#### ¿Cómo funciona?")
        st.markdown(
            """
1. **Suba su dataset** en la barra lateral (Excel o CSV).
2. **Seleccione un modelo** preentrenado o entrene uno nuevo.
3. **Visualice y descargue** la serie reconstruida.

El modelo combina una **red recurrente** (BiLSTM o CNN-BiLSTM), que corrige un
relleno basado en los caudales vecinos y la climatología, con el **método de
árboles** (XGBoost). Ninguno de los dos usa el caudal del día que se reconstruye.
"""
        )

        st.markdown("#### Columnas requeridas")
        cols_df = pd.DataFrame(
            {
                "Columna": [
                    "Fecha_",
                    "prcptcion",
                    "tmp_mdia",
                    "hmd_rel_mdia",
                    "evp_clclada",
                    "rdcion_slar",
                    "Caudal *",
                ],
                "Descripción": [
                    "Fecha (YYYY-MM-DD)",
                    "Precipitación diaria (mm)",
                    "Temperatura media (°C)",
                    "Humedad relativa media (%)",
                    "Evaporación calculada (mm)",
                    "Radiación solar (cal/cm²)",
                    "Caudal medio diario (m³/s)",
                ],
            }
        )
        st.dataframe(cols_df, hide_index=True, use_container_width=True)
        st.caption(
            "* La columna de caudal se detecta automáticamente: "
            "acepta `Caudal (m^3/s)`, `m^3/s`, `Caudal`, u otra variante."
        )

    with col_right:
        st.markdown("#### Modelos disponibles")
        for nombre, info in ESTACIONES.items():
            nse_txt = f"NSE {info['nse']} ({info['nse_mejor']})"
            st.markdown(
                f"**{nombre}**  \n"
                f":material/location_on: {info['descripcion']} | {nse_txt}"
            )
        st.markdown("---")
        st.markdown(
            "#### Entrenar para otra estación\n"
            "Si su dataset corresponde a una estación diferente, "
            "seleccione *Entrenar nuevo modelo* en la barra lateral. "
            "Se entrena una red v4.2 con sus datos y se combina con el método de "
            "árboles. La validación oculta días observados, así que el NSE que "
            "reporta es honesto."
        )

    st.markdown("---")
    with st.expander("Cómo funciona el modelo final", expanded=False):
        col_arch, col_hp = st.columns(2)
        with col_arch:
            st.markdown(
                f"""
**1. Relleno sin fuga.** Para cada día faltante se arma una ventana de {TOTAL_LEN} días
({WINDOW} antes, el día y {HORIZON} después). El caudal del día que se reconstruye **nunca**
entra en la ventana. Los días sin caudal se rellenan con la climatología más la anomalía
de los caudales observados más cercanos, que se desvanece con la distancia (15 días).

**2. Corrección con la red.** La red recibe 15 canales: el caudal rellenado, la lluvia,
temperatura, humedad, evaporación, radiación, cuatro variables de calendario, una
máscara (observado u oculto), la lluvia acumulada de 7 y 30 días y la distancia al
dato observado anterior y siguiente. Predice cuánto corregir el relleno.

**3. Ensamble con árboles.** Un XGBoost dentro de `IterativeImputer` estima el mismo
día con rezagos y adelantos de caudal calculados sobre la serie con sus vacíos. La
predicción final combina la red y los árboles.
"""
            )
        with col_hp:
            st.markdown(
                """
**Validación (sin fuga):** días ocultos al azar en toda la serie, en 10 particiones;
cada día se evalúa una sola vez y el modelo nunca ve su caudal.

| Estación | NSE días aislados | Con condición |
|---|---|---|
| Buga | 0,49 | 0,74 en 2016–2018 |
| Santander de Quilichao | 0,66 | 0,74 sin picos aislados |
| Totoró | 0,78 | 0,79 sin picos aislados |

En vacíos de hasta 3 días el NSE es 0,48–0,71 y en vacíos de hasta 100 días
0,10–0,30. Los NSE de 0,96–0,99 de la versión v1.0 tenían fuga de datos y no son
válidos.

Detalle completo en la carpeta `dl_v4_2/` del repositorio.
"""
            )

    with st.expander("Arquitectura final por estación", expanded=True):
        render_arquitectura()

    with st.expander("¿Cómo funciona el entrenamiento con un dataset nuevo?", expanded=False):
        st.markdown(
            f"""
Cuando selecciona *Entrenar nuevo modelo*, la herramienta ejecuta el mismo método con sus datos:

**1. Preprocesamiento.** Se imputan las variables climáticas faltantes con el promedio
histórico por día del año, se completa el calendario diario y se calculan las
variables de calendario y la lluvia acumulada.

**2. Validación.** Se ocultan dos grupos distintos de días observados, cada uno de
alrededor del 10 %, en bloques de 1 a 3 días: uno decide cuándo detener el entrenamiento
(parada temprana) y el otro solo mide el desempeño (prueba). Ninguno se usa para
entrenar y su caudal no entra en ninguna ventana.

**3. Entrenamiento.** La red se entrena con los demás días observados, cada uno con
tres tipos de ocultamiento (solo el día, un bloque de 2 a 23 días y días dispersos),
para que aprenda a reconstruir vacíos de distinto largo.

**4. Evaluación.** Se reconstruyen los días de prueba y se calcula el NSE, el KGE y el
MAE de la red, de los árboles y del ensamble. Es una estimación honesta del error.

**5. Reconstrucción.** Se reconstruyen los vacíos internos de hasta {umbral_gap} días con el
ensamble 50 % red + 50 % árboles. Los caudales observados no se modifican.
"""
        )


# ── Sin archivo: pagina de bienvenida ────────────────────────────────────────

if archivo is None:
    render_portada()
    st.stop()

# ── Lectura del dataset ──────────────────────────────────────────────────────

try:
    if archivo.name.endswith(".csv"):
        df_raw = pd.read_csv(archivo)
    else:
        xls = pd.ExcelFile(archivo)
        sheet_names = xls.sheet_names
        if "Data" in sheet_names:
            default_sheet = "Data"
        else:
            default_sheet = sheet_names[0]
        if len(sheet_names) > 1:
            with st.sidebar:
                selected_sheet = st.selectbox(
                    "Hoja del Excel",
                    sheet_names,
                    index=sheet_names.index(default_sheet),
                )
        else:
            selected_sheet = default_sheet
        df_raw = pd.read_excel(xls, sheet_name=selected_sheet)
except Exception as e:
    st.error(f"Error al leer el archivo: {e}")
    st.stop()

# ── Estandarizar columnas ───────────────────────────────────────────────────

df_raw, col_caudal_original = estandarizar_columnas(df_raw)

if TARGET_STD not in df_raw.columns:
    st.error(
        "No se encontró una columna de caudal en el dataset.\n\n"
        "Se buscaron variantes como: `Caudal (m^3/s)`, `m^3/s`, `Caudal`, `Q`.\n\n"
        f"**Columnas encontradas:** {', '.join(df_raw.columns.tolist())}"
    )
    st.stop()

if col_caudal_original and col_caudal_original != TARGET_STD:
    st.info(
        f"Columna de caudal detectada: **{col_caudal_original}** "
        f"(estandarizada a `{TARGET_STD}`)"
    )

faltantes_clima = [c for c in COLUMNAS_CLIMA if c not in df_raw.columns]
if "Fecha_" not in df_raw.columns:
    faltantes_clima.insert(0, "Fecha_")

if faltantes_clima:
    st.error(
        f"Columnas faltantes: **{', '.join(faltantes_clima)}**\n\n"
        "El dataset debe contener las columnas climáticas requeridas."
    )
    st.stop()

# ── Entrenamiento en segundo plano ───────────────────────────────────────────
# El entrenamiento corre en un hilo aparte para que una reconexión del navegador (frecuente en
# la nube gratuita durante cálculos largos) no lo interrumpa: la página solo consulta su avance.
def entrenar_en_segundo_plano(estado, serie_e, arquitectura, epochs_e, batch_e, hp_xgb):
    """Entrena la red, valida en los días de prueba y ajusta los árboles. No usa funciones de
    Streamlit (corre fuera del hilo de la página); escribe el avance y el resultado en `estado`."""
    try:
        class _Avance(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                estado.update(pct=min((epoch + 1) / epochs_e, 1.0),
                              texto=f"Época {epoch + 1}/{epochs_e} | loss: {logs.get('loss', 0):.5f} | "
                                    f"parada temprana: {logs.get('val_loss', 0):.5f}")

        estado.update(pct=0.0, texto="Construyendo secuencias de entrenamiento...")
        model, esc, mascaras, historia = M.entrenar_red(serie_e, arquitectura, epochs=epochs_e,
                                                        batch_size=batch_e, callbacks=[_Avance()])
        # Métricas SOLO en los días de prueba: separados de los de parada temprana y ocultos
        # (junto con estos) en todas las entradas de la red y de los árboles.
        estado.update(pct=1.0, texto="Red entrenada. Validando con los días de prueba...")
        ocultos = mascaras["ocultos"]
        p_arb_val = M.prediccion_arboles(serie_e, hp_xgb, ocultos=ocultos)
        i_val = serie_e.idx_obs[mascaras["prueba"][serie_e.idx_obs]]
        p_red_val, _ = M.predecir_red(serie_e, model, esc, i_val, ocultos=ocultos)
        dist_val = M.distancia_observado(serie_e, i_val, ocultos=ocultos)
        p_ens_val = M.combinar(p_red_val, p_arb_val[i_val], dist_val, "promedio")
        obs_val = serie_e.caudal[i_val]
        filas = []
        for nombre, p in [("Ensamble 50/50 (modelo final)", p_ens_val), ("Red v4.2 sola", p_red_val),
                          ("Árboles sin fuga", p_arb_val[i_val])]:
            m = M.metricas(obs_val, M.a_m3s(p))
            filas.append({"Método": nombre, "NSE": m["NSE"], "KGE": m["KGE"],
                          "MAE (m³/s)": m["MAE"], "Días": m["n"]})
        estado.update(texto="Ajustando los árboles con todos los días para la reconstrucción...")
        p_arb = M.prediccion_arboles(serie_e, hp_xgb)          # reconstrucción: todos los observados
        estado["resultado"] = dict(modelo_nuevo=model, esc_nuevo=esc, p_arboles_nuevo=p_arb,
                                   metricas_nuevo=filas, historia_nuevo=historia)
        estado["texto"] = "Entrenamiento completado"
    except Exception:
        estado["error"] = traceback.format_exc()
    finally:
        estado["terminado"] = True


# ── Preprocesamiento ─────────────────────────────────────────────────────────

with st.spinner("Preprocesando datos..."):
    try:
        df_full = M.preparar_serie(df_raw)
    except Exception as e:
        st.error(f"Error al preparar los datos: {e}")
        st.stop()

n_total = len(df_full)
n_obs = df_full[TARGET_STD].notna().sum()
n_faltante = df_full[TARGET_STD].isna().sum()
pct_faltante = n_faltante / n_total * 100

# ── Tabs principales ─────────────────────────────────────────────────────────

tab_inicio, tab_resumen, tab_reconstruccion, tab_datos = st.tabs(
    [
        ":material/home: Inicio",
        ":material/bar_chart: Resumen",
        ":material/construction: Reconstrucción",
        ":material/table_chart: Datos",
    ]
)

with tab_inicio:
    render_portada()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: RESUMEN
# ══════════════════════════════════════════════════════════════════════════════

with tab_resumen:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", f"{n_total:,}")
    c2.metric("Observados", f"{n_obs:,}")
    c3.metric("Faltantes", f"{n_faltante:,}")
    c4.metric("% Faltante", f"{pct_faltante:.1f}%")

    st.markdown("")

    fig_raw = go.Figure()
    fig_raw.add_trace(
        go.Scatter(
            x=df_full.index,
            y=df_full[TARGET_STD],
            mode="lines",
            name="Caudal observado",
            line=dict(color=COLOR_OBSERVED, width=1),
        )
    )
    fig_raw.update_layout(
        title="Serie de caudal original",
        xaxis_title="Fecha",
        yaxis_title="Caudal (m³/s)",
        template="plotly_white",
        height=380,
        margin=dict(t=40, b=40, l=60, r=20),
        hovermode="x unified",
    )
    st.plotly_chart(fig_raw, use_container_width=True)

    if n_faltante > 0:
        caudal_orig = df_full[TARGET_STD]
        is_gap = caudal_orig.isna()
        gap_groups = is_gap.ne(is_gap.shift()).cumsum()
        gap_only = gap_groups[is_gap]

        if len(gap_only) > 0:
            gap_sizes = gap_only.value_counts().sort_index()
            gap_lengths = gap_sizes.values

            n_gaps_rec = int(np.sum(gap_lengths <= umbral_gap))
            n_gaps_nrec = int(np.sum(gap_lengths > umbral_gap))
            dias_rec = int(np.sum(gap_lengths[gap_lengths <= umbral_gap]))
            dias_nrec = int(np.sum(gap_lengths[gap_lengths > umbral_gap]))

            st.markdown("##### Análisis de gaps")
            g1, g2, g3, g4, g5 = st.columns(5)
            g1.metric("Total gaps", f"{len(gap_lengths):,}")
            g2.metric(f"Gaps ≤{umbral_gap}d", f"{n_gaps_rec:,}", delta=f"{dias_rec:,} días")
            g3.metric(f"Gaps >{umbral_gap}d", f"{n_gaps_nrec:,}", delta=f"{dias_nrec:,} días", delta_color="inverse")
            g4.metric("Longitud máx.", f"{np.max(gap_lengths):,} d")
            g5.metric("Total faltantes", f"{n_faltante:,} d", delta=f"{pct_faltante:.1f}%", delta_color="inverse")

            fig_hist = go.Figure()
            gaps_rec_arr = gap_lengths[gap_lengths <= umbral_gap]
            gaps_nrec_arr = gap_lengths[gap_lengths > umbral_gap]

            if len(gaps_rec_arr) > 0:
                fig_hist.add_trace(
                    go.Histogram(
                        x=gaps_rec_arr,
                        nbinsx=20,
                        marker_color=COLOR_OBSERVED,
                        opacity=0.8,
                        name=f"Reconstruibles (≤{umbral_gap}d)",
                    )
                )
            if len(gaps_nrec_arr) > 0:
                fig_hist.add_trace(
                    go.Histogram(
                        x=gaps_nrec_arr,
                        nbinsx=10,
                        marker_color="#aaaaaa",
                        opacity=0.6,
                        name=f"No reconstruibles (>{umbral_gap}d)",
                    )
                )

            fig_hist.add_vline(
                x=umbral_gap,
                line_dash="dash",
                line_color=COLOR_RECONSTRUCTED,
                annotation_text=f"Umbral: {umbral_gap}d",
                annotation_position="top right",
            )
            fig_hist.update_layout(
                title="Distribución de longitud de gaps",
                xaxis_title="Longitud (días)",
                yaxis_title="Frecuencia",
                template="plotly_white",
                height=300,
                margin=dict(t=40, b=40, l=60, r=20),
                barmode="overlay",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    with st.expander("Vista previa del dataset"):
        st.dataframe(df_full.head(30), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: RECONSTRUCCION
# ══════════════════════════════════════════════════════════════════════════════

with tab_reconstruccion:
    if n_faltante == 0:
        st.success("El dataset no tiene datos faltantes. No se requiere reconstrucción.")
    else:
        serie = M.Serie(df_full)
        clave_datos = (getattr(archivo, "name", ""), getattr(archivo, "size", 0), len(df_full))
        df_final = None

        if modelo_opcion == "Modelo preentrenado":
            with st.spinner(f"Cargando el modelo final de {estacion}..."):
                model, esc = cargar_modelo_preentrenado(estacion)
            if model is None:
                st.error(f"No se encontró el modelo para {estacion}. Seleccione 'Entrenar nuevo modelo'.")
                st.stop()

            dif = M.prueba_no_fuga(serie, esc, n=100)
            st.success(
                f"Modelo final cargado: **{info_est['arquitectura']} v4.2 ({estacion})** en "
                f"{NOMBRE_METODO[info_est['metodo']]} · prueba de no fuga: cambio de {dif:.6f} en la entrada "
                f"al alterar el caudal del día evaluado (debe ser 0)."
            )
            st.caption(
                f"NSE de la tesis en {estacion} (días aislados): **{info_est['nse']}** con toda la serie · "
                f"con condición: **{info_est['nse_mejor']}**. Ese valor solo aplica a datos de {estacion}; "
                "el NSE con sus datos está en la validación de abajo."
            )

            # Aviso de rango: datos fuera del rango con que se entrenó la red
            rango = pd.DataFrame(M.fuera_de_rango(serie, esc))
            fuera = rango[rango["% de días fuera del rango"] > 1.0] if len(rango) else rango
            if len(fuera):
                st.warning(
                    f"**Sus datos se salen del rango con que se entrenó la red de {estacion}** en: "
                    + ", ".join(f"{r['Variable']} ({r['% de días fuera del rango']:.0f} % de los días)"
                                for _, r in fuera.iterrows())
                    + ". La red extrapola fuera de ese rango y puede equivocarse. Si sus datos no son de "
                    f"{estacion}, use **Entrenar nuevo modelo**.",
                    icon=":material/warning:",
                )
            with st.expander("Rango de los datos frente al entrenamiento de la red"):
                st.dataframe(rango.style.format({"% de días fuera del rango": "{:.1f}"}), hide_index=True,
                             use_container_width=True)
                st.caption("Se considera fuera de rango un valor más de 5 % por debajo del mínimo o por "
                           "encima del máximo del entrenamiento (en escala normalizada).")

            clave = ("arboles", estacion) + clave_datos
            if st.session_state.get("clave_arboles") != clave:
                with st.spinner("Calculando el componente de árboles (XGBoost)..."):
                    st.session_state["p_arboles"] = M.prediccion_arboles(serie, info_est["hp_xgb"])
                    st.session_state["clave_arboles"] = clave
            with st.spinner("Reconstruyendo vacíos con el ensamble..."):
                df_final = M.reconstruir(serie, model, esc, info_est["hp_xgb"], info_est["metodo"],
                                         umbral_gap, p_ml=st.session_state["p_arboles"])

            # Validación del modelo preentrenado con los datos cargados
            st.markdown("##### Validación con sus datos (días observados ocultos)")
            clave_val = ("validacion", estacion) + clave_datos
            if st.session_state.get("clave_val_pre") != clave_val:
                if st.button("Validar el modelo con mis datos", icon=":material/fact_check:",
                             help="Oculta ~10 % de sus días observados, los reconstruye y compara con lo medido. "
                                  "Tarda alrededor de un minuto (se reajustan los árboles)."):
                    with st.spinner("Validando con sus datos..."):
                        st.session_state["metricas_pre"] = M.validar_en_datos(serie, model, esc, info_est["hp_xgb"],
                                                                              info_est["metodo"])
                        st.session_state["clave_val_pre"] = clave_val
                else:
                    st.caption("Recomendado si sus datos no son de la estación seleccionada: muestra qué tan bien "
                               "reconstruye el modelo en su serie.")
            if st.session_state.get("clave_val_pre") == clave_val:
                filas_pre = st.session_state["metricas_pre"]
                if filas_pre:
                    st.dataframe(tabla_metricas(filas_pre), use_container_width=True)
                    nse_ens = filas_pre[0]["NSE"]
                    st.caption("Días ocultos en bloques de 1 a 3 días (~10 % de los observados), ocultos en todas "
                               "las entradas. La red no se reentrena; los árboles sí, sin esos días.")
                    if np.isfinite(nse_ens) and nse_ens < 0.5:
                        st.warning(f"El NSE del ensamble con sus datos es {nse_ens:.2f}. Considere **Entrenar "
                                   "nuevo modelo** con su estación.", icon=":material/warning:")
                else:
                    st.info("No hay suficientes días observados para validar.")

        elif modelo_opcion == "Entrenar nuevo modelo":
            st.info(
                "Entrenar una red en la nube gratuita de Streamlit tarda varios minutos y puede activar el "
                "aviso *Your app has been throttled* (CPU limitada temporalmente). Es un límite de la "
                "plataforma, no un error: el entrenamiento sigue, solo más lento. Para Buga, Santander o "
                "Totoró use el **Modelo preentrenado**, que no entrena nada.",
                icon=":material/info:",
            )
            tarea = st.session_state.get("tarea_entrenamiento")
            en_curso = tarea is not None and not tarea["estado"].get("terminado")
            if st.button("Entrenar modelo", type="primary", use_container_width=True,
                         icon=":material/rocket_launch:", disabled=en_curso):
                estado = {"pct": 0.0, "texto": "Iniciando...", "terminado": False}
                hilo = threading.Thread(target=entrenar_en_segundo_plano, daemon=True,
                                        args=(estado, M.Serie(df_full), arquitectura_nueva, epochs,
                                              batch_size, _HP_XGB_CAUCA))
                hilo.start()
                tarea = {"estado": estado, "clave": clave_datos}
                st.session_state["tarea_entrenamiento"] = tarea
                en_curso = True

            if en_curso and tarea["clave"] == clave_datos:
                @st.fragment(run_every=2)
                def _mostrar_avance():
                    e = st.session_state["tarea_entrenamiento"]["estado"]
                    st.progress(float(e.get("pct", 0.0)), text=e.get("texto", ""))
                    st.caption("El entrenamiento sigue en el servidor aunque la página se reconecte; "
                               "no cierre la pestaña.")
                    if e.get("terminado"):
                        st.rerun()
                _mostrar_avance()
                st.stop()

            # Al terminar, se copian los resultados del hilo a la sesión (una sola vez)
            if tarea is not None and tarea["estado"].get("terminado") and tarea["clave"] == clave_datos:
                if "error" in tarea["estado"]:
                    st.error("El entrenamiento falló. Detalle técnico:")
                    st.code(tarea["estado"]["error"])
                elif not tarea.get("copiado"):
                    tarea["copiado"] = True
                    st.session_state.update(**tarea["estado"]["resultado"], clave_nuevo=tarea["clave"])

            if st.session_state.get("clave_nuevo") == clave_datos and "modelo_nuevo" in st.session_state:
                st.markdown("##### Validación sin fuga (días observados ocultos)")
                st.dataframe(tabla_metricas(st.session_state["metricas_nuevo"]), use_container_width=True)
                st.caption("Métricas sobre los días de prueba (≈10 % de los observados, en bloques de 1 a 3 "
                           "días). Otro ≈10 %, distinto, decidió cuándo detener el entrenamiento. Ambos grupos "
                           "se ocultaron en todas las entradas: ni el entrenamiento ni la parada usaron el "
                           "caudal de los días de prueba.")
                h = st.session_state["historia_nuevo"]
                best = int(np.argmin(h["val_loss"])) + 1
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(y=h["loss"], mode="lines", name="Entrenamiento",
                                              line=dict(color=COLOR_OBSERVED)))
                fig_loss.add_trace(go.Scatter(y=h["val_loss"], mode="lines", name="Parada temprana",
                                              line=dict(color=COLOR_RECONSTRUCTED)))
                fig_loss.add_vline(x=best - 1, line_dash="dash", line_color="green", annotation_text=f"Mejor: {best}")
                fig_loss.update_layout(title="Curva de entrenamiento", xaxis_title="Época",
                                       yaxis_title="MSE (corrección escalada)", template="plotly_white",
                                       height=300, margin=dict(t=40, b=40, l=60, r=20))
                st.plotly_chart(fig_loss, use_container_width=True)
                with st.spinner("Reconstruyendo vacíos con el ensamble..."):
                    df_final = M.reconstruir(serie, st.session_state["modelo_nuevo"], st.session_state["esc_nuevo"],
                                             _HP_XGB_CAUCA, "promedio", umbral_gap,
                                             p_ml=st.session_state["p_arboles_nuevo"])

        if df_final is None:
            st.info("Presione el botón para entrenar el modelo.")
            st.stop()

        obs_mask = df_final["Fuente"] == "Observado"
        rec_mask = df_final["Fuente"].str.startswith("Reconstruido")
        nrec_mask = df_final["Fuente"].str.startswith("No recon")

        n_obs_f = obs_mask.sum()
        n_rec_f = rec_mask.sum()
        n_nrec_f = nrec_mask.sum()

        # ── Metricas ─────────────────────────────────────────────────────────

        m1, m2, m3 = st.columns(3)
        m1.metric("Observados", f"{n_obs_f:,}")
        m2.metric("Reconstruidos", f"{n_rec_f:,}", delta=f"{n_rec_f / n_total * 100:.1f}%")
        m3.metric(
            "No reconstruidos",
            f"{n_nrec_f:,}",
            delta=f"gap >{umbral_gap}d",
            delta_color="inverse",
        )

        cobertura = (n_obs_f + n_rec_f) / n_total * 100
        st.progress(cobertura / 100, text=f"Cobertura total: {cobertura:.1f}%")

        # ── Grafico reconstruido ─────────────────────────────────────────────

        fig = go.Figure()

        q_obs = df_final["Caudal_m3s"].where(obs_mask)
        q_rec = df_final["Caudal_m3s"].where(rec_mask)

        fig.add_trace(
            go.Scatter(
                x=df_final.index,
                y=q_obs,
                mode="lines",
                name=f"Observado ({n_obs_f:,}d)",
                line=dict(color=COLOR_OBSERVED, width=1),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_final.index,
                y=q_rec,
                mode="lines",
                name=f"Reconstruido ({n_rec_f:,}d)",
                line=dict(color=COLOR_RECONSTRUCTED, width=1.5),
            )
        )

        in_gap = False
        gap_ini = None
        for fecha, flag in nrec_mask.items():
            if flag and not in_gap:
                gap_ini = fecha
                in_gap = True
            elif not flag and in_gap:
                fig.add_vrect(
                    x0=gap_ini,
                    x1=fecha,
                    fillcolor="lightgray",
                    opacity=0.35,
                    layer="below",
                    line_width=0,
                )
                in_gap = False
        if in_gap and gap_ini is not None:
            fig.add_vrect(
                x0=gap_ini,
                x1=df_final.index[-1],
                fillcolor="lightgray",
                opacity=0.35,
                layer="below",
                line_width=0,
            )

        fig.update_layout(
            title="Serie de caudal reconstruida",
            xaxis_title="Fecha",
            yaxis_title="Caudal (m³/s)",
            template="plotly_white",
            height=450,
            margin=dict(t=50, b=50, l=60, r=20),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
            hovermode="x unified",
        )

        st.plotly_chart(fig, use_container_width=True)

        # ── Estadisticas comparativas ────────────────────────────────────────

        st.markdown("##### Serie sin reconstrucción vs con reconstrucción")

        q_sin = df_final.loc[obs_mask, "Caudal_m3s"].dropna()
        q_con = df_final.loc[obs_mask | rec_mask, "Caudal_m3s"].dropna()

        if len(q_con) > 0:
            def serie_stats(s):
                return [
                    len(s),
                    s.mean(),
                    s.std(),
                    s.min(),
                    s.quantile(0.25),
                    s.median(),
                    s.quantile(0.75),
                    s.max(),
                ]

            stats = pd.DataFrame(
                {
                    "Sin reconstrucción": serie_stats(q_sin),
                    "Con reconstrucción": serie_stats(q_con),
                },
                index=[
                    "N (días)",
                    "Media",
                    "Desv. Est.",
                    "Mínimo",
                    "Q25",
                    "Mediana",
                    "Q75",
                    "Máximo",
                ],
            )
            stats.iloc[0] = stats.iloc[0].astype(int)
            stats.iloc[1:] = stats.iloc[1:].round(3)

            col_t, col_b = st.columns(2)
            with col_t:
                st.dataframe(stats, use_container_width=True)
            with col_b:
                fig_box = go.Figure()
                fig_box.add_trace(
                    go.Box(
                        y=q_sin,
                        name=f"Sin reconstrucción ({len(q_sin):,}d)",
                        marker_color=COLOR_OBSERVED,
                    )
                )
                fig_box.add_trace(
                    go.Box(
                        y=q_con,
                        name=f"Con reconstrucción ({len(q_con):,}d)",
                        marker_color="#2ca02c",
                    )
                )
                fig_box.update_layout(
                    yaxis_title="Caudal (m³/s)",
                    template="plotly_white",
                    height=380,
                    margin=dict(t=20, b=40, l=60, r=20),
                    showlegend=False,
                )
                st.plotly_chart(fig_box, use_container_width=True)

        st.session_state["df_final"] = df_final

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: DATOS
# ══════════════════════════════════════════════════════════════════════════════

with tab_datos:
    if "df_final" not in st.session_state:
        st.info("Ejecute la reconstrucción primero (pestaña Reconstrucción).")
    else:
        df_final = st.session_state["df_final"]
        df_display = df_final.copy()
        df_display.index = df_display.index.strftime("%Y-%m-%d")

        rec_mask_d = df_display["Fuente"].str.startswith("Reconstruido")

        sub_tab1, sub_tab2 = st.tabs(["Solo reconstruidos", "Serie completa"])

        with sub_tab1:
            df_rec_only = df_display[rec_mask_d]
            st.dataframe(df_rec_only, use_container_width=True, height=450)

        with sub_tab2:
            st.dataframe(df_display, use_container_width=True, height=450)

        st.markdown("")
        st.markdown("##### Descargar resultados")
        dl1, dl2, _ = st.columns([1, 1, 2])

        with dl1:
            buf_csv = io.BytesIO()
            df_final.to_csv(buf_csv, encoding="utf-8-sig")
            st.download_button(
                label="Descargar CSV",
                data=buf_csv.getvalue(),
                file_name="caudal_reconstruido.csv",
                mime="text/csv",
                use_container_width=True,
                icon=":material/download:",
            )

        with dl2:
            buf_xlsx = io.BytesIO()
            with pd.ExcelWriter(buf_xlsx, engine="openpyxl") as writer:
                df_final.to_excel(writer, sheet_name="Serie_Completa")
                df_final[df_final["Fuente"].str.startswith("Reconstruido")].to_excel(
                    writer, sheet_name="Solo_Reconstruidos"
                )
            st.download_button(
                label="Descargar Excel",
                data=buf_xlsx.getvalue(),
                file_name="caudal_reconstruido.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                icon=":material/download:",
            )

# ── Footer ───────────────────────────────────────────────────────────────────

st.divider()
st.caption(
    "**Red v4.2 + árboles** | Reconstrucción de series de caudal diario | "
    "Proyecto Aplicado de Maestría — 2026"
)
