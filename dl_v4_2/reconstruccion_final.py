"""
═══════════════════════════════════════════════════════════════════════════════
RECONSTRUCCIÓN FINAL DE CAUDAL — red v4.2, método de árboles y ensamble
═══════════════════════════════════════════════════════════════════════════════
Qué hace
  Reconstruye los vacíos reales de la serie diaria de caudal de una estación con el
  método que mejor resultó en la validación cruzada de ESA estación
  (validacion_cruzada_ensamble.py), y exporta la serie final con trazabilidad.

Qué reúne (lo que funcionó en las estaciones)
  De la v4 (desarrollada y probada primero en Buga):
    · Regla de no fuga: el caudal del día t nunca entra en su propia ventana.
    · Canal de máscara (observado/oculto) y lluvia antecedente P_7d y P_30d.
    · Objetivo residual: la red predice la corrección sobre el relleno base.
    · Entrenamiento con tres modos de ocultamiento (solo t, bloque, disperso).
    · Selección de arquitectura con el criterio v4-7 (4 divisiones, 3 experimentos):
      Buga → BiLSTM · Santander → CNN-BiLSTM · Totoró → CNN-BiLSTM.
  De la v4.2 (vacíos largos, Totoró y Santander):
    · Relleno amortiguado hacia la climatología (GRU-D/BRITS) y canales de distancia.
    · Calendario diario continuo (sin saltos de fecha).
    · Umbral de reconstrucción por estación (Santander 30 días; Buga y Totoró 100).
  De la validación con el protocolo del notebook de árboles (Santander):
    · Ensamble 50 % red + 50 % árboles (XGBoost estricto): el más consistente en Santander.

Regla de decisión (fijada ANTES de ver los resultados de Buga y Totoró)
  Candidatos: ensamble promedio simple, ensamble selección por distancia, red v4.2 sola,
  ML estricto, interpolación lineal y relleno amortiguado. Se elige el de mayor NSE
  medio en E1, E2 y E3 de validacion_cruzada_{E1,E2,E3}_{ESTACION}.xlsx.
  Se excluyen: "ML notebook" (sus rezagos dejan pasar el caudal de días ocultos) y
  "pesos por distancia" (requiere estimar pesos y no superó al promedio simple).
  Si no existen los archivos de validación se usa el ensamble promedio simple.

Por qué no hay fuga de datos
  · Solo se reconstruyen días SIN caudal observado: no existe un valor que pueda filtrarse.
  · La decisión del método se toma con la validación cruzada (días observados ocultos),
    nunca con los días reconstruidos.
  · La red final se entrena con días observados; su EarlyStopping usa un 10 % de días
    observados ocultos en todas las entradas (no se usan para ajustar pesos).
  · El método de árboles calcula sus rezagos con la serie real, donde los días del vacío
    ya son NaN (equivale al "ML estricto").
  · El script comprueba al final que ningún valor observado cambió y que solo se
    escribieron días que eran vacíos reales.

Uso (desde la carpeta DL_v4)
  python reconstruccion_final.py Santander
  python reconstruccion_final.py Buga
  python reconstruccion_final.py Totoro
  python reconstruccion_final.py Buga --rapido      # prueba con 2 épocas

Salidas (en la carpeta de la estación)
  {ESTACION}_caudal_reconstruccion_final.xlsx  → hojas: Serie, Decision, Vacios
  fig_reconstruccion_final_{ESTACION}.png
  modelo_final_{ARQ}_{ESTACION}.keras
═══════════════════════════════════════════════════════════════════════════════
"""
import os, sys, json, glob, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd

if len(sys.argv) < 2:
    sys.exit("Uso: python reconstruccion_final.py <Buga|Santander|Totoro> [--rapido]")
CARPETA = sys.argv[1]
RAPIDO = "--rapido" in sys.argv
EPOCHS = 2 if RAPIDO else 200
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(BASE, CARPETA))

# ── 1. Datos, constructor v4.2 y líneas base del notebook de la estación ───────
NOTEBOOK = sorted(glob.glob("*DL_v4_2_*.ipynb"))[0]
nb = json.load(open(NOTEBOOK, encoding="utf-8"))
g = {}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if "PASO 7 — Entrenamiento y validación" in s:
        break
    s = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!")))
    exec(compile(s, NOTEBOOK, "exec"), g)          # incluye la prueba de no fuga (assert)

import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from xgboost import XGBRegressor
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

ESTACION = g["ESTACION"]
N, IDX_OBS, OBS, QLOG = g["N_DIAS"], g["IDX_OBS"], g["OBS"], g["QLOG"]
FECHAS, CAUDAL, W, H = g["FECHAS"], g["CAUDAL"], g["WINDOW"], g["HORIZON"]
UMBRAL = int(g["UMBRAL_RECON_V42"])
ARQ = {"Buga": "BiLSTM_v2", "Santander": "CNN_BiLSTM_v2", "Totoro": "CNN_BiLSTM_v2"}.get(ESTACION, "CNN_BiLSTM_v2")
print(f"\nEstación: {ESTACION} | notebook: {NOTEBOOK} | red: {ARQ} | umbral: {UMBRAL} días", flush=True)

# ── 2. Decisión del método con la validación cruzada de la estación ──────────
NOMBRE_RED = f"{ARQ} v4.2"
CANDIDATOS = ["Ensamble: promedio simple", "Ensamble: selección por distancia", NOMBRE_RED,
              "ML estricto", "Interpolación lineal", "Relleno amortiguado (sin red)"]
tablas = {}
for e in ["E1", "E2", "E3"]:
    f = f"validacion_cruzada_{e}_{ESTACION}.xlsx"
    if not os.path.exists(f):                       # también en ../resultados (estructura del repositorio)
        f = os.path.join("..", "resultados", f)
    if os.path.exists(f):
        tablas[e] = pd.read_excel(f, sheet_name="Resumen", index_col=0)["NSE"]
if len(tablas) == 3:
    decision = pd.DataFrame(tablas).reindex(CANDIDATOS)
    decision["NSE medio (E1, E2, E3)"] = decision[["E1", "E2", "E3"]].mean(axis=1)
    decision = decision.sort_values("NSE medio (E1, E2, E3)", ascending=False)
    METODO = decision.index[0]
    origen_decision = "validación cruzada de la estación (protocolo del notebook de árboles)"
else:
    decision = pd.DataFrame({"nota": ["No hay archivos de validación cruzada completos"]})
    METODO = "Ensamble: promedio simple"
    origen_decision = "por defecto (faltan validacion_cruzada_E1/E2/E3); validado en Santander"
print("\nDecisión del método:")
print(decision.round(4).to_string())
print(f"→ Método elegido: {METODO}  [{origen_decision}]", flush=True)

# ── 3. Vacíos reales a reconstruir ──────────────────────────────────────────
# Solo vacíos INTERNOS (con caudal observado antes y después), de hasta UMBRAL días,
# y con ventana completa. Los vacíos al inicio o al final de la serie no se reconstruyen.
falt = np.isnan(CAUDAL)
vacios = []
i = 0
while i < N:
    if falt[i]:
        j = i
        while j < N and falt[j]:
            j += 1
        interno = i > 0 and j < N and OBS[:i].any() and OBS[j:].any()
        vacios.append(dict(inicio=i, fin=j - 1, largo=j - i, interno=interno))
        i = j
    else:
        i += 1
a_reconstruir = np.zeros(N, bool)
for v in vacios:
    v["reconstruido"] = v["interno"] and v["largo"] <= UMBRAL
    v["motivo"] = ("reconstruido" if v["reconstruido"] else
                   "vacío al inicio/final de la serie" if not v["interno"] else f"más largo que {UMBRAL} días")
    if v["reconstruido"]:
        a_reconstruir[v["inicio"]:v["fin"] + 1] = True
a_reconstruir[:W] = False; a_reconstruir[N - H:] = False      # ventana completa
IDX_REC = np.where(a_reconstruir)[0]
assert not OBS[IDX_REC].any(), "Solo se reconstruyen días sin caudal observado"
print(f"\nDías a reconstruir: {len(IDX_REC)} en {sum(v['reconstruido'] for v in vacios)} vacíos "
      f"(de {len(vacios)} vacíos reales)", flush=True)

# Distancia al caudal observado más cercano (para el ensamble por distancia y la trazabilidad)
pv = np.where(OBS)[0]
jj = np.searchsorted(pv, IDX_REC)
DIST = np.minimum(np.where(jj > 0, IDX_REC - pv[np.clip(jj - 1, 0, len(pv) - 1)], 10**6),
                  np.where(jj < len(pv), pv[np.clip(jj, 0, len(pv) - 1)] - IDX_REC, 10**6))

# ── 4. Predicciones de cada componente ──────────────────────────────────────
sx = MinMaxScaler().fit(g["ARR"]); sp = MinMaxScaler().fit(g["PEXT"])
g["fijar_climatologia"](N)                         # climatología con todos los observados
p = {}
p["Interpolación lineal"] = g["interpolacion_ventana"](IDX_REC)
X_rec, b_rec = g["construir_secuencias_v4"](IDX_REC, sx, sp)
p["Relleno amortiguado (sin red)"] = b_rec

# La red y el método de árboles se calculan siempre: así la serie trae ambas predicciones
# y su dispersión (indicador de incertidumbre), aunque el método elegido use solo uno.
if True:
    rng = np.random.default_rng(2026)
    # EarlyStopping: 10 % de los días observados en bloques de 1–3 días, ocultos en TODAS las entradas
    es_mask = np.zeros(N, bool)
    k = int(IDX_OBS[0])
    while k <= IDX_OBS[-1]:
        largo = int(rng.integers(1, 4))
        if rng.random() < 0.10:
            es_mask[k:k + largo] = True
        k += largo
    es_mask &= OBS
    i_es = IDX_OBS[es_mask[IDX_OBS]]
    i_tr = IDX_OBS[~es_mask[IDX_OBS]]     # los días de EarlyStopping están ocultos en todas las entradas
    r2 = np.random.default_rng(42); Xs, bs, ys = [], [], []
    for modo in g["MODOS_ENTRENAMIENTO"]:
        X_, b_ = g["construir_secuencias_v4"](i_tr, sx, sp, ocultos=es_mask, modo=modo, rng=r2)
        Xs.append(X_); bs.append(b_); ys.append(QLOG[i_tr])
    X_tr, b_tr, yl = np.concatenate(Xs), np.concatenate(bs), np.concatenate(ys)
    sr = MinMaxScaler().fit((yl - b_tr).reshape(-1, 1))
    y_tr = sr.transform((yl - b_tr).reshape(-1, 1)).ravel()
    X_es, b_es = g["construir_secuencias_v4"](i_es, sx, sp, ocultos=es_mask)
    y_es = sr.transform((QLOG[i_es] - b_es).reshape(-1, 1)).ravel()
    hp = g["HP_OPTIMOS"][ARQ]
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(42)
    if ARQ == "CNN_BiLSTM_v2":
        red = g["arquitecturas_v2"][ARQ](X_tr.shape[1:], units=hp["units"], dropout=hp["dropout"],
                                         filters=hp["filters"], kernel_size=hp["kernel_size"],
                                         dense_units=hp["dense_units"])
    else:
        red = g["arquitecturas_v2"][ARQ](X_tr.shape[1:], units=hp["units"], dropout=hp["dropout"],
                                         dense_units=hp["dense_units"])
    red.compile(optimizer=g["Adam"](learning_rate=hp["learning_rate"]), loss="mse")
    t0 = time.time()
    h = red.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=32, validation_data=(X_es, y_es), verbose=0,
                callbacks=[EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True),
                           ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=12, min_lr=1e-6)])
    red.save(f"modelo_final_{ARQ}_{ESTACION}.keras")
    p[NOMBRE_RED] = b_rec + sr.inverse_transform(red.predict(X_rec, batch_size=512, verbose=0).reshape(-1, 1)).ravel()
    print(f"Red final entrenada: {len(h.history['loss'])} épocas, {(time.time() - t0) / 60:.1f} min", flush=True)

# Método de árboles (ML estricto): IterativeImputer(XGBoost) sobre la serie real; los días
# de los vacíos ya son NaN, así que sus rezagos no contienen caudal oculto.
P = g["df_full"]["prcptcion"]
q = pd.Series(CAUDAL, index=FECHAS)
d = g["df_full"][["tmp_mdia", "hmd_rel_mdia", "evp_clclada", "rdcion_slar", "prcptcion",
                  "mes_sin", "mes_cos", "dia_sin", "dia_cos"]].copy()
for l in [1, 2]:               d[f"P_lag{l}"] = P.shift(l)
for v in [3, 7, 30]:           d[f"P_{v}d"] = P.rolling(v).sum()
d["P_max7d"] = P.rolling(7).max()
for l in [1, 2, 3]:            d[f"P_lead{l}"] = P.shift(-l)
for l in [1, 2, 3, 7, 15, 30]: d[f"Q_lag{l}"] = q.shift(l)
for l in [1, 2, 3, 7, 15]:     d[f"Q_lead{l}"] = q.shift(-l)
d["P_x_Qlag1"] = d["prcptcion"] * d["Q_lag1"]
d["evento_lluvia"] = (d["prcptcion"] > 10).astype(int)
d["Q_log"] = QLOG
imp = IterativeImputer(estimator=XGBRegressor(**g["HP_XGB_ML"]), max_iter=5, random_state=42)
p["ML estricto"] = imp.fit_transform(d.values)[IDX_REC, -1]

# Ensambles (en escala log1p, sin pesos ajustados)
p["Ensamble: promedio simple"] = 0.5 * p[NOMBRE_RED] + 0.5 * p["ML estricto"]
p["Ensamble: selección por distancia"] = np.where(DIST <= 1, p["ML estricto"], p[NOMBRE_RED])

# ── 5. Serie final ──────────────────────────────────────────────────────────
a_m3s = lambda v: np.maximum(np.expm1(np.clip(v, 0, 20)), 0)
serie = CAUDAL.copy()
serie[IDX_REC] = a_m3s(p[METODO])
fuente = np.where(OBS, "Observado", "No reconstruido").astype(object)
for v in vacios:
    if not v["reconstruido"]:
        fuente[v["inicio"]:v["fin"] + 1] = f"No reconstruido ({v['motivo']})"
    else:   # días del vacío sin ventana completa (bordes de la serie) quedan sin reconstruir
        fuente[v["inicio"]:v["fin"] + 1] = "No reconstruido (sin ventana completa)"
fuente[IDX_REC] = f"Reconstruido ({METODO})"

# Comprobaciones finales de no fuga / integridad
assert np.allclose(serie[OBS], CAUDAL[OBS]), "Un valor observado cambió"
assert np.array_equal(np.where(~np.isnan(serie) & ~OBS)[0], IDX_REC), "Se escribieron días no previstos"
print("Comprobaciones: valores observados intactos ✓ | solo se escribieron vacíos reales ✓")

df_serie = pd.DataFrame({"Fecha": FECHAS, "Caudal_m3s": serie, "Fuente": fuente})
for nombre in [NOMBRE_RED, "ML estricto", "Interpolación lineal", "Relleno amortiguado (sin red)"]:
    col = np.full(N, np.nan); col[IDX_REC] = a_m3s(p[nombre]); df_serie[f"Pred: {nombre}"] = col
disp = np.full(N, np.nan)
disp[IDX_REC] = np.abs(a_m3s(p[NOMBRE_RED]) - a_m3s(p["ML estricto"]))
df_serie["Dispersión red vs ML (m3/s)"] = disp                 # indicador de incertidumbre
dcol = np.full(N, np.nan); dcol[IDX_REC] = DIST; df_serie["Días al observado más cercano"] = dcol
largo = np.full(N, np.nan)
for v in vacios:
    largo[v["inicio"]:v["fin"] + 1] = v["largo"]
df_serie["Largo del vacío (días)"] = largo

df_vacios = pd.DataFrame([dict(Inicio=FECHAS[v["inicio"]].date(), Fin=FECHAS[v["fin"]].date(), Dias=v["largo"],
                               Reconstruido="Sí" if v["reconstruido"] else "No", Motivo=v["motivo"])
                          for v in vacios])
salida = f"{ESTACION}_caudal_reconstruccion_final{'_rapido' if RAPIDO else ''}.xlsx"
with pd.ExcelWriter(salida, engine="openpyxl") as w:
    df_serie.to_excel(w, sheet_name="Serie", index=False)
    dec = decision.copy()
    dec["Elegido"] = ["Sí" if m == METODO else "" for m in dec.index] if "nota" not in dec else METODO
    dec["Origen de la decisión"] = origen_decision
    dec.to_excel(w, sheet_name="Decision")
    df_vacios.to_excel(w, sheet_name="Vacios", index=False)

fig, ax = plt.subplots(figsize=(18, 5))
obs_s = pd.Series(np.where(OBS, CAUDAL, np.nan), index=FECHAS)
rec_s = pd.Series(np.where(a_reconstruir, serie, np.nan), index=FECHAS)
ax.plot(obs_s.index, obs_s.values, color="steelblue", lw=0.7, label="Observado")
ax.plot(rec_s.index, rec_s.values, color="crimson", lw=1.3, label=f"Reconstruido ({METODO})")
ax.set_title(f"{ESTACION} — observado: {int(OBS.sum())} días | reconstruido: {len(IDX_REC)} días | "
             f"umbral {UMBRAL} días", fontweight="bold")
ax.set_ylabel("Caudal (m³/s)"); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig(f"fig_reconstruccion_final_{ESTACION}.png", dpi=150)

print(f"\n→ Exportado: {salida}, fig_reconstruccion_final_{ESTACION}.png, modelo_final_{ARQ}_{ESTACION}.keras")
print(pd.Series(fuente).value_counts().to_string())
# Restaurar caudales observados del archivo original que la limpieza de los cuadernos había
# descartado (afectaba a Totoró: filas eliminadas por variables climáticas faltantes).
import subprocess
subprocess.run([sys.executable, os.path.join(BASE, "restaurar_observados.py"), CARPETA], check=True)
print("FIN", flush=True)
