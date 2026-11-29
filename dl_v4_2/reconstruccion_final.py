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

Regla del método (CAMBIO 29-nov-2026, tras la revisión externa)
  Regla ÚNICA para las tres estaciones: ensamble promedio simple (50 % red + 50 % árboles,
  en log1p). Antes se elegía por estación el candidato de mayor NSE medio en la misma
  validación cruzada que se reporta (sesgo de selección y un grado de libertad extra: el
  umbral de 1 día de la selección por distancia). En Totoró ambas reglas empataban (0,597).
  La tabla de candidatos se sigue exportando (hoja Decision) solo como referencia.

Correcciones de la auditoría de fuga (29-nov-2026), iguales a validacion_cruzada_ensamble.py
  A. Escalador del canal de caudal ajustado solo con días visibles (sin los de EarlyStopping).
  B. Climatología del entrenamiento sin los días de EarlyStopping y, para cada muestra,
     sin su propio día (leave-one-out). La reconstrucción usa la climatología de todos
     los observados (los días reconstruidos no tienen caudal).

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
    METODO = "Ensamble: promedio simple"            # regla única (no se elige con la validación)
    origen_decision = "regla única para las tres estaciones; tabla de validación solo como referencia"
else:
    decision = pd.DataFrame({"nota": ["No hay archivos de validación cruzada completos"]})
    METODO = "Ensamble: promedio simple"
    origen_decision = "regla única para las tres estaciones"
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
# Máscara de EarlyStopping: 10 % de los días observados en bloques de 1–3 días
rng = np.random.default_rng(2026)
es_mask = np.zeros(N, bool)
k = int(IDX_OBS[0])
while k <= IDX_OBS[-1]:
    largo = int(rng.integers(1, 4))
    if rng.random() < 0.10:
        es_mask[k:k + largo] = True
    k += largo
es_mask &= OBS
DOY = g["DOY"]
_D = np.arange(1, 367)
_CIRC = np.abs(_D[:, None] - _D[None, :]); _CIRC = np.minimum(_CIRC, 366 - _CIRC) <= 15


def climatologia_sin(ocultos):
    m = OBS & ~ocultos
    s_ = pd.Series(QLOG[m]).groupby(DOY[m]).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    v = np.concatenate([s_.values[-15:], s_.values, s_.values[:15]])
    return pd.Series(v).rolling(31, center=True).mean().values[15:-15][DOY - 1]


def secuencias_loo(idx, sx, sp, ocultos_clim, ocultos=None, modo="t", rng=None):
    """Relleno de cada muestra con la climatología sin su propio día (CORRECCIÓN B)."""
    m = OBS & ~ocultos_clim
    S = pd.Series(QLOG[m]).groupby(DOY[m]).sum().reindex(_D, fill_value=0.0).values
    n = pd.Series(QLOG[m]).groupby(DOY[m]).count().reindex(_D, fill_value=0).values
    clim0 = g["CLIM"]; Xs, bs = [], []
    try:
        for i in idx:
            d = DOY[i] - 1
            if not m[i]:
                g["CLIM"] = clim0
            elif n[d] >= 2:
                delta = (S[d] - QLOG[i]) / (n[d] - 1) - S[d] / n[d]
                g["CLIM"] = clim0 + _CIRC[d][DOY - 1] * delta / 31
            else:
                oc = ocultos_clim.copy(); oc[i] = True
                g["CLIM"] = climatologia_sin(oc)
            X_, b_ = g["construir_secuencias_v4"](np.array([i]), sx, sp, ocultos=ocultos, modo=modo, rng=rng)
            Xs.append(X_); bs.append(b_)
    finally:
        g["CLIM"] = clim0
    return np.concatenate(Xs), np.concatenate(bs)


_a = g["ARR"].copy(); _vis = OBS & ~es_mask
_a[~_vis, 0] = np.mean(QLOG[_vis])
sx = MinMaxScaler().fit(_a); sp = MinMaxScaler().fit(g["PEXT"])          # CORRECCIÓN A
g["fijar_climatologia"](N)                         # reconstrucción: climatología con todos los observados
p = {}
p["Interpolación lineal"] = g["interpolacion_ventana"](IDX_REC)
X_rec, b_rec = g["construir_secuencias_v4"](IDX_REC, sx, sp)
p["Relleno amortiguado (sin red)"] = b_rec

# La red y el método de árboles se calculan siempre: así la serie trae ambas predicciones
# y su dispersión (indicador de incertidumbre), aunque el método elegido use solo uno.
if True:
    clim_rec = g["CLIM"]
    g["CLIM"] = climatologia_sin(es_mask)          # entrenamiento: sin los días de EarlyStopping
    i_es = IDX_OBS[es_mask[IDX_OBS]]
    i_tr = IDX_OBS[~es_mask[IDX_OBS]]     # los días de EarlyStopping están ocultos en todas las entradas
    r2 = np.random.default_rng(42); Xs, bs, ys = [], [], []
    for modo in g["MODOS_ENTRENAMIENTO"]:
        X_, b_ = secuencias_loo(i_tr, sx, sp, es_mask, ocultos=es_mask, modo=modo, rng=r2)   # CORRECCIÓN B
        Xs.append(X_); bs.append(b_); ys.append(QLOG[i_tr])
    X_tr, b_tr, yl = np.concatenate(Xs), np.concatenate(bs), np.concatenate(ys)
    sr = MinMaxScaler().fit((yl - b_tr).reshape(-1, 1))
    y_tr = sr.transform((yl - b_tr).reshape(-1, 1)).ravel()
    X_es, b_es = g["construir_secuencias_v4"](i_es, sx, sp, ocultos=es_mask)
    y_es = sr.transform((QLOG[i_es] - b_es).reshape(-1, 1)).ravel()
    g["CLIM"] = clim_rec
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
    json.dump(dict(estacion=ESTACION, arquitectura=ARQ, features=g["FEATURES_V2"], features_p=g["FEATURES_P"],
                   sx_min=sx.min_.tolist(), sx_scale=sx.scale_.tolist(), sp_min=sp.min_.tolist(),
                   sp_scale=sp.scale_.tolist(), sr_min=sr.min_.tolist(), sr_scale=sr.scale_.tolist(),
                   tau_dias=g["TAU_DIAS"], ext_dias=g["EXT_DIAS"], window=g["WINDOW"], horizon=g["HORIZON"]),
              open(f"escaladores_final_{ESTACION}.json", "w", encoding="utf-8"), indent=1)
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
