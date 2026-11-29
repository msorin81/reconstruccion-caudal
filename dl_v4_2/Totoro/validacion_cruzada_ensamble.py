"""
═══════════════════════════════════════════════════════════════════════════════
VALIDACIÓN CRUZADA CON EL PROTOCOLO DEL NOTEBOOK DE ÁRBOLES + ENSAMBLE DL/ML
═══════════════════════════════════════════════════════════════════════════════
Objetivo
  Comparar la red DL v4.2 y el método de árboles (IterativeImputer + XGBoost)
  con EL MISMO protocolo, y probar un ensamble de ambos.

Por qué este protocolo
  Los notebooks DL v4.x evalúan solo el bloque final de la serie, entrenando con el
  pasado. El notebook de árboles oculta días al azar en TODA la serie y entrena con
  todo lo demás. Comparar ambos números mezcla dos problemas distintos. Aquí los dos
  métodos se evalúan con el protocolo del notebook de árboles, que además es el de la
  reconstrucción real: rellenar vacíos internos con datos antes y después.

Diseño (validación cruzada de K = 10 particiones)
  1. Los días observados se reparten en 10 particiones con la estructura de vacío del
     experimento: E1 = días sueltos al azar; E2 = bloques de 1 a 3 días; E3 = bloques
     de 1 a 100 días. Cada día observado se evalúa UNA sola vez.
  2. Para la partición k: PRUEBA = partición k; ESTOPPING = partición k+1 (misma
     estructura de vacío, sirve para EarlyStopping y para elegir los pesos del
     ensamble); ENTRENAMIENTO = las otras 8 particiones.
  3. Los días de PRUEBA y de ESTOPPING se ocultan en TODAS las entradas de ambos
     modelos durante el entrenamiento. Ningún modelo ve su caudal.

Métodos
  - ML notebook  : IterativeImputer(XGBoost), rezagos/adelantos de caudal calculados
                   ANTES de ocultar (como en el notebook de árboles). En vacíos
                   consecutivos esto deja pasar el caudal de los otros días ocultos.
                   Se incluye solo para mostrar ese efecto.
  - ML estricto  : igual, pero con rezagos calculados DESPUÉS de ocultar (sin fuga).
  - Interpolación lineal y relleno amortiguado (líneas base sin red).
  - Red v4.2 de la estación: arquitectura elegida por el criterio v4-7 en su notebook
    (Buga: BiLSTM; Santander y Totoró: CNN-BiLSTM), con la entrada y el objetivo
    residual del notebook v4.2.
  - Ensambles (combinan CNN-BiLSTM v4.2 y ML estricto, en escala log1p):
      · Promedio simple            : 0,5·DL + 0,5·ML
      · Selección por distancia    : ML si el día tiene un observado a 1 día, DL si no
      · Pesos por distancia (propuesto): w(d)·ML + (1−w(d))·DL, con d = días al caudal
        observado más cercano, en 4 tramos (1 | 2–3 | 4–15 | >15). Para cada tramo se
        prueba w = 0, 0,1, …, 1 en el conjunto de ESTOPPING y se elige el de mayor NSE.
        Los pesos NUNCA se eligen con la prueba.

Correcciones tras la auditoría de fuga (29-nov-2026; ver sección 3b y auditoria_fuga_validacion.py)
  A. El escalador del canal de caudal se ajusta solo con los días visibles del pliegue.
  B. En entrenamiento, el relleno de cada muestra usa la climatología sin su propio día.
  Con A, la prueba de perturbación completa (todo lo que ve el modelo) da 0,000000.

Referencias (verificar datos bibliográficos antes de citarlas)
  - Wolpert (1992). Stacked generalization. Neural Networks 5.
  - Breiman (1996). Stacked regressions. Machine Learning 24.
  - Shamseldin, O'Connor y Liang (1997). Methods for combining the outputs of
    different rainfall–runoff models. Journal of Hydrology 197.
  - Che et al. (2018). GRU-D. Scientific Reports 8:6085 (relleno amortiguado, distancia).

Uso (desde la carpeta de la estación, con el notebook v4.2 en la misma carpeta)
  python validacion_cruzada_ensamble.py E1            # un experimento
  python validacion_cruzada_ensamble.py E1 --rapido   # prueba de 3 particiones y 2 épocas
  Experimentos: E1, E2 o E3. Se pueden correr los tres en paralelo (≈ 60–80 min cada uno).

Salidas (en la carpeta de la estación)
  validacion_cruzada_{EXP}_{ESTACION}.xlsx  → hojas: Resumen, Por_particion, Pesos_ensamble,
                                              Predicciones_diarias
═══════════════════════════════════════════════════════════════════════════════
"""
import os, sys, json, glob, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_v] = os.environ.get("NHILOS", "6")   # hilos por proceso (varios experimentos en paralelo)
import numpy as np, pandas as pd
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("NHILOS", "6")))
tf.config.threading.set_inter_op_parallelism_threads(2)

# ── Argumentos ──────────────────────────────────────────────────────────────
EXP = sys.argv[1] if len(sys.argv) > 1 else "E1"
RAPIDO = "--rapido" in sys.argv
assert EXP in ("E1", "E2", "E3"), "Experimento debe ser E1, E2 o E3"
K = 3 if RAPIDO else 10
EPOCHS = 2 if RAPIDO else 150
TRAMOS = [(1, 1), (2, 3), (4, 15), (16, 10**6)]   # tramos de distancia d (días)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── 1. Cargar datos y funciones del notebook v4.2 (celdas hasta el PASO 6b) ──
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
    exec(compile(s, NOTEBOOK, "exec"), g)

# Arquitectura de cada estación: la elegida por el criterio v4-7 (puesto medio en NSE E1,
# NSE E2 y NSE E3 agregado, 4 divisiones) en la última corrida de su notebook:
#   Buga → BiLSTM (v4.1) · Santander → CNN-BiLSTM (v4.2) · Totoró → CNN-BiLSTM (v4.1)
ARQ_POR_ESTACION = {"Buga": "BiLSTM_v2", "Santander": "CNN_BiLSTM_v2", "Totoro": "CNN_BiLSTM_v2"}
ARQ = ARQ_POR_ESTACION.get(g["ESTACION"], "CNN_BiLSTM_v2")
print(f"\nArquitectura de la red: {ARQ}", flush=True)
print(f"\nNotebook: {NOTEBOOK} | estación: {g['ESTACION']} | experimento: {EXP} | K={K}", flush=True)

from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from xgboost import XGBRegressor
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

N, IDX_OBS, OBS, QLOG = g["N_DIAS"], g["IDX_OBS"], g["OBS"], g["QLOG"]
FECHAS, CAUDAL, DOY, ESTACION = g["FECHAS"], g["CAUDAL"], g["DOY"], g["ESTACION"]
HPX = dict(g["HP_XGB_ML"], n_jobs=int(os.environ.get("NHILOS", "6")))

# ── 2. Particiones con la estructura de vacío del experimento ───────────────
rng = np.random.default_rng(2026)
particion = np.full(N, -1)
if EXP == "E1":
    for k, parte in enumerate(np.array_split(rng.permutation(IDX_OBS), K)):
        particion[parte] = k
else:
    max_l = 3 if EXP == "E2" else 100
    i = int(IDX_OBS[0])
    while i <= IDX_OBS[-1]:
        largo = int(rng.integers(1, max_l + 1))
        particion[i:i + largo] = int(rng.integers(0, K))
        i += largo
particion[~np.isin(np.arange(N), IDX_OBS)] = -1   # solo días observados con ventana completa


# ── 3. Funciones auxiliares ─────────────────────────────────────────────────
def nse(o, s): return 1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)
def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)
def a_m3s(p_log): return np.maximum(np.expm1(np.clip(p_log, 0, 20)), 0)


def climatologia_sin(ocultos):
    """Climatología (log1p, media por día del año, suavizada 31 d) SIN los días ocultos."""
    m = OBS & ~ocultos
    s_ = pd.Series(QLOG[m]).groupby(DOY[m]).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    v = np.concatenate([s_.values[-15:], s_.values, s_.values[:15]])
    v = pd.Series(v).rolling(31, center=True).mean().values[15:-15]
    return v[DOY - 1]


def distancia_observado(dias, visibles):
    """Días hasta el caudal visible más cercano (antes o después)."""
    pv = np.where(visibles)[0]
    j = np.searchsorted(pv, dias)
    antes = np.where(j > 0, dias - pv[np.clip(j - 1, 0, len(pv) - 1)], 10**6)
    despues = np.where(j < len(pv), pv[np.clip(j, 0, len(pv) - 1)] - dias, 10**6)
    return np.minimum(antes, despues)


P = g["df_full"]["prcptcion"]
def variables_arbol(caudal):
    """Las 31 variables del notebook de árboles a partir de la serie de caudal dada."""
    q = pd.Series(caudal, index=FECHAS)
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
    return d


def metodo_ml(caudal_variables, caudal_visible):
    """IterativeImputer(XGBoost) como en el notebook de árboles. Devuelve log1p predicho (N,)."""
    d = variables_arbol(caudal_variables)
    d["Q_log"] = np.log1p(caudal_visible)
    imp = IterativeImputer(estimator=XGBRegressor(**HPX), max_iter=5, random_state=42)
    return imp.fit_transform(d.values)[:, -1]


def construir_red(shape):
    hp = g["HP_OPTIMOS"][ARQ]
    if ARQ == "CNN_BiLSTM_v2":
        m = g["arquitecturas_v2"][ARQ](shape, units=hp["units"], dropout=hp["dropout"], filters=hp["filters"],
                                       kernel_size=hp["kernel_size"], dense_units=hp["dense_units"])
    else:
        m = g["arquitecturas_v2"][ARQ](shape, units=hp["units"], dropout=hp["dropout"], dense_units=hp["dense_units"])
    m.compile(optimizer=g["Adam"](learning_rate=hp["learning_rate"]), loss="mse")
    return m


# ── 3b. Correcciones de la auditoría de fuga (29-nov-2026, auditoria_fuga_validacion.py) ──
# CORRECCIÓN A — escalador del canal de caudal SOLO con días visibles. Antes sx se ajustaba
#   sobre ARR, cuya columna 0 contiene el caudal de TODOS los días (también los ocultos), y el
#   rango de normalización dependía de los días de prueba en 2–4 de 10 particiones.
# CORRECCIÓN B — climatología leave-one-out en entrenamiento. El día objetivo de cada muestra
#   de entrenamiento se quita de la climatología con la que se arma SU relleno, para que el
#   relleno sea igual de difícil al entrenar que al evaluar (efecto medido: 0,1 % del residuo).
_D = np.arange(1, 367)
_CIRC = np.abs(_D[:, None] - _D[None, :]); _CIRC = np.minimum(_CIRC, 366 - _CIRC) <= 15   # ventana 31 d


def escalador_x_visible(visibles):
    a = g["ARR"].copy()
    a[~visibles, 0] = np.mean(QLOG[visibles])      # los no visibles no aportan al rango
    return MinMaxScaler().fit(a)


def secuencias_loo(idx, sx, sp, ocultos_clim, ocultos=None, modo="t", rng=None):
    """construir_secuencias_v4 con la climatología sin el propio día objetivo (si estaba en ella).
    La climatología vigente (g['CLIM']) debe ser climatologia_sin(ocultos_clim)."""
    m = OBS & ~ocultos_clim
    S = pd.Series(QLOG[m]).groupby(DOY[m]).sum().reindex(_D, fill_value=0.0).values
    n = pd.Series(QLOG[m]).groupby(DOY[m]).count().reindex(_D, fill_value=0).values
    clim0 = g["CLIM"]; Xs, bs = [], []
    try:
        for i in idx:
            d = DOY[i] - 1
            if not m[i]:
                g["CLIM"] = clim0
            elif n[d] >= 2:                           # cambio exacto: la media del día del año d
                delta = (S[d] - QLOG[i]) / (n[d] - 1) - S[d] / n[d]   # entra con peso 1/31 en
                g["CLIM"] = clim0 + _CIRC[d][DOY - 1] * delta / 31    # los días a ≤15 días de d
            else:                                     # único dato de ese día del año: recálculo
                oc = ocultos_clim.copy(); oc[i] = True
                g["CLIM"] = climatologia_sin(oc)
            X_, b_ = g["construir_secuencias_v4"](np.array([i]), sx, sp, ocultos=ocultos, modo=modo, rng=rng)
            Xs.append(X_); bs.append(b_)
    finally:
        g["CLIM"] = clim0
    return np.concatenate(Xs), np.concatenate(bs)


# ── 4. Validación cruzada ───────────────────────────────────────────────────
pred = {}            # método -> (N,) predicción log1p en los días de PRUEBA
dist = np.full(N, np.nan)
filas_pesos = []
t0 = time.time()
for k in range(K):
    prueba = particion == k
    estop = particion == (k + 1) % K
    ocultos = prueba | estop                       # ocultos en TODAS las entradas
    i_pr, i_es = np.where(prueba)[0], np.where(estop)[0]
    i_tr = IDX_OBS[~ocultos[IDX_OBS]]
    visibles = OBS & ~ocultos
    dist[i_pr] = distancia_observado(i_pr, visibles)
    d_es = distancia_observado(i_es, visibles)
    vis_q = CAUDAL.copy(); vis_q[ocultos] = np.nan

    # 4a. Método de árboles
    p_ml_nb = metodo_ml(CAUDAL, vis_q)             # rezagos ANTES de ocultar (notebook)
    p_ml = metodo_ml(vis_q, vis_q)                 # rezagos DESPUÉS de ocultar (estricto)
    pred.setdefault("ML notebook (rezagos antes de ocultar)", np.full(N, np.nan))[i_pr] = p_ml_nb[i_pr]
    pred.setdefault("ML estricto", np.full(N, np.nan))[i_pr] = p_ml[i_pr]

    # 4b. Líneas base y red DL v4.2
    g["CLIM"] = climatologia_sin(ocultos)
    sx = escalador_x_visible(visibles); sp = MinMaxScaler().fit(g["PEXT"])     # CORRECCIÓN A
    pred.setdefault("Interpolación lineal", np.full(N, np.nan))[i_pr] = g["interpolacion_ventana"](i_pr, ocultos)
    X_pr, b_pr = g["construir_secuencias_v4"](i_pr, sx, sp, ocultos=ocultos)
    X_es, b_es = g["construir_secuencias_v4"](i_es, sx, sp, ocultos=ocultos)
    pred.setdefault("Relleno amortiguado (sin red)", np.full(N, np.nan))[i_pr] = b_pr
    if k == 0:   # control: el leave-one-out rápido = recálculo completo de la climatología
        _err = 0.0
        for _i in np.random.default_rng(3).choice(i_tr, 30, replace=False):
            _oc = ocultos.copy(); _oc[_i] = True; _c0 = g["CLIM"]; g["CLIM"] = climatologia_sin(_oc)
            _b_ref = g["construir_secuencias_v4"](np.array([_i]), sx, sp, ocultos=ocultos)[1][0]
            g["CLIM"] = _c0
            _err = max(_err, abs(secuencias_loo(np.array([_i]), sx, sp, ocultos, ocultos=ocultos)[1][0] - _b_ref))
        print(f"Control leave-one-out (debe ser ~0): {_err:.2e}", flush=True)
        assert _err < 1e-8, "El leave-one-out rápido no coincide con el recálculo"
    r2 = np.random.default_rng(42); Xs, bs, ys = [], [], []
    for modo in g["MODOS_ENTRENAMIENTO"]:
        X_, b_ = secuencias_loo(i_tr, sx, sp, ocultos, ocultos=ocultos, modo=modo, rng=r2)   # CORRECCIÓN B
        Xs.append(X_); bs.append(b_); ys.append(QLOG[i_tr])
    X_tr, b_tr, yl = np.concatenate(Xs), np.concatenate(bs), np.concatenate(ys)
    sr = MinMaxScaler().fit((yl - b_tr).reshape(-1, 1))
    y_tr = sr.transform((yl - b_tr).reshape(-1, 1)).ravel()
    y_es = sr.transform((QLOG[i_es] - b_es).reshape(-1, 1)).ravel()
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(42)
    red = construir_red(X_tr.shape[1:])
    red.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=32, validation_data=(X_es, y_es), verbose=0,
            callbacks=[EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
                       ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6)])
    a_log = lambda X, b: b + sr.inverse_transform(red.predict(X, batch_size=512, verbose=0).reshape(-1, 1)).ravel()
    p_dl_pr, p_dl_es = a_log(X_pr, b_pr), a_log(X_es, b_es)
    pred.setdefault(f"{ARQ} v4.2", np.full(N, np.nan))[i_pr] = p_dl_pr

    # 4c. Ensambles (pesos elegidos SOLO con el conjunto de ESTOPPING)
    p_ml_pr, p_ml_es = p_ml[i_pr], p_ml[i_es]
    pred.setdefault("Ensamble: promedio simple", np.full(N, np.nan))[i_pr] = 0.5 * p_dl_pr + 0.5 * p_ml_pr
    pred.setdefault("Ensamble: selección por distancia", np.full(N, np.nan))[i_pr] = np.where(
        dist[i_pr] <= 1, p_ml_pr, p_dl_pr)
    o_es = CAUDAL[i_es]
    w_global = max((nse(o_es, a_m3s(w * p_ml_es + (1 - w) * p_dl_es)), w) for w in np.linspace(0, 1, 11))[1]
    p_ens = np.empty(len(i_pr))
    for lo, hi in TRAMOS:
        m_es = (d_es >= lo) & (d_es <= hi); m_pr = (dist[i_pr] >= lo) & (dist[i_pr] <= hi)
        if m_es.sum() >= 20 and np.std(o_es[m_es]) > 0:
            w = max((nse(o_es[m_es], a_m3s(w * p_ml_es[m_es] + (1 - w) * p_dl_es[m_es])), w)
                    for w in np.linspace(0, 1, 11))[1]
            origen = "tramo"
        else:                                       # pocos días en el tramo: peso global
            w, origen = w_global, "global"
        p_ens[m_pr] = w * p_ml_pr[m_pr] + (1 - w) * p_dl_pr[m_pr]
        filas_pesos.append(dict(particion=k, tramo_d=f"{lo}–{hi if hi < 10**6 else '∞'}", peso_ML=w,
                                peso_DL=round(1 - w, 1), origen=origen, dias_estop=int(m_es.sum()),
                                dias_prueba=int(m_pr.sum())))
    pred.setdefault("Ensamble: pesos por distancia (propuesto)", np.full(N, np.nan))[i_pr] = p_ens
    print(f"{EXP} partición {k + 1}/{K} lista | {(time.time() - t0) / 60:.1f} min", flush=True)

# ── 5. Métricas ─────────────────────────────────────────────────────────────
filas, evaluados = [], particion >= 0
for nombre, p in pred.items():
    for k in list(range(K)) + ["todas"]:
        sel = (particion == k if k != "todas" else evaluados) & ~np.isnan(p)
        o, s_ = CAUDAL[sel], a_m3s(p[sel])
        filas.append(dict(Experimento=EXP, Metodo=nombre, Particion=k, NSE=nse(o, s_), KGE=kge(o, s_),
                          MAE=np.mean(np.abs(o - s_)), dias=int(sel.sum())))
df = pd.DataFrame(filas)
por_part = df[df.Particion != "todas"]
resumen = df[df.Particion == "todas"].set_index("Metodo")[["NSE", "KGE", "MAE", "dias"]]
resumen["NSE media particiones"] = por_part.groupby("Metodo")["NSE"].mean()
resumen["NSE desv. particiones"] = por_part.groupby("Metodo")["NSE"].std()
_ref = por_part[por_part.Metodo == "ML estricto"].set_index("Particion")["NSE"]
resumen["Particiones que supera a ML estricto"] = por_part.groupby("Metodo").apply(
    lambda x: int((x.set_index("Particion")["NSE"] > _ref.reindex(x["Particion"])).sum()))
resumen = resumen.sort_values("NSE", ascending=False).round(4)

pd.set_option("display.width", 220)
print("\n" + "=" * 110)
print(f"RESULTADOS {EXP} | {ESTACION} | {K} particiones | NSE/KGE/MAE agregados (cada día evaluado una vez)")
print("=" * 110)
print(resumen.to_string())
pesos = pd.DataFrame(filas_pesos)
print("\nPeso medio del ML en el ensamble por tramo de distancia (elegido en ESTOPPING):")
print(pesos.groupby("tramo_d")[["peso_ML", "dias_prueba"]].mean().round(2).to_string())

diario = pd.DataFrame({"Fecha": FECHAS[evaluados], "Particion": particion[evaluados],
                       "Dist_observado_d": dist[evaluados], "Caudal_obs": CAUDAL[evaluados]})
for nombre, p in pred.items():
    diario[nombre] = a_m3s(p[evaluados])
salida = f"validacion_cruzada_{EXP}_{ESTACION}{'_rapido' if RAPIDO else ''}.xlsx"
with pd.ExcelWriter(salida, engine="openpyxl") as w:
    resumen.to_excel(w, sheet_name="Resumen")
    por_part.to_excel(w, sheet_name="Por_particion", index=False)
    pesos.to_excel(w, sheet_name="Pesos_ensamble", index=False)
    diario.to_excel(w, sheet_name="Predicciones_diarias", index=False)
print(f"\n→ Exportado: {salida} | tiempo total {(time.time() - t0) / 60:.1f} min")
print("FIN", flush=True)
