"""
Método final de reconstrucción (v4.2 + ensamble), sin fuga de datos.

Reproduce el flujo de dl_v4_2/ para usarlo desde la aplicación:
  · Regla de no fuga: el caudal del día t nunca entra en su propia ventana.
  · Relleno amortiguado: climatología + anomalía de los observados más cercanos,
    amortiguada exp(-d/15 días) (decaimiento de GRU-D, aplicado en ambos sentidos).
  · Entrada de 15 canales: 10 variables, máscara (observado/oculto), lluvia antecedente
    P_7d y P_30d, y distancia (log) al observado anterior y al siguiente.
  · La red predice la corrección (residuo) sobre el relleno amortiguado.
  · Ensamble con el método de árboles sin fuga (IterativeImputer + XGBoost con rezagos
    calculados sobre la serie con los vacíos), en escala log1p.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

WINDOW, HORIZON = 15, 7
POS_T = WINDOW
TOTAL_LEN = WINDOW + HORIZON + 1
TAU_DIAS, EXT_DIAS = 15.0, 120
TARGET = "Caudal (m^3/s)"
CLIMA = ["prcptcion", "tmp_mdia", "hmd_rel_mdia", "evp_clclada", "rdcion_slar"]
FEATURES = ["Q_log_input"] + CLIMA + ["mes_sin", "mes_cos", "dia_sin", "dia_cos"]
FEATURES_P = ["P_7d", "P_30d"]
N_CANALES = len(FEATURES) + 1 + len(FEATURES_P) + 2
MODOS = ("t", "bloque", "disperso")

HP_RED = {
    "LSTM_v2": dict(units=64, dropout=0.1, dense_units=8, learning_rate=0.001),
    "BiLSTM_v2": dict(units=64, dropout=0.1, dense_units=32, learning_rate=0.001),
    "CNN_BiLSTM_v2": dict(units=64, dropout=0.1, filters=32, kernel_size=7, dense_units=16, learning_rate=0.001),
}


# ── Preparación de la serie ──────────────────────────────────────────────────
def _imputar_historico(df, col):
    """Promedio del mismo día calendario en años anteriores (como en los cuadernos)."""
    clave = [df.index.month, df.index.day]
    ph = df[col].groupby(clave).transform(lambda x: x.shift().expanding().mean())
    return df[col].fillna(ph)


def preparar_serie(df_raw):
    """df_raw: columnas Fecha_, CLIMA y TARGET. Devuelve la serie diaria continua lista para el método."""
    d = df_raw.copy()
    d["Fecha_"] = pd.to_datetime(d["Fecha_"], errors="coerce")
    d = d.dropna(subset=["Fecha_"]).sort_values("Fecha_")
    d = d[~d["Fecha_"].duplicated()].set_index("Fecha_")
    for c in CLIMA + [TARGET]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in CLIMA:
        d[c] = _imputar_historico(d, c)
    # Calendario diario continuo (v4.2-3): los días ausentes vuelven como días sin caudal
    d = d[CLIMA + [TARGET]].asfreq("D")
    for c in CLIMA:
        d[c] = d[c].fillna(d[c].groupby(d.index.dayofyear).transform("mean")).fillna(d[c].mean())
    d["mes_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    d["mes_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    d["dia_sin"] = np.sin(2 * np.pi * d.index.dayofyear / 365)
    d["dia_cos"] = np.cos(2 * np.pi * d.index.dayofyear / 365)
    ql = np.log1p(d[TARGET])
    hist = ql.groupby(d.index.dayofyear).transform(lambda x: x.shift().expanding().mean())
    d["Q_log_input"] = ql.fillna(hist).fillna(ql.groupby(d.index.dayofyear).transform("mean")).fillna(ql.mean())
    d["P_7d"] = d["prcptcion"].rolling(7, min_periods=1).sum()
    d["P_30d"] = d["prcptcion"].rolling(30, min_periods=1).sum()
    return d


class Serie:
    """Arreglos de trabajo de una serie preparada."""

    def __init__(self, df):
        self.df = df
        self.fechas = df.index
        self.n = len(df)
        self.arr = df[FEATURES].values.astype(np.float32)
        self.pext = df[FEATURES_P].values.astype(np.float32)
        self.caudal = df[TARGET].values.astype(np.float64)
        self.qlog = np.log1p(self.caudal)
        self.qz = np.where(np.isnan(self.qlog), 0.0, self.qlog)
        self.obs = ~np.isnan(self.caudal)
        self.doy = np.asarray(self.fechas.dayofyear)
        self.idx_obs = np.array([i for i in range(WINDOW, self.n - HORIZON) if self.obs[i]], dtype=int)
        self.clim = None
        self.fijar_climatologia()

    def fijar_climatologia(self, ocultos=None):
        """log1p del caudal medio por día del año (suavizado 31 d), sin los días ocultos."""
        m = self.obs.copy() if ocultos is None else self.obs & ~ocultos
        s = (pd.Series(self.qlog[m]).groupby(self.doy[m]).mean().reindex(range(1, 367))
             .interpolate(limit_direction="both"))
        v = np.concatenate([s.values[-15:], s.values, s.values[:15]])
        v = pd.Series(v).rolling(31, center=True).mean().values[15:-15]
        self.clim = v[self.doy - 1]


def _base_amortiguada(vis, q, clim):
    n = len(q); pos = np.arange(n)
    if not vis.any():
        return clim.copy(), np.full(n, float(EXT_DIAS)), np.full(n, float(EXT_DIAS))
    pv = pos[vis]; av = (q - clim)[vis]
    j = np.searchsorted(pv, pos, side="left")
    jp = np.clip(j - 1, 0, len(pv) - 1); jn = np.clip(j, 0, len(pv) - 1)
    jp = np.where(vis, np.searchsorted(pv, pos), jp)
    dp = np.where(pv[jp] <= pos, pos - pv[jp], EXT_DIAS).astype(float)
    dn = np.where(pv[jn] >= pos, pv[jn] - pos, EXT_DIAS).astype(float)
    wp = np.exp(-dp / TAU_DIAS) / (dp + 1e-9); wn = np.exp(-dn / TAU_DIAS) / (dn + 1e-9)
    anom = (av[jp] * wp + av[jn] * wn) / (1 / (dp + 1e-9) + 1 / (dn + 1e-9))
    return clim + anom, np.minimum(dp, EXT_DIAS), np.minimum(dn, EXT_DIAS)


def _ocultar_en_ventana(modo, rng):
    m = np.zeros(TOTAL_LEN, dtype=bool)
    if modo == "bloque":
        largo = int(rng.integers(2, TOTAL_LEN + 1))
        lo, hi = max(0, POS_T - largo + 1), min(POS_T, TOTAL_LEN - largo)
        ini = int(rng.integers(lo, hi + 1)); m[ini:ini + largo] = True
    elif modo == "disperso":
        m = rng.random(TOTAL_LEN) < rng.uniform(0.05, 0.35)
    m[POS_T] = True
    return m


def construir_secuencias(s, idx, esc, ocultos=None, modo="t", rng=None):
    """X (n, 23, 15) y base (n,) = relleno amortiguado en el día t (log1p). El día t nunca es visible."""
    arr_sc = (s.arr * esc["sx_scale"] + esc["sx_min"]).astype(np.float32)
    p_sc = (s.pext * esc["sp_scale"] + esc["sp_min"]).astype(np.float32)
    X = np.empty((len(idx), TOTAL_LEN, N_CANALES), dtype=np.float32)
    base = np.empty(len(idx))
    for k, i in enumerate(idx):
        a, b = i - WINDOW, i + HORIZON + 1
        lo, hi = max(0, a - EXT_DIAS), min(s.n, b + EXT_DIAS)
        vis = s.obs[lo:hi].copy()
        if ocultos is not None:
            vis &= ~ocultos[lo:hi]
        if modo != "t":
            vis[a - lo:b - lo] &= ~_ocultar_en_ventana(modo, rng)
        vis[i - lo] = False                                  # regla de no fuga
        bq, dp, dn = _base_amortiguada(vis, s.qz[lo:hi], s.clim[lo:hi])
        q = np.where(vis, s.qz[lo:hi], bq)[a - lo:b - lo]
        base[k] = bq[i - lo]
        seq = arr_sc[a:b].copy(); seq[:, 0] = q * esc["sx_scale"][0] + esc["sx_min"][0]
        X[k] = np.concatenate([seq, vis[a - lo:b - lo].astype(np.float32)[:, None], p_sc[a:b],
                               (np.log1p(dp[a - lo:b - lo]) / np.log1p(EXT_DIAS))[:, None],
                               (np.log1p(dn[a - lo:b - lo]) / np.log1p(EXT_DIAS))[:, None]], axis=1)
    return X, base


def prueba_no_fuga(s, esc, n=200, semilla=0):
    """Altera el caudal real del día t y verifica que su entrada no cambia. Devuelve la diferencia máxima."""
    if len(s.idx_obs) == 0:
        return 0.0
    rng = np.random.default_rng(semilla); dif = 0.0
    for i in rng.choice(s.idx_obs, size=min(n, len(s.idx_obs)), replace=False):
        X0, _ = construir_secuencias(s, np.array([i]), esc)
        guardado = s.qz[i]; s.qz[i] = guardado + 5.0
        X1, _ = construir_secuencias(s, np.array([i]), esc)
        s.qz[i] = guardado
        dif = max(dif, float(np.abs(X0 - X1).max()))
    return dif


# ── Red neuronal ─────────────────────────────────────────────────────────────
def construir_red(arq, input_shape=(TOTAL_LEN, N_CANALES)):
    """Arquitecturas de los cuadernos (LSTM_v2, BiLSTM_v2, CNN_BiLSTM_v2) con hiperparámetros de Hyperband."""
    from tensorflow.keras.layers import Bidirectional, Conv1D, Dense, Dropout, Input, LSTM
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    hp = HP_RED[arq]; inp = Input(shape=input_shape); x = inp
    if arq == "CNN_BiLSTM_v2":
        x = Conv1D(hp["filters"], hp["kernel_size"], activation="relu", padding="same")(x)
        x = Dropout(hp["dropout"] / 2)(x)
    capa = (lambda u, rs: LSTM(u, return_sequences=rs)) if arq == "LSTM_v2" else \
           (lambda u, rs: Bidirectional(LSTM(u, return_sequences=rs)))
    x = capa(hp["units"], True)(x); x = Dropout(hp["dropout"])(x)
    x = capa(hp["units"] // 2, False)(x); x = Dropout(hp["dropout"])(x)
    x = Dense(hp["dense_units"], activation="relu")(x)
    m = Model(inp, Dense(1)(x), name=arq)
    m.compile(optimizer=Adam(learning_rate=hp["learning_rate"]), loss="mse")
    return m


def mascara_validacion(s, frac=0.10, semilla=2026):
    """Días observados ocultos para EarlyStopping y validación: bloques de 1–3 días (~10 %)."""
    rng = np.random.default_rng(semilla); m = np.zeros(s.n, bool)
    if len(s.idx_obs) == 0:
        return m
    k = int(s.idx_obs[0])
    while k <= s.idx_obs[-1]:
        largo = int(rng.integers(1, 4))
        if rng.random() < frac:
            m[k:k + largo] = True
        k += largo
    return m & s.obs


def mascaras_parada_y_prueba(s, frac=0.10, semilla=2026):
    """Dos grupos DISJUNTOS de días observados, en bloques de 1–3 días (~frac de los observados cada uno):
    'parada' decide cuándo detener el entrenamiento (EarlyStopping) y 'prueba' solo mide el desempeño.
    Los dos se ocultan en todas las entradas; la prueba no influye en ninguna decisión del entrenamiento
    (mismo principio que la validación cruzada de la tesis: partición k para prueba, k+1 para parada)."""
    rng = np.random.default_rng(semilla)
    parada, prueba = np.zeros(s.n, bool), np.zeros(s.n, bool)
    if len(s.idx_obs) == 0:
        return parada, prueba
    k = int(s.idx_obs[0])
    while k <= s.idx_obs[-1]:
        largo = int(rng.integers(1, 4)); u = rng.random()
        if u < frac:
            prueba[k:k + largo] = True
        elif u < 2 * frac:
            parada[k:k + largo] = True
        k += largo
    return parada & s.obs, prueba & s.obs


def escaladores_desde_serie(s, ocultos=None):
    """Escaladores. El canal de caudal se ajusta solo con los días visibles (auditoría 29-nov-2026):
    los días ocultos no aportan al rango de normalización."""
    vis = s.obs if ocultos is None else s.obs & ~ocultos
    a = s.arr.copy(); a[~vis, 0] = np.mean(s.qlog[vis])
    sx = MinMaxScaler().fit(a); sp = MinMaxScaler().fit(s.pext)
    return dict(sx_min=sx.min_, sx_scale=sx.scale_, sp_min=sp.min_, sp_scale=sp.scale_)


_D366 = np.arange(1, 367)
_CIRC = np.minimum(np.abs(_D366[:, None] - _D366[None, :]), 366 - np.abs(_D366[:, None] - _D366[None, :])) <= 15


def construir_secuencias_loo(s, idx, esc, ocultos_clim, ocultos=None, modo="t", rng=None):
    """Como construir_secuencias, pero el relleno de cada muestra usa la climatología sin su
    propio día (leave-one-out, auditoría 29-nov-2026). s.clim debe ser la de ocultos_clim."""
    m = s.obs & ~ocultos_clim
    S = pd.Series(s.qlog[m]).groupby(s.doy[m]).sum().reindex(_D366, fill_value=0.0).values
    n = pd.Series(s.qlog[m]).groupby(s.doy[m]).count().reindex(_D366, fill_value=0).values
    clim0 = s.clim; Xs, bs = [], []
    try:
        for i in idx:
            d = s.doy[i] - 1
            if not m[i]:
                s.clim = clim0
            elif n[d] >= 2:
                delta = (S[d] - s.qlog[i]) / (n[d] - 1) - S[d] / n[d]
                s.clim = clim0 + _CIRC[d][s.doy - 1] * delta / 31
            else:
                oc = ocultos_clim.copy(); oc[i] = True
                s.fijar_climatologia(ocultos=oc)
            X_, b_ = construir_secuencias(s, np.array([i]), esc, ocultos=ocultos, modo=modo, rng=rng)
            Xs.append(X_); bs.append(b_)
    finally:
        s.clim = clim0
    if not Xs:
        return np.empty((0, TOTAL_LEN, N_CANALES), np.float32), np.empty(0)
    return np.concatenate(Xs), np.concatenate(bs)


def entrenar_red(s, arq, epochs=200, batch_size=32, callbacks=(), semilla=42):
    """Entrena la red v4.2 con los días observados. Devuelve (modelo, esc, mascaras, historia), con
    mascaras = {'parada', 'prueba', 'ocultos'}: los días de parada deciden el EarlyStopping, los de
    prueba solo sirven para medir el desempeño, y 'ocultos' (ambos) se ocultan en todas las entradas."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    parada, prueba = mascaras_parada_y_prueba(s)
    ocultos = parada | prueba
    esc = escaladores_desde_serie(s, ocultos=ocultos)   # sin el rango de los días ocultos
    s.fijar_climatologia(ocultos=ocultos)                # la climatología no usa los días ocultos
    i_tr = s.idx_obs[~ocultos[s.idx_obs]]; i_par = s.idx_obs[parada[s.idx_obs]]
    rng = np.random.default_rng(semilla); Xs, bs, ys = [], [], []
    for modo in MODOS:
        X_, b_ = construir_secuencias_loo(s, i_tr, esc, ocultos, ocultos=ocultos, modo=modo, rng=rng)
        Xs.append(X_); bs.append(b_); ys.append(s.qlog[i_tr])
    X_tr, b_tr, yl = np.concatenate(Xs), np.concatenate(bs), np.concatenate(ys)
    sr = MinMaxScaler().fit((yl - b_tr).reshape(-1, 1))
    esc["sr_min"], esc["sr_scale"] = sr.min_, sr.scale_
    y_tr = sr.transform((yl - b_tr).reshape(-1, 1)).ravel()
    X_v, b_v = construir_secuencias(s, i_par, esc, ocultos=ocultos)        # solo días de PARADA
    y_v = sr.transform((s.qlog[i_par] - b_v).reshape(-1, 1)).ravel()
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(semilla)
    modelo = construir_red(arq)
    h = modelo.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, validation_data=(X_v, y_v), verbose=0,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True),
                              ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=12, min_lr=1e-6)]
                   + list(callbacks))
    return modelo, esc, dict(parada=parada, prueba=prueba, ocultos=ocultos), h.history


def predecir_red(s, modelo, esc, idx, ocultos=None):
    X, b = construir_secuencias(s, idx, esc, ocultos=ocultos)
    if len(idx) == 0:
        return np.array([]), np.array([])
    corr = modelo.predict(X, batch_size=512, verbose=0).ravel()
    return b + (corr - esc["sr_min"][0]) / esc["sr_scale"][0], b


# ── Método de árboles sin fuga ───────────────────────────────────────────────
def prediccion_arboles(s, hp_xgb, ocultos=None):
    """IterativeImputer(XGBoost) como en el cuaderno de árboles, con los rezagos de caudal calculados
    sobre la serie en la que los días faltantes (y los ocultos) son NaN. Devuelve log1p predicho (n,)."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from xgboost import XGBRegressor
    caudal = s.caudal.copy()
    if ocultos is not None:
        caudal[ocultos] = np.nan
    q = pd.Series(caudal, index=s.fechas); P = s.df["prcptcion"]
    d = s.df[["tmp_mdia", "hmd_rel_mdia", "evp_clclada", "rdcion_slar", "prcptcion",
              "mes_sin", "mes_cos", "dia_sin", "dia_cos"]].copy()
    for l in [1, 2]:               d[f"P_lag{l}"] = P.shift(l)
    for v in [3, 7, 30]:           d[f"P_{v}d"] = P.rolling(v).sum()
    d["P_max7d"] = P.rolling(7).max()
    for l in [1, 2, 3]:            d[f"P_lead{l}"] = P.shift(-l)
    for l in [1, 2, 3, 7, 15, 30]: d[f"Q_lag{l}"] = q.shift(l)
    for l in [1, 2, 3, 7, 15]:     d[f"Q_lead{l}"] = q.shift(-l)
    d["P_x_Qlag1"] = d["prcptcion"] * d["Q_lag1"]
    d["evento_lluvia"] = (d["prcptcion"] > 10).astype(int)
    d["Q_log"] = np.log1p(caudal)
    imp = IterativeImputer(estimator=XGBRegressor(**hp_xgb, objective="reg:squarederror", random_state=42,
                                                  n_jobs=-1, verbosity=0), max_iter=5, random_state=42)
    return imp.fit_transform(d.values)[:, -1]


def distancia_observado(s, idx, ocultos=None):
    vis = s.obs if ocultos is None else s.obs & ~ocultos
    pv = np.where(vis)[0]
    if len(pv) == 0 or len(idx) == 0:
        return np.full(len(idx), 10**6)
    j = np.searchsorted(pv, idx)
    antes = np.where(j > 0, idx - pv[np.clip(j - 1, 0, len(pv) - 1)], 10**6)
    despues = np.where(j < len(pv), pv[np.clip(j, 0, len(pv) - 1)] - idx, 10**6)
    return np.minimum(antes, despues)


def combinar(p_red, p_ml, dist, metodo):
    """Ensamble en escala log1p. 'promedio': 50 % red + 50 % árboles; 'distancia': árboles si el día
    tiene un observado a 1 día, red si no."""
    if metodo == "distancia":
        return np.where(dist <= 1, p_ml, p_red)
    return 0.5 * p_red + 0.5 * p_ml


# ── Métricas ─────────────────────────────────────────────────────────────────
def metricas(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if len(obs) < 3 or np.std(obs) == 0:
        return dict(NSE=np.nan, KGE=np.nan, MAE=np.nan, n=len(obs))
    r = np.corrcoef(obs, sim)[0, 1]
    return dict(NSE=1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2),
                KGE=1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2),
                MAE=float(np.mean(np.abs(obs - sim))), n=len(obs))


def validar_en_datos(s, modelo, esc, hp_xgb, metodo="promedio", frac=0.10, semilla=2026):
    """Valida un modelo YA ENTRENADO con los datos cargados: oculta ~10 % de los días observados
    (bloques de 1–3 días) en todas las entradas, los predice y compara con lo medido.
    Los árboles se reajustan sin esos días; la red no se reentrena. Devuelve una lista de filas."""
    val = mascara_validacion(s, frac=frac, semilla=semilla)
    i_val = s.idx_obs[val[s.idx_obs]]
    if len(i_val) < 10:
        return []
    s.fijar_climatologia(ocultos=val)                    # el relleno no usa los días ocultos
    try:
        p_red, _ = predecir_red(s, modelo, esc, i_val, ocultos=val)
    finally:
        s.fijar_climatologia()
    p_arb = prediccion_arboles(s, hp_xgb, ocultos=val)[i_val]
    p_ens = combinar(p_red, p_arb, distancia_observado(s, i_val, ocultos=val), metodo)
    obs = s.caudal[i_val]
    filas = []
    for nombre, p in [("Ensamble 50/50 (modelo final)", p_ens), ("Red preentrenada sola", p_red),
                      ("Árboles (reentrenados con sus datos)", p_arb)]:
        m = metricas(obs, a_m3s(p))
        filas.append({"Método": nombre, "NSE": m["NSE"], "KGE": m["KGE"], "MAE (m³/s)": m["MAE"], "Días": m["n"]})
    return filas


NOMBRES_VARIABLES = {"Q_log_input": "Caudal", "prcptcion": "Precipitación", "tmp_mdia": "Temperatura media",
                     "hmd_rel_mdia": "Humedad relativa media", "evp_clclada": "Evaporación",
                     "rdcion_slar": "Radiación solar", "P_7d": "Lluvia acumulada 7 días",
                     "P_30d": "Lluvia acumulada 30 días"}


def fuera_de_rango(s, esc, tolerancia=0.05):
    """Compara los datos cargados con el rango con que se entrenó la red (escaladores MinMax).
    Devuelve una tabla con el % de días fuera de [−tolerancia, 1 + tolerancia] en escala normalizada."""
    filas = []
    columnas = [(c, s.arr[:, j], esc["sx_scale"][j], esc["sx_min"][j]) for j, c in enumerate(FEATURES)
                if c in NOMBRES_VARIABLES]
    columnas += [(c, s.pext[:, j], esc["sp_scale"][j], esc["sp_min"][j]) for j, c in enumerate(FEATURES_P)]
    for c, v, sc, mn in columnas:
        if c == "Q_log_input":
            v = s.qlog[s.obs]                            # solo caudales observados
        x = v * sc + mn
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        lo, hi = -mn / sc, (1 - mn) / sc                 # rango original en unidades de la variable
        if c == "Q_log_input":
            lo, hi = np.expm1(lo), np.expm1(hi)
        filas.append({"Variable": NOMBRES_VARIABLES[c],
                      "% de días fuera del rango": 100 * float(np.mean((x < -tolerancia) | (x > 1 + tolerancia))),
                      "Rango del entrenamiento": f"{lo:,.2f} a {hi:,.2f}"})
    return filas


def a_m3s(p_log):
    return np.maximum(np.expm1(np.clip(p_log, 0, 20)), 0)


# ── Reconstrucción ───────────────────────────────────────────────────────────
def dias_a_reconstruir(s, umbral):
    """Vacíos internos (con observado antes y después) de hasta `umbral` días, con ventana completa.
    Devuelve (idx, motivo por día no reconstruido)."""
    motivo = np.array([""] * s.n, dtype=object); recon = np.zeros(s.n, bool)
    i = 0
    while i < s.n:
        if not s.obs[i]:
            j = i
            while j < s.n and not s.obs[j]:
                j += 1
            interno = s.obs[:i].any() and s.obs[j:].any()
            if not interno:
                motivo[i:j] = "No reconstruido (vacío al inicio/final de la serie)"
            elif j - i > umbral:
                motivo[i:j] = f"No reconstruido (más largo que {umbral} días)"
            else:
                recon[i:j] = True
            i = j
        else:
            i += 1
    borde = np.zeros(s.n, bool); borde[:WINDOW] = True; borde[s.n - HORIZON:] = True
    motivo[recon & borde] = "No reconstruido (sin ventana completa)"
    recon &= ~borde
    return np.where(recon)[0], motivo


def reconstruir(s, modelo, esc, hp_xgb, metodo, umbral, p_ml=None):
    """Serie final: observados intactos y vacíos reales reconstruidos con el ensamble."""
    idx, motivo = dias_a_reconstruir(s, umbral)
    s.fijar_climatologia()
    p_red, _ = predecir_red(s, modelo, esc, idx)
    if p_ml is None:
        p_ml = prediccion_arboles(s, hp_xgb)
    pm = p_ml[idx]
    dist = distancia_observado(s, idx)
    p_ens = combinar(p_red, pm, dist, metodo)
    caudal = s.caudal.copy(); caudal[idx] = a_m3s(p_ens)
    fuente = np.where(s.obs, "Observado", motivo).astype(object)
    etiqueta = "Ensamble: promedio simple" if metodo == "promedio" else "Ensamble: selección por distancia"
    fuente[idx] = f"Reconstruido ({etiqueta})"
    assert np.allclose(caudal[s.obs], s.caudal[s.obs]), "Un valor observado cambió"
    out = pd.DataFrame({"Fecha": s.fechas, "Caudal_m3s": caudal, "Fuente": fuente}).set_index("Fecha")
    for nombre, v in [("Pred_red_m3s", p_red), ("Pred_arboles_m3s", pm)]:
        col = np.full(s.n, np.nan); col[idx] = a_m3s(v); out[nombre] = col
    out["Dispersion_red_arboles_m3s"] = (out["Pred_red_m3s"] - out["Pred_arboles_m3s"]).abs()
    dcol = np.full(s.n, np.nan); dcol[idx] = dist; out["Dias_al_observado"] = dcol
    return out
