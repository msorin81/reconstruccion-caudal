"""Exporta los escaladores de los modelos finales (reconstruccion_final.py) a JSON para la aplicación.
Reproduce exactamente los pasos y semillas de reconstruccion_final.py (sin reentrenar) y verifica
que, con los escaladores exportados, la red reproduce las predicciones de la serie final publicada.
Uso: python exportar_escaladores.py <Buga|Santander|Totoro>
"""
import os, sys, json, glob
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd

CARPETA = sys.argv[1]
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(BASE, CARPETA))
NOTEBOOK = sorted(glob.glob("*DL_v4_2_*.ipynb"))[0]
g = {}
for c in json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if "PASO 7 — Entrenamiento y validación" in s:
        break
    exec(compile("\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!"))), NOTEBOOK, "exec"), g)

import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
ESTACION = g["ESTACION"]; N, IDX_OBS, OBS, QLOG = g["N_DIAS"], g["IDX_OBS"], g["OBS"], g["QLOG"]
ARQ = {"Buga": "BiLSTM_v2", "Santander": "CNN_BiLSTM_v2", "Totoro": "CNN_BiLSTM_v2"}[ESTACION]

# ── Mismos pasos y semillas que reconstruccion_final.py ─────────────────────
sx = MinMaxScaler().fit(g["ARR"]); sp = MinMaxScaler().fit(g["PEXT"])
g["fijar_climatologia"](N)
rng = np.random.default_rng(2026)
es_mask = np.zeros(N, bool); k = int(IDX_OBS[0])
while k <= IDX_OBS[-1]:
    largo = int(rng.integers(1, 4))
    if rng.random() < 0.10:
        es_mask[k:k + largo] = True
    k += largo
es_mask &= OBS
i_tr = IDX_OBS[~es_mask[IDX_OBS]]
r2 = np.random.default_rng(42); bs, ys = [], []
for modo in g["MODOS_ENTRENAMIENTO"]:
    _, b_ = g["construir_secuencias_v4"](i_tr, sx, sp, ocultos=es_mask, modo=modo, rng=r2)
    bs.append(b_); ys.append(QLOG[i_tr])
b_tr, yl = np.concatenate(bs), np.concatenate(ys)
sr = MinMaxScaler().fit((yl - b_tr).reshape(-1, 1))

# ── Verificación: la red con estos escaladores reproduce la serie final ─────
serie = pd.read_excel(f"{ESTACION}_caudal_reconstruccion_final.xlsx", sheet_name="Serie")
rec = serie["Fuente"].str.startswith("Reconstruido").values
idx_rec = np.where(rec)[0]
modelo = tf.keras.models.load_model(f"modelo_final_{ARQ}_{ESTACION}.keras")
X, b = g["construir_secuencias_v4"](idx_rec, sx, sp)
p = np.maximum(np.expm1(b + sr.inverse_transform(modelo.predict(X, verbose=0).reshape(-1, 1)).ravel()), 0)
ref = serie[f"Pred: {ARQ} v4.2"].values[idx_rec]
dif = float(np.max(np.abs(p - ref))) if len(ref) else 0.0
print(f"{ESTACION}: diferencia máxima con la serie publicada = {dif:.6f} m3/s")
assert dif < 1e-3, "Los escaladores no reproducen la serie final"

salida = dict(estacion=ESTACION, arquitectura=ARQ, features=g["FEATURES_V2"], features_p=g["FEATURES_P"],
              sx_min=sx.min_.tolist(), sx_scale=sx.scale_.tolist(), sp_min=sp.min_.tolist(), sp_scale=sp.scale_.tolist(),
              sr_min=sr.min_.tolist(), sr_scale=sr.scale_.tolist(), tau_dias=g["TAU_DIAS"], ext_dias=g["EXT_DIAS"],
              window=g["WINDOW"], horizon=g["HORIZON"])
os.makedirs(os.path.join(BASE, "modelos_app"), exist_ok=True)
json.dump(salida, open(os.path.join(BASE, "modelos_app", f"escaladores_{ESTACION}.json"), "w", encoding="utf-8"), indent=1)
import shutil
shutil.copy(f"modelo_final_{ARQ}_{ESTACION}.keras", os.path.join(BASE, "modelos_app", f"modelo_final_{ARQ}_{ESTACION}.keras"))
print("exportado")
