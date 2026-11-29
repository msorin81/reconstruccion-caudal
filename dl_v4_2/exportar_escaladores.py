"""Exporta los escaladores de los modelos finales (reconstruccion_final.py) a JSON para la aplicación.
Lee los escaladores que guarda reconstruccion_final.py (escaladores_final_{EST}.json) y verifica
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

# ── Escaladores guardados por reconstruccion_final.py (con las correcciones A y B) ──
salida = json.load(open(f"escaladores_final_{ESTACION}.json", encoding="utf-8"))
def esc(mn, sc):
    m = MinMaxScaler(); m.min_, m.scale_ = np.array(mn), np.array(sc)
    m.n_features_in_ = len(mn); return m
sx, sp, sr = esc(salida["sx_min"], salida["sx_scale"]), esc(salida["sp_min"], salida["sp_scale"]),              esc(salida["sr_min"], salida["sr_scale"])
g["fijar_climatologia"](N)                         # la reconstrucción usa todos los observados

# ── Verificación: la red con estos escaladores reproduce la serie final ─────
serie = pd.read_excel(f"{ESTACION}_caudal_reconstruccion_final.xlsx", sheet_name="Serie")
serie = serie[serie["Fuente"].str.startswith("Reconstruido")]
# por fecha: la serie publicada puede tener más filas que la del notebook (observados restaurados)
idx_rec = g["FECHAS"].get_indexer(pd.to_datetime(serie["Fecha"]))
assert (idx_rec >= 0).all(), "Fechas reconstruidas fuera del calendario del notebook"
modelo = tf.keras.models.load_model(f"modelo_final_{ARQ}_{ESTACION}.keras")
X, b = g["construir_secuencias_v4"](idx_rec, sx, sp)
p = np.maximum(np.expm1(b + sr.inverse_transform(modelo.predict(X, verbose=0).reshape(-1, 1)).ravel()), 0)
ref = serie[f"Pred: {ARQ} v4.2"].values
dif = float(np.max(np.abs(p - ref))) if len(ref) else 0.0
print(f"{ESTACION}: diferencia máxima con la serie publicada = {dif:.6f} m3/s")
assert dif < 1e-3, "Los escaladores no reproducen la serie final"

os.makedirs(os.path.join(BASE, "modelos_app"), exist_ok=True)
json.dump(salida, open(os.path.join(BASE, "modelos_app", f"escaladores_{ESTACION}.json"), "w", encoding="utf-8"), indent=1)
import shutil
shutil.copy(f"modelo_final_{ARQ}_{ESTACION}.keras", os.path.join(BASE, "modelos_app", f"modelo_final_{ARQ}_{ESTACION}.keras"))
print("exportado")
