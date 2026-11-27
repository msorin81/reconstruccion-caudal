"""
Restaura en la serie final los caudales OBSERVADOS del archivo original que la limpieza de los
cuadernos había descartado.

Problema: los cuadernos (desde la v2) eliminaban las filas con variables climáticas faltantes, y con
ellas su caudal medido. La corrección de calendario de la v4.2 devolvió esas fechas como días sin
caudal y el modelo las reconstruyó. En Totoró afectó 186 días dentro de la serie y 316 días previos
(ene–nov 2005) que quedaron fuera. No es una fuga de datos, pero descarta mediciones reales.

Corrección: todo día con caudal en el archivo original queda como "Observado" con su valor medido.
Los días que solo existían en el archivo original se agregan a la serie. Las predicciones de los
días restaurados se borran. Las métricas de validación no cambian (se calcularon con días observados).

Uso (desde DL_v4): python restaurar_observados.py <Buga|Santander|Totoro>
"""
import os, sys
import numpy as np, pandas as pd

EST = sys.argv[1]
BASE = os.path.dirname(os.path.abspath(__file__))
ARCH = {"Buga": ("Buga variables explicativas Cenicaña caudal Ideam.xlsx", "Caudal (m^3/s)"),
        "Santander": ("Santander Quilichao variables explicativas Cenicaña caudal Ideam.xlsx", "m^3/s"),
        "Totoro": ("Totoro_Variables.xlsx", "Caudal (m^3/s)")}[EST]
ruta = os.path.join(BASE, EST, f"{EST}_caudal_reconstruccion_final.xlsx")
hojas = pd.read_excel(ruta, sheet_name=None)
serie = hojas["Serie"].copy(); serie["Fecha"] = pd.to_datetime(serie["Fecha"]); serie = serie.set_index("Fecha")

raw = pd.read_excel(os.path.join(BASE, EST, ARCH[0]), sheet_name="Data")
raw["Fecha_"] = pd.to_datetime(raw["Fecha_"])
q = raw.drop_duplicates("Fecha_").set_index("Fecha_")[ARCH[1]].astype(float).dropna()

# 1) Días de la serie con caudal original que no figuraban como observados
dentro = q.index.intersection(serie.index)
cambiar = [d for d in dentro if serie.at[d, "Fuente"] != "Observado"]
# 2) Días con caudal original fuera de la serie
fuera = q.index.difference(serie.index)

cols_pred = [c for c in serie.columns if c.startswith(("Pred:", "Dispersión", "Días al"))]
for d in cambiar:
    serie.at[d, "Caudal_m3s"] = q[d]; serie.at[d, "Fuente"] = "Observado"
    serie.loc[d, cols_pred] = np.nan
if len(fuera):
    nuevas = pd.DataFrame(index=fuera, columns=serie.columns)
    nuevas["Caudal_m3s"] = q[fuera].values; nuevas["Fuente"] = "Observado"
    serie = pd.concat([serie, nuevas]).sort_index()
    calendario = pd.date_range(serie.index.min(), serie.index.max(), freq="D")
    serie = serie.reindex(calendario)
    sin = serie["Fuente"].isna()
    serie.loc[sin, "Fuente"] = "No reconstruido (fuera del periodo modelado)"
serie.index.name = "Fecha"

# Verificaciones
obs = serie["Fuente"] == "Observado"
assert np.allclose(serie.loc[q.index.intersection(serie.index), "Caudal_m3s"].astype(float),
                   q[q.index.intersection(serie.index)]), "Algún observado no coincide con el archivo original"
assert (serie.loc[q.index, "Fuente"] == "Observado").all()
print(f"{EST}: restaurados dentro de la serie {len(cambiar)} | agregados fuera {len(fuera)} | "
      f"observados {int(obs.sum())} | reconstruidos {int(serie['Fuente'].str.startswith('Reconstruido').sum())} | días {len(serie)}")

if cambiar or len(fuera):
    hojas["Serie"] = serie.reset_index()
    v = hojas["Vacios"]
    with pd.ExcelWriter(ruta, engine="openpyxl") as w:
        for nombre, df in hojas.items():
            df.to_excel(w, sheet_name=nombre, index=(nombre == "Decision"))
    print("  → actualizado", ruta)
