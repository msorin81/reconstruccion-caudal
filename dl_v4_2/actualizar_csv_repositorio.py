"""Actualiza las series del repositorio (datos/reconstruidos/*.csv) desde las series finales
{EST}_caudal_reconstruccion_final.xlsx (hoja Serie). Solo cambian Caudal_m3s y Fuente; se
verifica que los días observados queden idénticos.
Uso: python actualizar_csv_repositorio.py <carpeta del repositorio>"""
import os, sys
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.abspath(__file__)); REPO = sys.argv[1]
OUT = os.path.join(REPO, "datos", "reconstruidos")
for est in ["Buga", "Santander", "Totoro"]:
    serie = pd.read_excel(os.path.join(BASE, est, f"{est}_caudal_reconstruccion_final.xlsx"), sheet_name="Serie")
    serie["Fecha"] = pd.to_datetime(serie["Fecha"]).dt.strftime("%Y-%m-%d")
    nueva = serie.set_index("Fecha")[["Caudal_m3s", "Fuente"]]
    for tipo in ["caudal_reconstruido", "dataset_completo"]:
        f = os.path.join(OUT, f"{est}_{tipo}.csv")
        d = pd.read_csv(f, dtype=str, keep_default_na=False)   # texto: no altera el formato de otras columnas
        assert set(d["Fecha"]) == set(nueva.index), f"{f}: las fechas no coinciden"
        obs = (d["Fuente"] == "Observado").values
        assert (nueva.loc[d["Fecha"], "Fuente"].values == "Observado").sum() == obs.sum()
        assert (nueva.loc[d.loc[obs, "Fecha"], "Fuente"] == "Observado").all(), "Observados distintos"
        q_obs_antes = d.loc[obs, "Caudal_m3s"].values.copy()
        # solo se reescriben los días NO observados (los observados conservan su valor publicado)
        q = nueva.loc[d.loc[~obs, "Fecha"], "Caudal_m3s"].values
        d.loc[~obs, "Caudal_m3s"] = ["" if np.isnan(v) else repr(round(float(v), 3)) for v in q]
        d.loc[~obs, "Fuente"] = nueva.loc[d.loc[~obs, "Fecha"], "Fuente"].values
        assert np.array_equal(d.loc[obs, "Caudal_m3s"].values, q_obs_antes), "Cambió un observado"
        d.to_csv(f, index=False, encoding="utf-8", lineterminator="\n")
        print(est, tipo, d["Fuente"].value_counts().to_dict())
