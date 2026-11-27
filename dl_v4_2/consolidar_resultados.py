"""
═══════════════════════════════════════════════════════════════════════════════
CONSOLIDACIÓN DE RESULTADOS — mejores NSE VÁLIDOS por estación y tipo de vacío
═══════════════════════════════════════════════════════════════════════════════
Reúne en un solo Excel (tabla_resultados_finales.xlsx) todos los resultados válidos:

  Protocolo A  · bloque cronológico final (notebooks v4.1 / v4.2, métricas agregadas)
  Protocolo B  · validación cruzada de 10 particiones (validacion_cruzada_ensamble.py)
  B por tramo  · protocolo B evaluado solo en el tramo del bloque 70/30 del protocolo A
  B sin picos  · protocolo B excluyendo picos aislados de un día (análisis de sensibilidad)

Criterio de picos aislados (fijado ANTES de calcular): el caudal supera 5 veces el del
día anterior y al día siguiente cae a menos de la mitad (o no hay dato). Solo se excluyen
de la evaluación; la serie no se modifica.

Resultados EXCLUIDOS por tener fuga de datos (no deben usarse en el documento):
  · DL v2 (NSE 0,96–0,99): el caudal del día t estaba en su propia ventana.
  · "ML notebook (rezagos antes de ocultar)": en vacíos de varios días sus rezagos
    contienen el caudal real de los otros días ocultos.

Uso (desde la carpeta DL_v4, después de correr las validaciones):
  python consolidar_resultados.py
Hojas que crea o reemplaza: Resultados_modelo_final, Mejores_NSE_validos, Todos_los_resultados,
                            Picos_aislados
═══════════════════════════════════════════════════════════════════════════════
"""
import os
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
SALIDA = "tabla_resultados_finales.xlsx" if not os.path.isdir("resultados") else os.path.join("resultados", "tabla_resultados_finales.xlsx")

ESTACIONES = {
    "Buga": dict(datos="Buga/Buga variables explicativas Cenicaña caudal Ideam.xlsx", col="Caudal (m^3/s)",
                 red="BiLSTM_v2 v4.2", final="Ensamble: promedio simple", tramo_A="2016-02-17",
                 notebook_A="Buga/2026-11-26-DL_v4_1_Buga.ipynb",
                 agregado_A="Buga/comparacion_v4_1_lineas_base_Buga.xlsx"),
    "Santander": dict(datos="Santander/Santander Quilichao variables explicativas Cenicaña caudal Ideam.xlsx",
                      col="m^3/s", red="CNN_BiLSTM_v2 v4.2", final="Ensamble: promedio simple",
                      tramo_A="2017-09-01", notebook_A="Santander/2026-11-26-DL_v4_2_Santander.ipynb",
                      agregado_A="Santander/comparacion_v4_2_lineas_base_Santander.xlsx"),
    "Totoro": dict(datos="Totoro/Totoro_Variables.xlsx", col="Caudal (m^3/s)", red="CNN_BiLSTM_v2 v4.2",
                   final="Ensamble: selección por distancia", tramo_A="2013-06-19",
                   notebook_A="Totoro/2026-11-26-DL_v4_1_Totoro.ipynb",
                   agregado_A="Totoro/comparacion_v4_1_lineas_base_Totoro.xlsx"),
}
CON_FUGA = {"ML notebook (rezagos antes de ocultar)"}
NOMBRES_A = {"Interp_lineal": "Interpolación lineal", "Base_amortiguada": "Relleno amortiguado (sin red)",
             "XGBoost_mismo_bloque": "Árboles (XGBoost, mismo bloque)"}


def ruta(p):
    """Busca el archivo en su carpeta o, si no está, en resultados/ (estructura del repositorio)."""
    return p if os.path.exists(p) else os.path.join("resultados", os.path.basename(p))


def nse(o, s): return 1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)
def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


filas, picos = [], []
for est, c in ESTACIONES.items():
    # ── Picos aislados (criterio fijo) ──
    d = pd.read_excel(c["datos"], sheet_name="Data").sort_values("Fecha_").set_index("Fecha_")
    d = d[~d.index.duplicated()].asfreq("D")
    Q = d[c["col"]].astype(float)
    es_pico = (Q > 5 * Q.shift(1)) & ((Q.shift(-1) < Q / 2) | Q.shift(-1).isna()) & Q.notna() & Q.shift(1).notna()
    for t in Q[es_pico].index:
        picos.append(dict(Estacion=est, Fecha=t.date(), Q_dia_anterior=Q.shift(1)[t], Q_pico=Q[t],
                          Q_dia_siguiente=Q.shift(-1)[t]))
    # ── Protocolo A (agregado de las 4 divisiones) ──
    a = pd.read_excel(ruta(c["agregado_A"]), sheet_name="Agregado", index_col=0)
    for metodo, fila in a.iterrows():
        for e in ["E1", "E2", "E3"]:
            filas.append(dict(Estacion=est, Protocolo="A · bloque cronológico final (4 divisiones)",
                              Condicion="todos los días", Experimento=e,
                              Metodo=NOMBRES_A.get(metodo, metodo.replace("_v2", " v4.x")),
                              NSE=fila[f"NSE {e} agregado"], KGE=fila[f"KGE {e} agregado"],
                              MAE=fila[f"MAE {e} agregado"], Fuente=c["notebook_A"]))
    # ── Protocolo B: completo, tramo del protocolo A y sin picos ──
    for e in ["E1", "E2", "E3"]:
        cv = pd.read_excel(ruta(f"{est}/validacion_cruzada_{e}_{est}.xlsx"), sheet_name="Predicciones_diarias")
        cv["Fecha"] = pd.to_datetime(cv["Fecha"])
        metodos = [m for m in cv.columns if m not in ("Fecha", "Particion", "Dist_observado_d", "Caudal_obs")]
        condiciones = {
            "todos los días": np.ones(len(cv), bool),
            f"solo tramo del protocolo A (desde {c['tramo_A']})": (cv["Fecha"] >= c["tramo_A"]).values,
            "sin picos aislados (sensibilidad)": ~cv["Fecha"].isin(Q[es_pico].index).values,
        }
        for cond, sel in condiciones.items():
            o = cv.loc[sel, "Caudal_obs"].values
            for m in metodos:
                s = cv.loc[sel, m].values
                filas.append(dict(Estacion=est, Protocolo="B · validación cruzada (10 particiones)",
                                  Condicion=cond, Experimento=e,
                                  Metodo=m.replace(c["red"], f"{c['red']} (red sola)"),
                                  NSE=nse(o, s), KGE=kge(o, s), MAE=np.mean(np.abs(o - s)),
                                  Fuente=f"{est}/validacion_cruzada_ensamble.py → validacion_cruzada_{e}_{est}.xlsx",
                                  Con_fuga="Sí" if m in CON_FUGA else "No"))

todo = pd.DataFrame(filas)
todo["Con_fuga"] = todo["Con_fuga"].fillna("No")
todo[["NSE", "KGE", "MAE"]] = todo[["NSE", "KGE", "MAE"]].round(3)

# ── Mejor NSE válido por estación, experimento y condición ──
validos = todo[todo.Con_fuga == "No"]
mejores = (validos.sort_values("NSE", ascending=False)
           .groupby(["Estacion", "Experimento", "Protocolo", "Condicion"], as_index=False).first()
           .sort_values(["Estacion", "Experimento", "NSE"], ascending=[True, True, False]))

# ── Resultados oficiales del modelo final (protocolo B) ──
final = []
for est, c in ESTACIONES.items():
    sub = todo[(todo.Estacion == est) & (todo.Metodo == c["final"])]
    for cond in sub.Condicion.unique():
        r = sub[sub.Condicion == cond].set_index("Experimento")
        final.append(dict(Estacion=est, Modelo_final=c["final"], Red=c["red"].replace(" v4.2", ""), Condicion=cond,
                          **{f"NSE {e}": r.loc[e, "NSE"] for e in ["E1", "E2", "E3"]},
                          **{f"KGE {e}": r.loc[e, "KGE"] for e in ["E1", "E2", "E3"]},
                          **{f"MAE {e}": r.loc[e, "MAE"] for e in ["E1", "E2", "E3"]}))
final = pd.DataFrame(final)

with pd.ExcelWriter(SALIDA, engine="openpyxl", mode="a" if os.path.exists(SALIDA) else "w",
                    **({"if_sheet_exists": "replace"} if os.path.exists(SALIDA) else {})) as w:
    final.to_excel(w, sheet_name="Resultados_modelo_final", index=False)
    mejores.to_excel(w, sheet_name="Mejores_NSE_validos", index=False)
    todo.to_excel(w, sheet_name="Todos_los_resultados", index=False)
    pd.DataFrame(picos).round(2).to_excel(w, sheet_name="Picos_aislados", index=False)

pd.set_option("display.width", 250)
print(final[["Estacion", "Condicion", "NSE E1", "NSE E2", "NSE E3"]].to_string(index=False))
print()
print(mejores[["Estacion", "Experimento", "Protocolo", "Condicion", "Metodo", "NSE"]].to_string(index=False))
print(f"\n→ Actualizado: {SALIDA}")
