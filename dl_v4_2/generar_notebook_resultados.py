"""Genera y ejecuta resultados_finales.ipynb: notebook de presentación que SOLO lee los resultados ya
calculados (no entrena nada). Funciona en DL_v4/ y en dl_v4_2/ del repositorio.
Uso: python generar_notebook_resultados.py            (genera y ejecuta)
     python generar_notebook_resultados.py --sin-ejecutar
"""
import os, sys
import nbformat as nbf

AQUI = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: C.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Resultados finales: reconstrucción de caudal sin fuga de datos

Este notebook **solo lee** los resultados ya calculados por los scripts (`validacion_cruzada_ensamble.py`,
`reconstruccion_final.py`, `auditoria_fuga_validacion.py`, `consolidar_resultados.py`). No entrena ningún modelo:
corre en segundos.

**Modelo final:** ensamble de la red recurrente v4.2 (Buga: BiLSTM; Santander y Totoró: CNN-BiLSTM) con el método
de árboles sin fuga (IterativeImputer + XGBoost), combinados con una **regla única** en las tres estaciones:
promedio 50/50 en log(1+Q).

**Tipos de vacío evaluados:** E1 = días aislados · E2 = vacíos de hasta 3 días · E3 = vacíos de hasta 100 días.

**Protocolo B (oficial):** validación cruzada de 10 particiones; los días observados se ocultan en todas las
entradas de los modelos y cada día se evalúa una sola vez.

Contenido:
1. Modelo final por estación
2. Resultado oficial
3. Comparación de métodos
4. NSE con condición declarada
5. Auditoría de fuga
6. Antes y después de la auditoría
7. Series reconstruidas
8. Buga 2010: por qué baja el NSE
""")

code("""
import os, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

ESTACIONES = {"Buga": "BiLSTM_v2 v4.2", "Santander": "CNN_BiLSTM_v2 v4.2", "Totoro": "CNN_BiLSTM_v2 v4.2"}
NOMBRE = {"Buga": "Buga", "Santander": "Santander de Quilichao", "Totoro": "Totoró"}
FINAL = "Ensamble: promedio simple"
EXPS = ["E1", "E2", "E3"]

def ruta(archivo, est=None):
    \"\"\"Busca el archivo en la estructura local (DL_v4/<estación>/) o en la del repositorio (dl_v4_2/resultados/).\"\"\"
    for c in ([os.path.join(est, archivo)] if est else []) + [archivo, os.path.join("resultados", archivo)]:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(archivo)

def cv(est, exp):
    return pd.read_excel(ruta(f"validacion_cruzada_{exp}_{est}.xlsx", est), sheet_name="Resumen", index_col=0)

CV = {(e, x): cv(e, x) for e in ESTACIONES for x in EXPS}
TABLA = ruta("tabla_resultados_finales.xlsx")
print("Carpeta de trabajo:", os.path.basename(os.getcwd()))
print("Validaciones cargadas:", len(CV), "| tabla consolidada:", TABLA)
""")

md("""
## 1. Modelo final por estación

NSE medio de E1, E2 y E3 del modelo final frente a sus dos componentes por separado. El ensamble supera a la red
sola y a los árboles en las tres estaciones; la ventaja es mayor donde los árboles colapsan en vacíos largos.
""")
code("""
filas = []
for est, red in ESTACIONES.items():
    media = lambda m: np.mean([CV[(est, x)].loc[m, "NSE"] for x in EXPS])
    filas.append({"Estación": NOMBRE[est], "Red": red.split(" ")[0].replace("_v2", ""),
                  "Modelo final (ensamble 50/50)": media(FINAL), "Red v4.2 sola": media(red),
                  "Árboles sin fuga": media("ML estricto")})
resumen = pd.DataFrame(filas).set_index("Estación")
display(resumen.round(3))

ax = resumen.drop(columns="Red").plot.bar(figsize=(10, 4.5), color=["#2E74B5", "#A6A6A6", "#D9D9D9"],
                                          edgecolor="#7F7F7F", rot=0)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}".replace(".", ","), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_ylabel("NSE medio (E1, E2 y E3)"); ax.set_xlabel(""); ax.set_ylim(0, 0.7)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
ax.set_title("El modelo final supera a sus dos componentes en las tres estaciones")
plt.tight_layout(); plt.show()
""")

md("""
## 2. Resultado oficial

NSE, KGE y MAE del modelo final con **todos los días** de la serie. Es la tabla que va en el capítulo de resultados.
""")
code("""
rmf = pd.read_excel(TABLA, sheet_name="Resultados_modelo_final")
oficial = rmf[rmf.Condicion == "todos los días"].set_index("Estacion")
display(oficial[["NSE E1", "NSE E2", "NSE E3", "KGE E1", "MAE E1"]].round(3))
""")

md("""
## 3. Comparación de métodos (protocolo B)

Todos los métodos evaluados con el mismo protocolo. Los árboles ganan o empatan en días aislados, pero colapsan en
vacíos largos (E3); la red y los ensambles se mantienen positivos. La fila *ML notebook* calcula los rezagos antes de
ocultar y deja pasar el caudal de otros días ocultos: se muestra solo como referencia, **no es comparable**.
""")
code("""
metodos = [FINAL, "Ensamble: selección por distancia", "Ensamble: pesos por distancia (propuesto)", "RED",
           "ML estricto", "Interpolación lineal", "Relleno amortiguado (sin red)", "ML notebook (rezagos antes de ocultar)"]
comp = {}
for est, red in ESTACIONES.items():
    for x in EXPS:
        r = CV[(est, x)]["NSE"]
        comp[(NOMBRE[est], x)] = [r.get(red if m == "RED" else m, np.nan) for m in metodos]
comp = pd.DataFrame(comp, index=[("Red v4.2 sola" if m == "RED" else m) for m in metodos])
display(comp.round(3))
""")

md("""
## 4. NSE con condición declarada

El **mismo modelo final** evaluado en un tramo o sin los picos aislados de un día (caudal más de 5 veces el del día
anterior que al día siguiente cae a menos de la mitad; criterio fijado antes de calcular). No son máximos escogidos
entre métodos: cada valor se cita con su condición.
""")
code("""
display(rmf.set_index(["Estacion", "Condicion"])[["NSE E1", "NSE E2", "NSE E3", "KGE E1"]].round(3))
""")

md("""
## 5. Auditoría de fuga

`auditoria_fuga_validacion.py` altera el caudal (+5 en log) de **todos** los días ocultos de un pliegue y reconstruye
todo lo que ve el modelo: climatología, escaladores, relleno amortiguado, canales de distancia, ventanas, objetivo
residual y matriz de los árboles. Si nada cambia, la información de los días ocultos no llega al modelo.

- Con el escalador como estaba, el canal de caudal tomaba su rango de los días ocultos (cambio distinto de 0).
- Con el escalador corregido (solo días visibles), el cambio es **0,000000** en todos los componentes.
""")
code("""
aud = ruta("auditoria_fuga_validacion.xlsx")
pert = pd.read_excel(aud, sheet_name="Perturbacion_detalle")
display(pert.pivot_table(index=["Estacion", "Experimento"], columns="Escalador_sx", values="Cambio_maximo", aggfunc="max"))
print("Componentes que cambian con el escalador corregido:",
      int((pert[pert.Escalador_sx.str.startswith("corregido")].Cambio_maximo > 0).sum()))
""")
md("""
**Climatología sin el propio día (leave-one-out).** En entrenamiento, el día objetivo estaba en la climatología de su
relleno. El efecto medido es del orden del 0,1 % del residuo que aprende la red; aun así se corrigió.
""")
code("""
loo = pd.read_excel(aud, sheet_name="Leave_one_out")
display(loo[["Estacion", "Experimento", "Cambio_medio_relleno_log", "Residuo_medio_abs_log", "Cambio_relativo_pct"]].round(5))
""")

md("""
## 6. Antes y después de la auditoría

NSE del modelo final antes y después de las correcciones. Solo disponible en la carpeta local (`DL_v4`), donde se
guardaron los resultados anteriores en `<estación>/antes_auditoria_2026-11-29/`. Antes, Totoró usaba la selección por
distancia; después, la regla única.
""")
code("""
filas = []
for est in ESTACIONES:
    carpeta = os.path.join(est, "antes_auditoria_2026-11-29")
    if not os.path.isdir(carpeta):
        continue
    for x in EXPS:
        antes = pd.read_excel(os.path.join(carpeta, f"validacion_cruzada_{x}_{est}.xlsx"), sheet_name="Resumen", index_col=0)["NSE"]
        m_antes = "Ensamble: selección por distancia" if est == "Totoro" else FINAL
        filas.append({"Estación": NOMBRE[est], "Vacío": x, "Antes": antes[m_antes],
                      "Después": CV[(est, x)].loc[FINAL, "NSE"]})
if filas:
    ad = pd.DataFrame(filas); ad["Diferencia"] = ad["Después"] - ad["Antes"]
    display(ad.set_index(["Estación", "Vacío"]).round(3))
else:
    print("No están los resultados anteriores (estructura del repositorio): ver el historial de la etiqueta v1.2-tesis.")
""")

md("""
## 7. Series reconstruidas

Solo se reconstruyen vacíos internos (con caudal observado antes y después) de hasta el umbral de cada estación:
100 días en Buga y Totoró, 30 en Santander. Los valores observados no se modifican.
""")
code("""
fig, axes = plt.subplots(3, 1, figsize=(14, 9))
for ax, est in zip(axes, ESTACIONES):
    s = pd.read_excel(ruta(f"{est}_caudal_reconstruccion_final.xlsx", est), sheet_name="Serie", parse_dates=["Fecha"])
    print(f"{NOMBRE[est]}:", s.Fuente.str.split(" \\\\(").str[0].value_counts().to_dict())
    obs = s.Fuente == "Observado"; rec = s.Fuente.str.startswith("Reconstruido")
    ax.plot(s.Fecha, s.Caudal_m3s.where(obs), lw=0.6, color="steelblue", label="Observado")
    ax.scatter(s.Fecha[rec], s.Caudal_m3s[rec], s=6, color="crimson", zorder=3, label=f"Reconstruido ({int(rec.sum())} días)")
    ax.set_title(NOMBRE[est], loc="left", fontweight="bold"); ax.set_ylabel("m³/s")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper right")
plt.tight_layout(); plt.show()
""")

md("""
## 8. Buga 2010: por qué baja el NSE en la serie completa

En 2016–2018 el modelo final de Buga obtiene NSE 0,74 en días aislados; en toda la serie, 0,49. La caída viene sobre
todo de 2010: picos de un solo día de hasta 44,4 m³/s con poca lluvia registrada, que regresan casi a su nivel al día
siguiente. Todos los métodos fallan en ese año, lo que apunta a los datos y no a un modelo en particular.
""")
code("""
d = pd.read_excel(ruta("validacion_cruzada_E1_Buga.xlsx", "Buga"), sheet_name="Predicciones_diarias", parse_dates=["Fecha"])
d["Año"] = d.Fecha.dt.year
nse = lambda o, p: 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)
por_anio = d.groupby("Año")[["Caudal_obs", FINAL, "ML estricto"]].apply(lambda g: pd.Series({"NSE ensamble": nse(g.Caudal_obs, g[FINAL]),
                                                      "NSE árboles": nse(g.Caudal_obs, g["ML estricto"]),
                                                      "Caudal máx (m³/s)": g.Caudal_obs.max(), "Días": len(g)}))
display(por_anio.round(2))
x = d[d.Año == 2010]
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(x.Fecha, x.Caudal_obs, color="steelblue", lw=1, label="Caudal observado")
ax.scatter(x.Fecha, x[FINAL], s=8, color="crimson", zorder=3, label="Ensamble (validación cruzada, día oculto)")
ax.set_ylabel("m³/s"); ax.set_title("Buga 2010", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
plt.tight_layout(); plt.show()
""")

md("""
## Conclusión

- El modelo final (ensamble 50/50) obtiene NSE de 0,49, 0,66 y 0,78 en días aislados en Buga, Santander y Totoró
  con toda la serie, y 0,74–0,79 con condición declarada.
- La auditoría de perturbación completa da 0,000000: ningún dato de los días ocultos llega al modelo.
- Limitación declarada: la arquitectura de cada estación se eligió con el protocolo A, cuyos días también se evalúan
  en el B; el sesgo es pequeño porque las arquitecturas difieren en 0,02 NSE o menos en E1 y E2.
- Los vacíos largos (E3) se reconstruyen con desempeño bajo en todas las estaciones.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
salida = os.path.join(AQUI, "resultados_finales.ipynb")
if "--sin-ejecutar" not in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": AQUI}}).execute()
nbf.write(nb, salida)
print("→", salida)
