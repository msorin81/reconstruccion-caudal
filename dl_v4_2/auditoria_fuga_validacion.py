"""
AUDITORÍA DE FUGA DE LA VALIDACIÓN CRUZADA (protocolo B) DEL ENSAMBLE v4.2
==========================================================================
Responde a la revisión externa (29-nov-2026). Para cada estación y experimento (E1, E2, E3)
toma la partición 0 de la validación cruzada (mismas particiones que
validacion_cruzada_ensamble.py, semilla 2026) y hace dos pruebas:

1. PRUEBA DE PERTURBACIÓN COMPLETA. Se altera el caudal (+5 en log1p) de TODOS los días
   ocultos (prueba + EarlyStopping) y se reconstruye todo lo que depende del caudal:
   climatología, escaladores, relleno amortiguado, distancias, ventanas de entrenamiento,
   ventanas de prueba, objetivo residual y matriz del método de árboles. Si algo cambia,
   la información de los días ocultos llega al modelo. Debe dar 0,000000.
   Se hace con el escalador sx tal como lo usó la validación (ajustado sobre ARR, cuya
   columna 0 es el caudal rellenado de TODA la serie) y con el escalador corregido
   (columna de caudal ajustada solo con los días visibles).

2. EFECTO LEAVE-ONE-OUT DE LA CLIMATOLOGÍA EN ENTRENAMIENTO. En entrenamiento el día
   objetivo sí está en la climatología (pesa ~1/(años·31)). Se mide cuánto cambia el
   relleno del día t si se quita ese día, frente al tamaño del residuo que aprende la red.

Uso: python auditoria_fuga_validacion.py            (las tres estaciones)
     python auditoria_fuga_validacion.py Santander  (una)
Salida: auditoria_fuga_validacion.xlsx
"""
import os, sys, json, glob
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler

BASE = os.path.dirname(os.path.abspath(__file__))
ESTACIONES = sys.argv[1:] or ["Buga", "Santander", "Totoro"]
K = 10
filas_pert, filas_loo = [], []


def cargar_notebook(carpeta):
    os.chdir(os.path.join(BASE, carpeta))
    nb = json.load(open(sorted(glob.glob("*DL_v4_2_*.ipynb"))[0], encoding="utf-8"))
    g = {}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "PASO 7 — Entrenamiento y validación" in s:
            break
        s = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!")))
        exec(compile(s, "nb", "exec"), g)
    return g


def particiones(g, exp):
    """Idéntico a validacion_cruzada_ensamble.py."""
    N, IDX_OBS = g["N_DIAS"], g["IDX_OBS"]
    rng = np.random.default_rng(2026); p = np.full(N, -1)
    if exp == "E1":
        for k, parte in enumerate(np.array_split(rng.permutation(IDX_OBS), K)):
            p[parte] = k
    else:
        max_l = 3 if exp == "E2" else 100
        i = int(IDX_OBS[0])
        while i <= IDX_OBS[-1]:
            largo = int(rng.integers(1, max_l + 1)); p[i:i + largo] = int(rng.integers(0, K)); i += largo
    p[~np.isin(np.arange(N), IDX_OBS)] = -1
    return p


def climatologia(qlog, obs, doy, ocultos):
    m = obs & ~ocultos
    s_ = pd.Series(qlog[m]).groupby(doy[m]).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    v = np.concatenate([s_.values[-15:], s_.values, s_.values[:15]])
    return pd.Series(v).rolling(31, center=True).mean().values[15:-15][doy - 1]


def q_log_input(caudal, fechas):
    """Columna 0 de ARR tal como la arma el notebook (caudal log1p rellenado con la media del día del año)."""
    q = pd.Series(np.log1p(caudal), index=fechas)
    return q.fillna(q.groupby(fechas.dayofyear).transform("mean")).fillna(q.mean()).values.astype(np.float32)


def variables_arbol(g, caudal):
    P = g["df_full"]["prcptcion"]; q = pd.Series(caudal, index=g["FECHAS"])
    d = g["df_full"][["tmp_mdia", "hmd_rel_mdia", "evp_clclada", "rdcion_slar", "prcptcion",
                      "mes_sin", "mes_cos", "dia_sin", "dia_cos"]].copy()
    for l in [1, 2]: d[f"P_lag{l}"] = P.shift(l)
    for v in [3, 7, 30]: d[f"P_{v}d"] = P.rolling(v).sum()
    d["P_max7d"] = P.rolling(7).max()
    for l in [1, 2, 3]: d[f"P_lead{l}"] = P.shift(-l)
    for l in [1, 2, 3, 7, 15, 30]: d[f"Q_lag{l}"] = q.shift(l)
    for l in [1, 2, 3, 7, 15]: d[f"Q_lead{l}"] = q.shift(-l)
    d["P_x_Qlag1"] = d["prcptcion"] * d["Q_lag1"]
    d["evento_lluvia"] = (d["prcptcion"] > 10).astype(int)
    d["Q_log"] = np.log1p(caudal)
    return d.values.astype(float)


def todo_lo_que_ve_el_modelo(g, caudal, ocultos, i_tr, i_pr, i_es, sx_corregido):
    """Reconstruye todas las entradas de un pliegue a partir de la serie 'caudal'."""
    qlog = np.log1p(caudal); obs = g["OBS"]
    g["QLOG"] = qlog
    g["ARR"] = g["ARR0"].copy(); g["ARR"][:, 0] = q_log_input(caudal, g["FECHAS"])
    g["CLIM"] = climatologia(qlog, obs, g["DOY"], ocultos)
    if sx_corregido:   # columna de caudal ajustada solo con días visibles
        a = g["ARR"].copy(); vis = obs & ~ocultos
        a[~vis, 0] = np.nanmean(qlog[vis]); sx = MinMaxScaler().fit(a)
    else:              # como en validacion_cruzada_ensamble.py
        sx = MinMaxScaler().fit(g["ARR"])
    sp = MinMaxScaler().fit(g["PEXT"])
    out = {"climatologia": g["CLIM"].copy(), "escalador sx (min, escala)": np.r_[sx.min_, sx.scale_]}
    X_pr, b_pr = g["construir_secuencias_v4"](i_pr, sx, sp, ocultos=ocultos)
    X_es, b_es = g["construir_secuencias_v4"](i_es, sx, sp, ocultos=ocultos)
    r2 = np.random.default_rng(42); Xs, bs = [], []
    for modo in g["MODOS_ENTRENAMIENTO"]:
        X_, b_ = g["construir_secuencias_v4"](i_tr, sx, sp, ocultos=ocultos, modo=modo, rng=r2)
        Xs.append(X_); bs.append(b_)
    X_tr, b_tr = np.concatenate(Xs), np.concatenate(bs)
    yl = np.tile(qlog[i_tr], len(g["MODOS_ENTRENAMIENTO"]))
    out.update({"X entrenamiento (3 modos)": X_tr, "relleno entrenamiento": b_tr,
                "objetivo residual entrenamiento": yl - b_tr,
                "X EarlyStopping": X_es, "relleno EarlyStopping": b_es,
                "X prueba (incluye canal de distancias)": X_pr, "relleno prueba (base amortiguada)": b_pr})
    vis_q = caudal.copy(); vis_q[ocultos] = np.nan
    out["matriz árboles (rezagos, acumulados, Q visible)"] = variables_arbol(g, vis_q)
    return out


def dif(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) & np.isnan(b))
    return float(np.nanmax(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0


for est in ESTACIONES:
    print(f"\n=== {est} ===", flush=True)
    g = cargar_notebook(est)
    g["ARR0"] = g["ARR"].copy(); CAUDAL0 = g["CAUDAL"].copy()
    assert g["FEATURES_V2"][0] == "Q_log_input"
    n_anios = len(np.unique(g["FECHAS"][g["OBS"]].year))
    for exp in ["E1", "E2", "E3"]:
        p = particiones(g, exp); k = 0
        prueba, estop = p == k, p == (k + 1) % K; ocultos = prueba | estop
        i_pr, i_es = np.where(prueba)[0], np.where(estop)[0]
        i_tr = g["IDX_OBS"][~ocultos[g["IDX_OBS"]]]
        alterado = CAUDAL0.copy(); alterado[ocultos] = np.expm1(np.log1p(alterado[ocultos]) + 5.0)
        for corr in (False, True):
            A = todo_lo_que_ve_el_modelo(g, CAUDAL0, ocultos, i_tr, i_pr, i_es, corr)
            B = todo_lo_que_ve_el_modelo(g, alterado, ocultos, i_tr, i_pr, i_es, corr)
            for comp in A:
                filas_pert.append(dict(Estacion=est, Experimento=exp, Particion=k,
                                       Escalador_sx="corregido (solo visibles)" if corr else "como en la validación",
                                       Componente=comp, Cambio_maximo=dif(A[comp], B[comp])))
            print(f"  {exp} sx {'corregido' if corr else 'original '}: cambio máx = "
                  f"{max(dif(A[c], B[c]) for c in A):.6f}", flush=True)

        # Efecto leave-one-out de la climatología (con la serie original)
        g["QLOG"] = np.log1p(CAUDAL0); g["ARR"] = g["ARR0"].copy()
        g["CLIM"] = climatologia(g["QLOG"], g["OBS"], g["DOY"], ocultos)
        sx = MinMaxScaler().fit(g["ARR"]); sp = MinMaxScaler().fit(g["PEXT"])
        muestra = np.random.default_rng(1).choice(i_tr, size=min(300, len(i_tr)), replace=False)
        _, b_in = g["construir_secuencias_v4"](muestra, sx, sp, ocultos=ocultos)
        b_loo = np.empty(len(muestra)); clim_ok = g["CLIM"].copy()
        for j, i in enumerate(muestra):
            oc = ocultos.copy(); oc[i] = True
            g["CLIM"] = climatologia(g["QLOG"], g["OBS"], g["DOY"], oc)
            b_loo[j] = g["construir_secuencias_v4"](np.array([i]), sx, sp, ocultos=ocultos)[1][0]
        g["CLIM"] = clim_ok
        res = g["QLOG"][muestra] - b_in
        filas_loo.append(dict(Estacion=est, Experimento=exp, Anios_observados=n_anios,
                              Dias_muestra=len(muestra),
                              Cambio_medio_relleno_log=float(np.mean(np.abs(b_in - b_loo))),
                              Cambio_max_relleno_log=float(np.max(np.abs(b_in - b_loo))),
                              Residuo_medio_abs_log=float(np.mean(np.abs(res))),
                              Cambio_relativo_pct=float(100 * np.mean(np.abs(b_in - b_loo)) / np.mean(np.abs(res)))))
        print(f"  {exp} leave-one-out: cambio medio del relleno {filas_loo[-1]['Cambio_medio_relleno_log']:.5f} "
              f"log = {filas_loo[-1]['Cambio_relativo_pct']:.2f} % del residuo", flush=True)

os.chdir(BASE)
pert = pd.DataFrame(filas_pert); loo = pd.DataFrame(filas_loo)
resumen = pert.groupby(["Estacion", "Experimento", "Escalador_sx"])["Cambio_maximo"].max().unstack()
pd.set_option("display.width", 200)
print("\nCAMBIO MÁXIMO EN TODO LO QUE VE EL MODELO (debe ser 0):\n", resumen.to_string())
print("\nComponentes con cambio distinto de 0:\n",
      pert[pert.Cambio_maximo > 0].to_string(index=False))
print("\nLEAVE-ONE-OUT:\n", loo.round(5).to_string(index=False))
with pd.ExcelWriter("auditoria_fuga_validacion.xlsx", engine="openpyxl") as w:
    resumen.to_excel(w, sheet_name="Resumen_perturbacion")
    pert.to_excel(w, sheet_name="Perturbacion_detalle", index=False)
    loo.to_excel(w, sheet_name="Leave_one_out", index=False)
print("\n→ auditoria_fuga_validacion.xlsx\nFIN")
