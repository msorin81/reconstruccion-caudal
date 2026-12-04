# Reconstrucción de caudal diario con aprendizaje profundo

**Autores:** Oscar Mauricio Montaño Bolaños, Juan José Andrade

**Repositorio:** [https://github.com/msorin81/reconstruccion-caudal](https://github.com/msorin81/reconstruccion-caudal)

**Aplicación web:** [https://reconstruccion-caudal-adbxyjguvpmeuknxtwh8q9.streamlit.app](https://reconstruccion-caudal-adbxyjguvpmeuknxtwh8q9.streamlit.app/)

Repositorio de soporte del trabajo de maestría sobre reconstrucción de series de caudal diario en tres estaciones del suroccidente colombiano: **Buga** (Valle del Cauca), **Santander de Quilichao** y **Totoró** (Cauca).

Contiene los datos de entrada, los cuadernos de Python con todo el proceso (comparación de modelos de árboles, modelos de aprendizaje profundo, validación y reconstrucción), las series finales reconstruidas, los modelos entrenados y una aplicación web interactiva que aplica el modelo final (red recurrente v4.2 + árboles, sin fuga de datos) a nuevos datos.

![Series de caudal reconstruidas con el modelo final para las tres estaciones](docs/banner_series_reconstruidas.png)

> **Versión vigente: v1.4-tesis.** Los resultados de deep learning de la versión v1.0 (NSE 0,93–0,99) tenían **fuga de datos**: la ventana de entrada incluía el caudal real del día que se debía reconstruir. El flujo corregido, los resultados finales y la documentación están en [`dl_v4_2/`](dl_v4_2/); el material de la v1.0 se conserva, como referencia, en [`historico_v1_con_fuga/`](historico_v1_con_fuga/). Ver el [historial de versiones](#historial-de-versiones).

## Resultados principales

El modelo final es un **ensamble híbrido** de la red recurrente v4.2 (relleno amortiguado + corrección con BiLSTM o CNN-BiLSTM) y el método de árboles sin fuga (IterativeImputer + XGBoost). Se combinan con una regla única en las tres estaciones (promedio 50/50 en log(1+Q)) y se evalúan con validación cruzada de 10 particiones, ocultando días al azar en toda la serie, como en el cuaderno de árboles.

NSE con todos los días (E1 = días sueltos, E2 = vacíos de hasta 3 días, E3 = vacíos de hasta 100 días):

| Estación | Modelo final | NSE E1 | NSE E2 | NSE E3 | NSE medio | Red sola | Árboles sin fuga |
|---|---|---:|---:|---:|---:|---:|---:|
| Buga | Ensamble 50/50 (BiLSTM + árboles) | 0.49 | 0.48 | 0.26 | **0.41** | 0.33 | 0.33 |
| Santander de Quilichao | Ensamble 50/50 (CNN-BiLSTM + árboles) | 0.66 | 0.60 | 0.10 | **0.45** | 0.40 | 0.34 |
| Totoró | Ensamble 50/50 (CNN-BiLSTM + árboles) | 0.78 | 0.71 | 0.30 | **0.59** | 0.59 | 0.51 |

El desempeño depende del periodo y de la calidad del registro: en 2016–2018 el modelo final de Buga alcanza NSE 0.74 en días sueltos; excluyendo picos aislados de un día (criterio fijado de antemano), Santander alcanza 0.74 y Totoró 0.79. Son valores del mismo modelo final con una condición declarada, no máximos escogidos entre métodos. En vacíos largos el desempeño es bajo en todas las estaciones. Las tablas completas están en [`dl_v4_2/resultados/tabla_resultados_finales.xlsx`](dl_v4_2/resultados/tabla_resultados_finales.xlsx) y la explicación en [`dl_v4_2/documentacion/`](dl_v4_2/documentacion/).

Los cuadernos de árboles (`01_ml_comparacion_*`) siguen siendo válidos: evalúan días sueltos, donde su NSE es 0.54–0.79. Los modelos ML usan 31 features de ingeniería por fila (lags, leads, interacciones, codificación cíclica) dentro de `IterativeImputer`, optimizados con `RandomizedSearchCV`.

## Series reconstruidas y datasets

Los archivos de [`datos/reconstruidos/`](datos/reconstruidos/) contienen:

- **`*_caudal_reconstruido.csv`** — Solo caudal y fuente (3 columnas)
- **`*_dataset_completo.csv`** — Variables climáticas normalizadas + caudal reconstruido (12 columnas), listos para modelado hidrológico (HEC-HMS, SWAT, etc.)

| Estación | Periodo | Días | Observados | Reconstruidos | Umbral | Sin reconstruir | Dataset completo |
|---|---|---:|---:|---:|---:|---:|---|
| Buga | 2010–2025 | 5 844 | 3 100 | 126 | 100 d | 2 618 | [Buga_dataset_completo.csv](datos/reconstruidos/Buga_dataset_completo.csv) |
| Santander de Quilichao | 2010–2021 | 4 383 | 2 724 | 5 | 30 d | 1 654 | [Santander_dataset_completo.csv](datos/reconstruidos/Santander_dataset_completo.csv) |
| Totoró | 2005–2015 | 4 017 | 3 579 | 73 | 100 d | 365 | [Totoro_dataset_completo.csv](datos/reconstruidos/Totoro_dataset_completo.csv) |

Se reconstruyen solo los vacíos **internos** (con caudal observado antes y después) de hasta el umbral de cada estación. En Santander el umbral es de 30 días porque en vacíos largos ningún método superó un NSE de 0,1. La serie usa un calendario diario continuo: los días que la limpieza original había eliminado aparecen como días sin caudal y sin variables climáticas. La columna `Fuente` indica, para cada día no reconstruido, el motivo.

La descripción de cada columna está en el [diccionario de datos](datos/diccionario_datos.md).

## Estructura

```
├── dl_v4_2/                      ★ Flujo final (red v4.2 + ensamble), resultados, auditoría y documentación
│   ├── resultados_finales.ipynb         Notebook de presentación: tablas y figuras finales (solo lee resultados)
│   └── README_DL_v4_2.md                Orden de ejecución de los scripts
├── app_reconstruccion.py         Aplicación Streamlit (modelo final v4.2 + árboles)
├── metodo_v42.py                 Método final usado por la aplicación (mismo de dl_v4_2)
├── modelos/                      Modelos finales v4.2 y sus escaladores (usados por la aplicación)
├── datos/
│   ├── entrada/                  Variables climáticas (Cenicaña) y caudal observado (IDEAM)
│   ├── reconstruidos/
│   │   ├── *_caudal_reconstruido.csv    Series de caudal (Fecha, Caudal_m3s, Fuente)
│   │   └── *_dataset_completo.csv       Variables climáticas + caudal reconstruido
│   └── diccionario_datos.md
├── notebooks/
│   └── 01_ml_comparacion_*.ipynb        Comparación de modelos de árboles (RF, XGBoost, CatBoost, LightGBM)
├── resultados/
│   ├── hiperparametros/                 Hiperparámetros de la red (Hyperband) y de los árboles (RandomizedSearchCV)
│   └── ablacion/                        Ablación de variables de XGBoost
├── docs/                         Funcionamiento de la aplicación, logo y figura del README
└── historico_v1_con_fuga/        Material de la v1.0 (red v2 con fuga de datos): solo como referencia
```

Los cuadernos se publican con sus salidas guardadas, de modo que las tablas y figuras se pueden consultar directamente en GitHub sin ejecutar nada.

## Modelos de aprendizaje profundo

Cada día a reconstruir recibe una ventana de 23 días (15 previos, el día y 7 posteriores) con 15 canales: el caudal en escala logarítmica rellenado, precipitación, temperatura media, humedad relativa media, evaporación, radiación solar, cuatro variables cíclicas de estacionalidad, un canal de máscara (observado u oculto), la lluvia antecedente de 7 y 30 días y la distancia al caudal observado anterior y siguiente. El caudal del día que se reconstruye **nunca** entra en su ventana: los días sin caudal se rellenan con la climatología más la anomalía de los observados más cercanos, amortiguada con la distancia, y la red predice la corrección sobre ese relleno.

| Modelo | Arquitectura | Parámetros |
|---|---|---:|
| LSTM | LSTM(64) → Dropout → LSTM(32) → Dropout → Dense(8) → Dense(1) | 33 169 |
| BiLSTM (Buga) | BiLSTM(64) → Dropout → BiLSTM(32) → Dropout → Dense(32) → Dense(1) | 84 289 |
| CNN-BiLSTM (Santander y Totoró) | Conv1D(32, k=7) → Dropout → BiLSTM(64) → Dropout → BiLSTM(32) → Dropout → Dense(16) → Dense(1) | 95 329 |

Hiperparámetros de la búsqueda con Hyperband ([`mejores_hp_dl.json`](resultados/hiperparametros/mejores_hp_dl.json)): dropout 0,1, Adam con tasa de aprendizaje 0,001, pérdida MSE. La arquitectura de cada estación se eligió con un criterio fijado de antemano (puesto medio en NSE de E1, E2 y E3) en el protocolo de bloque cronológico; las tres difieren en 0,02 NSE o menos en vacíos cortos. Detalle en [`dl_v4_2/README_DL_v4_2.md`](dl_v4_2/README_DL_v4_2.md).

## Modelos de machine learning tradicional

Los cuatro modelos usan 31 variables por fila dentro de `IterativeImputer` de scikit-learn:

- **Climáticas (5):** temperatura media, humedad relativa media, evaporación, radiación solar, precipitación
- **Estacionalidad (4):** seno y coseno del mes y del día del año
- **Precipitación pasada (2):** P_lag1, P_lag2
- **Precipitación acumulada (4):** P_3d, P_7d, P_30d y máximo de 7 días (P_max7d)
- **Precipitación futura (3):** P_lead1 a P_lead3
- **Caudal pasado (6):** Q_lag1, Q_lag2, Q_lag3, Q_lag7, Q_lag15, Q_lag30
- **Caudal futuro (5):** Q_lead1, Q_lead2, Q_lead3, Q_lead7, Q_lead15
- **Interacción y evento (2):** P × Q_lag1 y día con lluvia mayor de 10 mm

En el modelo final los rezagos y adelantos de caudal se calculan sobre la serie con sus vacíos (versión estricta), de modo que un día oculto nunca aporta su caudal a sus vecinos.

Hiperparámetros optimizados con `RandomizedSearchCV(n_iter=15)` × `TimeSeriesSplit(3 folds)` ([`mejores_hp_ml.json`](resultados/hiperparametros/mejores_hp_ml.json)).

## Aplicación web

La aplicación permite cargar un archivo con variables climáticas diarias y obtener la serie de caudal reconstruida con el modelo final: la red recurrente v4.2 de cada estación (BiLSTM en Buga, CNN-BiLSTM en Santander y Totoró) en ensamble con el método de árboles. Está desplegada en Streamlit Cloud:

**[Abrir aplicación](https://reconstruccion-caudal-adbxyjguvpmeuknxtwh8q9.streamlit.app/)**

El código fuente es [`app_reconstruccion.py`](app_reconstruccion.py) y los modelos que usa están en [`modelos/`](modelos/). El funcionamiento detallado (modos, controles de calidad y limitaciones) está en [`docs/funcionamiento_aplicacion.md`](docs/funcionamiento_aplicacion.md).

Con el **modelo preentrenado**, la aplicación reproduce la reconstrucción de la tesis y muestra el NSE validado sin fuga de cada estación (días aislados: Buga 0,49, Santander 0,66, Totoró 0,78; con condición declarada: 0,74, 0,74 y 0,79). Al **entrenar un modelo nuevo**, oculta dos grupos distintos de días observados (cerca del 10 % cada uno): uno decide cuándo detener el entrenamiento y el otro, que no interviene en ninguna decisión, sirve para reportar el NSE, el KGE y el MAE de la red, de los árboles y del ensamble. En ambos casos verifica que la entrada de cada día no dependa de su propio caudal.

## Video explicativo

Video del proyecto de grado con la metodología corregida y el modelo final (ensamble de la red recurrente y el método de árboles): [`docs/video_proyecto_grado.mp4`](docs/video_proyecto_grado.mp4). El video anterior, grabado antes de corregir la fuga de datos, está en [`historico_v1_con_fuga/docs/`](historico_v1_con_fuga/docs/).

## Cómo ejecutar

Requiere Python 3.11 o superior.

**Aplicación (ejecución local):**

```bash
pip install -r requirements.txt
streamlit run app_reconstruccion.py
```

**Cuadernos:**

```bash
pip install -r requirements-notebooks.txt
cd notebooks
jupyter notebook
```

Los cuadernos de árboles leen los datos desde `../datos/entrada/`, por lo que deben abrirse desde la carpeta `notebooks/`.

**Resultados finales sin ejecutar nada pesado:** abra [`dl_v4_2/resultados_finales.ipynb`](dl_v4_2/resultados_finales.ipynb); solo lee los resultados y corre en segundos.

**Flujo final completo (v4.2 + ensamble):** ver [`dl_v4_2/README_DL_v4_2.md`](dl_v4_2/README_DL_v4_2.md) para el orden de ejecución (notebook v4.2 → validación cruzada → reconstrucción final → consolidación → auditoría de fuga).

## Citar

Si usa estos datos o código, por favor cite:

```bibtex
@mastersthesis{montano2026reconstruccion,
  author  = {Montaño Bolaños, Oscar Mauricio and Andrade, Juan José},
  title   = {Reconstrucción de series de caudal diario mediante aprendizaje
             profundo en estaciones del suroccidente colombiano},
  school  = {Pontificia Universidad Javeriana Cali},
  year    = {2026},
  address = {Cali, Colombia},
  note    = {Repositorio: \url{https://github.com/msorin81/reconstruccion-caudal}}
}
```

## Fuentes de datos

- **Caudal diario:** Instituto de Hidrología, Meteorología y Estudios Ambientales (IDEAM).
- **Variables climáticas:** Centro de Investigación de la Caña de Azúcar de Colombia (Cenicaña), red de estaciones meteorológicas automáticas.

## Historial de versiones

> **Versión v1.1-tesis (27 de noviembre de 2026).** Los resultados de deep learning de la versión v1.0 (NSE 0,93–0,99) tenían **fuga de datos**: la ventana de entrada incluía el caudal real del día que se debía reconstruir. Esta versión corrige la metodología (v3 → v4.2), compara todos los métodos con el mismo protocolo y publica las series reconstruidas con el modelo final. El flujo corregido, los resultados y la documentación están en [`dl_v4_2/`](dl_v4_2/). La versión v1.0 se conserva en la etiqueta `v1.0-tesis`.
>
> **Versión v1.2-tesis.** La aplicación web usa ahora el modelo final sin fuga, y en Totoró se restauraron 502 días con caudal medido que la limpieza original de los cuadernos había descartado (los días reconstruidos pasan de 256 a 73; las métricas de validación no cambian).
>
> **Versión v1.3-tesis (29 de noviembre de 2026).** Tras una segunda revisión externa, una auditoría de fuga ([`dl_v4_2/auditoria_fuga_validacion.py`](dl_v4_2/auditoria_fuga_validacion.py)) altera el caudal de todos los días ocultos y reconstruye todo lo que ve el modelo. Encontró que el escalador del canal de caudal tomaba su rango de toda la serie, incluidos los días ocultos; se corrigió (solo días visibles), el relleno de entrenamiento pasó a usar la climatología sin el propio día y el ensamble usa ahora una **regla única** (promedio 50/50) en las tres estaciones. La auditoría da 0,000000 y, al repetir las nueve validaciones, el NSE cambió menos de 0,01.

> **Versión v1.4-tesis (3 de diciembre de 2026).** Versión para la sustentación. El material de la v1.0 pasa a [`historico_v1_con_fuga/`](historico_v1_con_fuga/) y la documentación queda al día; se publica el video del proyecto con la metodología corregida ([`docs/video_proyecto_grado.mp4`](docs/video_proyecto_grado.mp4)). En la aplicación, el modo «Entrenar nuevo modelo» separa dos grupos de días ocultos (cerca del 10 % cada uno): uno decide cuándo detener el entrenamiento y el otro solo mide el desempeño, como en la validación cruzada de la tesis. Los resultados de la tesis no cambian.
>
> **Versión v1.0-tesis.** Primera publicación. Sus resultados de deep learning (NSE 0,93–0,99) tenían fuga de datos; el material está en [`historico_v1_con_fuga/`](historico_v1_con_fuga/).

## Licencia

- Código: [MIT](LICENSE).
- Datos y series reconstruidas: [CC BY 4.0](LICENSE-DATA.md), citando además a las fuentes originales (IDEAM y Cenicaña).
