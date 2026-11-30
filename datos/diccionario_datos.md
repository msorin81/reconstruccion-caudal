# Diccionario de datos

## Datos de entrada (`datos/entrada/*.xlsx`, hoja `Data`)

Archivos Excel originales con variables climáticas diarias y caudal observado por estación.

| Estación | Archivo | Período | Filas | Caudal observado hasta |
|----------|---------|---------|------:|---|
| Buga | `Buga_variables_Cenicana_IDEAM.xlsx` | 2010-01-01 a 2025-12-31 | 5 841 | 2018-10-31 |
| Santander de Quilichao | `Santander_Quilichao_variables_Cenicana_IDEAM.xlsx` | 2010-01-01 a 2021-12-31 | 4 365 | 2021-07-31 |
| Totoró | `Totoro_variables.xlsx` | 2005-01-01 a 2015-12-31 | 4 014 | 2015-12-31 |

| Columna | Descripción |
|---|---|
| `nm_ema` | Nombre de la estación meteorológica automática |
| `fc_obsrvcion`, `Fecha_` | Fecha de la observación |
| `Año`, `Mes`, `Día` | Componentes de la fecha |
| `Faltantes` | Indicador de registro completo (`Ok`) o incompleto |
| `tmp_minnma` / `tmp_minma` | Temperatura mínima diaria (°C) |
| `tmp_mxma` / `tmp_maxma` | Temperatura máxima diaria (°C) |
| `tmp_mdia` | Temperatura media diaria (°C) |
| `hmd_rel_minma` | Humedad relativa mínima diaria (%) |
| `hmd_rel_max` / `hmd_rel_maxma` | Humedad relativa máxima diaria (%) |
| `hmd_rel_mdia` | Humedad relativa media diaria (%) |
| `prcptcion` | Precipitación diaria (mm) |
| `evp_clclada` | Evaporación calculada diaria |
| `rdcion_slar` | Radiación solar diaria: cal/cm²/día en Buga y Santander; MJ/m²/día en Totoró |
| `Caudal (m^3/s)` / `m^3/s` | Caudal medio diario observado (m³/s), IDEAM |

Los nombres de algunas columnas varían entre estaciones (indicados con `/`). Los cuadernos y datasets completos los normalizan.

La radiación solar viene en unidades distintas según la estación. Esto no afecta los modelos porque cada estación tiene su propio modelo y las variables se escalan por separado (MinMax a [0, 1]). Para comparar entre estaciones: 1 cal/cm²/día = 0,04184 MJ/m²/día.

**Fuentes:**
- Variables climáticas: Cenicaña (estaciones automáticas)
- Caudal observado: IDEAM (estaciones limnigráficas)

## Series reconstruidas (`datos/reconstruidos/*_caudal_reconstruido.csv`)

Un archivo por estación, codificado en UTF-8, separado por comas, una fila por día.

| Columna | Tipo | Descripción |
|---|---|---|
| `Fecha` | fecha (YYYY-MM-DD) | Día de la observación |
| `Caudal_m3s` | decimal | Caudal medio diario en m³/s. Vacío cuando el día no se pudo reconstruir |
| `Fuente` | texto | Origen del valor (ver tabla siguiente) |

Valores posibles de `Fuente`:

| Valor | Significado |
|---|---|
| `Observado` | Caudal medido por el IDEAM, sin modificar |
| `Reconstruido (Ensamble: promedio simple)` | Caudal estimado por el modelo final (50 % red v4.2 + 50 % árboles, en log(1+Q)); regla única en las tres estaciones |
| `No reconstruido (más largo que N días)` | Día dentro de un vacío más largo que el umbral de la estación (Buga y Totoró 100 días, Santander 30 días); `Caudal_m3s` queda vacío |
| `No reconstruido (vacío al inicio/final de la serie)` | Vacío sin caudal observado antes o después (por ejemplo, Buga después de octubre de 2018); no se extrapola |
| `No reconstruido (sin ventana completa)` | Día del vacío demasiado cerca del borde de la serie para formar la ventana de 23 días |

Desde la versión v1.1 las series usan un calendario diario continuo: los días que la limpieza original había eliminado aparecen con caudal vacío y, en los datasets completos, sin variables climáticas. Las predicciones de cada método y la dispersión entre la red y los árboles (indicador de incertidumbre) están en `dl_v4_2/resultados/*_caudal_reconstruccion_final.xlsx`.

## Datasets completos (`datos/reconstruidos/*_dataset_completo.csv`)

Integran las variables climáticas normalizadas con la serie de caudal reconstruida. Diseñados para uso directo en modelado hidrológico (HEC-HMS, SWAT, etc.).

| Columna | Tipo | Unidad | Descripción |
|---------|------|--------|-------------|
| `Fecha` | date | — | Fecha de la observación (YYYY-MM-DD), índice |
| `tmp_min_C` | float | °C | Temperatura mínima diaria |
| `tmp_max_C` | float | °C | Temperatura máxima diaria |
| `tmp_media_C` | float | °C | Temperatura media diaria |
| `hmd_rel_min_pct` | float | % | Humedad relativa mínima |
| `hmd_rel_max_pct` | float | % | Humedad relativa máxima |
| `hmd_rel_media_pct` | float | % | Humedad relativa media |
| `precipitacion_mm` | float | mm | Precipitación diaria acumulada |
| `evaporacion_mm` | float | mm | Evaporación calculada diaria |
| `radiacion_solar` | float | var. | Radiación solar diaria (unidades varían por estación) |
| `Caudal_m3s` | float | m³/s | Caudal diario. `NaN` si no fue posible reconstruir |
| `Fuente` | string | — | Origen del valor de caudal |

### Resumen por estación

| Estación | Filas | Caudal disponible | Clima completo | Observados | Reconstruidos | No reconstruidos |
|----------|------:|------------------:|---------------:|-----------:|--------------:|-----------------:|
| Buga | 5 844 | 3 226 (55,2%) | 5 831 (99,8%) | 3 100 | 126 | 2 618 |
| Santander | 4 383 | 2 729 (62,3%) | 4 357 (99,4%) | 2 724 | 5 | 1 654 |
| Totoró | 4 017 | 3 652 (90,9%) | 1 213 (30,2%) | 3 579 | 73 | 365 |

Cifras de la versión v1.3 (iguales a la v1.2 en número de días). En Totoró, los 3 579 observados incluyen 502 días con caudal medido que la limpieza original había descartado (filas con variables climáticas faltantes); por eso en esos días el dataset completo no tiene variables climáticas.

## Hiperparámetros (`resultados/hiperparametros/`)

| Archivo | Contenido |
|---------|-----------|
| `mejores_hp_dl.json` | Hiperparámetros de las redes (LSTM, BiLSTM, CNN-BiLSTM) elegidos con Hyperband; los usa la red v4.2 |
| `mejores_hp_ml.json` | Hiperparámetros óptimos de los modelos ML tradicional (MissForest/RF, XGBoost, CatBoost, LightGBM) |

## Modelos entrenados (`modelos/`)

| Archivo | Modelo | Estación |
|---------|--------|----------|
| `modelo_final_BiLSTM_v2_Buga.keras` + `escaladores_Buga.json` | Red BiLSTM v4.2 del modelo final | Buga |
| `modelo_final_CNN_BiLSTM_v2_Santander.keras` + `escaladores_Santander.json` | Red CNN-BiLSTM v4.2 del modelo final | Santander de Quilichao |
| `modelo_final_CNN_BiLSTM_v2_Totoro.keras` + `escaladores_Totoro.json` | Red CNN-BiLSTM v4.2 del modelo final | Totoró |

El sufijo `_v2` es el nombre de la arquitectura (sus hiperparámetros vienen de la búsqueda de la v2); los pesos son los del entrenamiento final v4.2, sin fuga. Los escaladores JSON son los rangos de normalización con que se entrenó cada red. Los modelos de la v1.0 están en `historico_v1_con_fuga/modelos/`.

## Resultados de ablación (`resultados/ablacion/`)

Ablación de variables de XGBoost (`ablation_xgboost.csv` y su gráfico): cambio del NSE al quitar cada variable. La ablación de la red v2 está en `historico_v1_con_fuga/` porque tenía fuga de datos.

## Resultados del modelo final

Las tablas vigentes (validación cruzada, resultado oficial, NSE con condición, sensibilidad, auditoría de fuga) están en `dl_v4_2/resultados/`. Las tablas de la v1.0 (`comparacion_integrada_*`, `tabla_anual_mensual_*`, `tabla_gaps_faltantes_*`) están en `historico_v1_con_fuga/resultados/tablas/`.
