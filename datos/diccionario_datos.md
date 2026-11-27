# Diccionario de datos

## Datos de entrada (`datos/entrada/*.xlsx`, hoja `Data`)

Archivos Excel originales con variables climáticas diarias y caudal observado por estación.

| Estación | Archivo | Período | Filas |
|----------|---------|---------|------:|
| Buga | `Buga_variables_Cenicana_IDEAM.xlsx` | 2007-01-01 a 2022-12-31 | 5 833 |
| Santander de Quilichao | `Santander_Quilichao_variables_Cenicana_IDEAM.xlsx` | 2011-01-02 a 2022-12-31 | 4 364 |
| Totoró | `Totoro_variables.xlsx` | 2013-05-01 a 2023-01-10 | 3 510 |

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
| `Reconstruido (Ensamble: promedio simple)` | Caudal estimado por el modelo final (50 % red v4.2 + 50 % árboles) en Buga y Santander |
| `Reconstruido (Ensamble: selección por distancia)` | Caudal estimado por el modelo final en Totoró (árboles si el día tiene un observado a 1 día; red v4.2 si no) |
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

Cifras de la versión v1.2. En Totoró, los 3 579 observados incluyen 502 días con caudal medido que la limpieza original había descartado (filas con variables climáticas faltantes); por eso en esos días el dataset completo no tiene variables climáticas.

## Hiperparámetros (`resultados/hiperparametros/`)

| Archivo | Contenido |
|---------|-----------|
| `mejores_hp_dl.json` | Hiperparámetros óptimos de los modelos Deep Learning (LSTM, BiLSTM, CNN-BiLSTM) |
| `mejores_hp_ml.json` | Hiperparámetros óptimos de los modelos ML tradicional (MissForest/RF, XGBoost, CatBoost, LightGBM) |

## Modelos entrenados (`modelos/`)

| Archivo | Modelo | Estación |
|---------|--------|----------|
| `Buga_CNN_BiLSTM_v2.keras` | CNN-BiLSTM | Buga |
| `Santander_CNN_BiLSTM_v2.keras` | CNN-BiLSTM | Santander de Quilichao |
| `Totoro_CNN_BiLSTM_v2.keras` | CNN-BiLSTM | Totoró |

## Resultados de ablación (`resultados/ablacion/`)

Métricas de cada modelo DL bajo diferentes divisiones temporales y niveles de datos faltantes (10%, 15%, 20%), con 20 máscaras aleatorias por nivel.

## Tablas de resultados (`resultados/tablas/`)

Tablas Excel con métricas detalladas por estación: comparación integrada ML vs DL, resumen anual-mensual, y análisis de gaps faltantes.
