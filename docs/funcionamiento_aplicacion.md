# Funcionamiento de la aplicación de reconstrucción de caudal

Aplicación web: https://reconstruccion-caudal-adbxyjguvpmeuknxtwh8q9.streamlit.app · Código: [`app_reconstruccion.py`](../app_reconstruccion.py) y [`metodo_v42.py`](../metodo_v42.py)

La aplicación reconstruye los días sin caudal de una serie diaria con el modelo final del trabajo de grado: un **ensamble** de una red recurrente v4.2 con un modelo de árboles (XGBoost), combinados 50/50. Tiene dos modos: usar el **modelo preentrenado** de una de las tres estaciones de la tesis (Buga, Santander de Quilichao, Totoró) o **entrenar un modelo nuevo** con los datos de otra estación. En ambos casos muestra un NSE calculado con días observados que se ocultan al modelo.

## 1. Datos de entrada

Un archivo Excel (`.xlsx`, `.xls`) o CSV con una fila por día. Si el Excel tiene varias hojas, la aplicación pide elegir una.

| Columna | Descripción |
|---|---|
| `Fecha_` | Fecha (AAAA-MM-DD) |
| `prcptcion` | Precipitación diaria (mm) |
| `tmp_mdia` | Temperatura media (°C) |
| `hmd_rel_mdia` | Humedad relativa media (%) |
| `evp_clclada` | Evaporación calculada (mm) |
| `rdcion_slar` | Radiación solar |
| Caudal | Caudal medio diario (m³/s); se detecta automáticamente (`Caudal (m^3/s)`, `m^3/s`, `Caudal`…) |

Los días sin caudal son los que se reconstruyen. Los faltantes de las variables climáticas se rellenan con el promedio histórico del mismo día del año. La aplicación arma un calendario diario continuo, de modo que una fecha ausente cuenta como un día sin datos.

**Unidades.** La radiación de Buga y Santander está en cal/cm²/día y la de Totoró en MJ/m²/día. Para usar el modelo preentrenado de una estación, las variables deben estar en las mismas unidades que esa estación (ver la sección 6).

## 2. Cómo está construido el modelo

```mermaid
flowchart LR
    A[Serie diaria<br/>día t oculto] --> B[Relleno amortiguado<br/>climatología + anomalía·e^-d/15]
    B --> C[Ventana de 23 días × 15 canales<br/>15 antes, t, 7 después]
    C --> D[Red recurrente v4.2<br/>predice la corrección]
    D --> E[Relleno + corrección]
    B --> E
    A --> F[Árboles: IterativeImputer + XGBoost<br/>rezagos y adelantos sin el día t]
    E --> G[Ensamble 50/50<br/>en log 1+Q]
    F --> G
    G --> H[Caudal reconstruido]
```

1. **Relleno amortiguado.** Para cada día a reconstruir se arma una ventana de 23 días. Los días sin caudal de la ventana se rellenan con la climatología (caudal medio de ese día del año) más la anomalía de los caudales observados más cercanos, que se desvanece con la distancia (τ = 15 días). El caudal del día que se reconstruye **nunca** entra en su ventana.
2. **Red recurrente.** Recibe 15 canales por día: el caudal rellenado, lluvia, temperatura, humedad, evaporación, radiación, cuatro variables de calendario, una máscara (observado u oculto), la lluvia acumulada de 7 y 30 días y la distancia al dato observado anterior y siguiente. No predice el caudal: predice **cuánto corregir el relleno**.
3. **Árboles.** Un XGBoost dentro de `IterativeImputer` estima el mismo día con 31 variables (clima, lluvia antecedente y posterior, y rezagos y adelantos de caudal calculados sobre la serie con sus vacíos).
4. **Ensamble.** Predicción final = 50 % red + 50 % árboles, en escala logarítmica. Es la misma regla para cualquier estación y cualquier red: los árboles aciertan cuando el día tiene vecinos observados y la red cuando no los tiene.

**La red siempre va acompañada de los árboles**, tanto en el modelo preentrenado como al entrenar uno nuevo.

## 3. Modo «Modelo preentrenado»

Se elige la estación en la barra lateral. La aplicación carga la red final de esa estación y sus escaladores:

| Estación | Red | NSE días aislados (toda la serie) | Con condición declarada | Umbral |
|---|---|---|---|---|
| Buga | BiLSTM | 0,49 | 0,74 en 2016–2018 | 100 días |
| Santander de Quilichao | CNN-BiLSTM | 0,66 | 0,74 sin picos aislados | 30 días |
| Totoró | CNN-BiLSTM | 0,78 | 0,79 sin picos aislados | 100 días |

Estos NSE se midieron con validación cruzada de 10 particiones en los datos de **esa** estación. Solo aplican a datos de esa estación.

### 3.1 Qué parte del modelo se adapta a los datos cargados

| Componente | ¿Se adapta? | Explicación |
|---|---|---|
| Árboles (XGBoost) | Sí | Se entrenan de nuevo, en el momento, con el archivo cargado |
| Relleno amortiguado | Sí | La climatología se calcula con la serie cargada |
| Red recurrente (pesos) | **No** | Son los aprendidos en la estación de la tesis |
| Escaladores (rango de normalización) | **No** | Son los de la estación de la tesis |

Con datos de otra estación, la mitad del ensamble (la red) aprendió la dinámica de **otro río**. Puede funcionar entre cuencas parecidas, pero hay que verificarlo. Para eso la aplicación tiene dos controles.

### 3.2 Aviso de rango

La aplicación compara cada variable cargada con el rango con que se entrenó la red. Si más del 1 % de los días de alguna variable queda fuera de ese rango (con 5 % de tolerancia), muestra una advertencia con las variables afectadas. El detalle está en el desplegable «Rango de los datos frente al entrenamiento de la red».

Fuera de rango, la red **extrapola** y suele equivocarse. El aviso no detecta unidades distintas cuando los valores caen dentro del rango (por ejemplo, radiación en MJ/m²/día, cuyos valores bajos sí caben en el rango de cal/cm²/día).

### 3.3 Validación con los datos cargados

El botón **«Validar el modelo con mis datos»** mide qué tan bien reconstruye el modelo preentrenado la serie cargada:

1. Oculta alrededor del 10 % de los días observados, en bloques de 1 a 3 días, en **todas** las entradas.
2. Reajusta los árboles sin esos días. La red **no** se reentrena.
3. Reconstruye los días ocultos y los compara con lo medido.

La tabla muestra el NSE, el KGE y el MAE del ensamble, de la red preentrenada sola y de los árboles. Si el NSE del ensamble es menor que 0,5, la aplicación recomienda entrenar un modelo nuevo. Tarda alrededor de un minuto.

**Ejemplo (pruebas del 30-nov-2026).** El modelo preentrenado de Buga:

| Datos cargados | Fuera de rango | NSE ensamble | NSE red sola | NSE árboles |
|---|---|---|---|---|
| Buga (su propia estación) | Ninguna variable | 0,53 | 0,47 | 0,50 |
| Totoró (otra estación) | Temperatura 100 % de los días, caudal 32 % | 0,27 | −0,76 | 0,72 |

Con datos de Totoró, la red de Buga empeora el resultado y el aviso de rango lo anticipa. En ese caso hay que entrenar un modelo nuevo.

### 3.4 Cuándo usarlo

- **Sí:** con datos de Buga, Santander de Quilichao o Totoró, en las mismas unidades que la tesis. Reproduce la reconstrucción del trabajo de grado sin entrenar nada (unos segundos, más el cálculo de los árboles).
- **No:** con datos de otra estación, salvo que la validación con los datos cargados dé un NSE aceptable.

## 4. Modo «Entrenar nuevo modelo»

Para una estación distinta de las tres de la tesis. Parámetros de la barra lateral:

| Parámetro | Por defecto | Para qué sirve |
|---|---|---|
| Arquitectura de la red | CNN-BiLSTM | El tipo de red que se entrena (ver abajo). Siempre se combina 50/50 con los árboles |
| Épocas máximas | 60 (20–150) | Límite de pasadas por los datos; el entrenamiento se detiene antes si el error en los días de parada temprana deja de mejorar |
| Batch size | 64 | Muestras por paso; lotes grandes entrenan más rápido en la nube |
| Umbral máximo de gap | 100 días | Largo máximo de los vacíos que se reconstruyen |

**Qué arquitectura elegir.** Como no hay un modelo entrenado para la nueva estación, hay que decidir qué tipo de red entrenar:

| Arquitectura | Cómo lee la ventana | En la tesis |
|---|---|---|
| **CNN-BiLSTM** (recomendada) | Una convolución detecta patrones cortos (crecientes, recesiones) y luego la red lee hacia adelante y hacia atrás | Elegida en Santander y Totoró |
| BiLSTM | Hacia adelante y hacia atrás | Elegida en Buga |
| LSTM | Solo hacia adelante | La más rápida y la de menor NSE |

En la evaluación de la tesis las tres difieren en 0,02 NSE o menos en vacíos cortos, y la mitad de la predicción la aportan los árboles, que son iguales con cualquier red. La elección pesa poco; si hay duda, CNN-BiLSTM.

**Qué hace al presionar «Entrenar modelo».**

1. Separa dos grupos distintos de días observados, cada uno de alrededor del 10 % (bloques de 1 a 3 días): **parada temprana**, que decide cuándo detener el entrenamiento, y **prueba**, que solo mide el desempeño. Los dos se ocultan en todas las entradas.
2. Entrena la red con el resto: el escalador del caudal y la climatología se ajustan solo con los días visibles, y el relleno de cada muestra usa la climatología sin su propio día.
3. Entrena los árboles sin los días ocultos (hiperparámetros fijos: 200 árboles, profundidad 4, tasa 0,05).
4. Muestra la tabla de validación (ensamble, red sola y árboles) sobre los días de **prueba**. Como esos días no intervienen en ninguna decisión del entrenamiento, la estimación no es optimista (mismo principio que la validación cruzada de la tesis).
5. Ajusta los árboles con todos los días observados y reconstruye los vacíos con el ensamble.

**Tiempo y aviso «Your app has been throttled».** Entrenar en la nube gratuita de Streamlit tarda varios minutos y puede activar ese aviso: la plataforma limita la CPU temporalmente. No es un error; el entrenamiento sigue, más lento. Para las tres estaciones de la tesis conviene el modelo preentrenado, y para entrenamientos largos, ejecutar la aplicación en un computador propio (`streamlit run app_reconstruccion.py`).

## 5. Reconstrucción y descarga

Solo se reconstruyen **vacíos internos** (con caudal observado antes y después) de hasta el umbral elegido, y con la ventana completa. Los vacíos al inicio o al final de la serie no se extrapolan. Los caudales observados no se modifican: la aplicación lo verifica antes de mostrar el resultado.

| Pestaña | Contenido |
|---|---|
| Inicio | Descripción, columnas requeridas, modelos disponibles y arquitectura final por estación |
| Resumen | Registros, observados y faltantes; serie cargada |
| Reconstrucción | Modelo, controles (rango y validación), reconstrucción, gráficos y descarga |
| Datos | Vista de la tabla final |

El archivo descargable (CSV o Excel) trae por día:

| Columna | Contenido |
|---|---|
| `Caudal_m3s` | Caudal observado o reconstruido |
| `Fuente` | Observado, Reconstruido (ensamble) o No reconstruido (con el motivo) |
| `Pred_red_m3s`, `Pred_arboles_m3s` | Predicción de cada componente en los días reconstruidos |
| `Dispersion_red_arboles_m3s` | Diferencia entre la red y los árboles: indicador de incertidumbre |
| `Dias_al_observado` | Distancia al caudal observado más cercano |

## 6. Controles de calidad

- **Prueba de no fuga.** Al cargar el modelo, la aplicación altera el caudal de 100 días y verifica que su propia entrada no cambie (debe dar 0,000000).
- **Auditoría de la validación de la tesis.** [`dl_v4_2/auditoria_fuga_validacion.py`](../dl_v4_2/auditoria_fuga_validacion.py) altera el caudal de todos los días ocultos y reconstruye todo lo que ve el modelo (climatología, escaladores, relleno, distancias, ventanas y árboles); da 0,000000. Las mismas correcciones se aplican al modo de entrenamiento de la aplicación.
- **Validación con días ocultos** en ambos modos, con NSE, KGE y MAE.
- **Aviso de rango** en el modo preentrenado.

## 7. Limitaciones

- Los vacíos largos (hasta 100 días) se reconstruyen con desempeño bajo: NSE de 0,10 a 0,30 en las tres estaciones de la tesis.
- El modelo preentrenado no se adapta a otra cuenca; su validez con otros datos depende de la validación de la sección 3.3.
- El aviso de rango no detecta unidades distintas cuyos valores caen dentro del rango.
- Los hiperparámetros de la red y de los árboles son fijos (búsqueda de la tesis); no se ajustan a la nueva estación.
- En la nube gratuita el entrenamiento es lento y puede quedar limitado por la plataforma.

## 8. Cambios de esta versión (30-nov-2026)

- Validación del modelo preentrenado con los datos cargados y aviso de rango.
- Explicación de las arquitecturas en el selector; la red siempre se combina con los árboles.
- Entrenamiento más liviano por defecto (60 épocas, lotes de 64) y aviso sobre el límite de CPU de Streamlit.
- Logo de la Pontificia Universidad Javeriana Cali en el encabezado y subtítulo simplificado.
