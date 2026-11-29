# Guía de estudio para la sustentación: reconstrucción de caudal con ML y DL

Nov 26, 2026 · @OScar

## Cómo usar esta guía

> **Actualización del 27 de noviembre:** la fuga de datos del deep learning descrita en esta guía ya fue **corregida** (versiones v3 a v4.2) y el modelo final es un ensamble de la red v4.2 con el método de árboles. Las secciones de fuga se conservan para explicar el problema ante el jurado. Los resultados vigentes están en **"Modelo final y resultados"**.
>
> **Actualización del 29 de noviembre (auditoría de fuga):** una segunda revisión externa pidió repetir la prueba de perturbación con todo lo que depende del caudal. Se encontró que el escalador del canal de caudal tomaba su rango de toda la serie, incluidos los días ocultos. Se corrigió, el relleno de entrenamiento pasó a usar la climatología sin el propio día y el ensamble usa ahora una **regla única** (promedio 50/50) en las tres estaciones. Se repitieron las nueve validaciones: la auditoría da 0,000000 y el NSE cambió menos de 0,01. Las cifras de esta guía ya están actualizadas.

La metodología de árboles es defendible tal como está. La de deep learning tiene una fuga de datos grave que hay que corregir o declarar antes de la sustentación: el caudal real del día a estimar entra en la ventana de entrada, y por eso el CNN-BiLSTM muestra NSE 0,98. Al ocultarle ese dato, como ocurre en un vacío real, el mismo modelo baja a NSE 0,08–0,34 (sección de fuga de datos).

Resumen del trabajo en cinco líneas:

1. Objetivo: reconstruir (no pronosticar) caudal diario faltante en tres estaciones: Buga, Santander de Quilichao y Totoró.
2. Datos: caudal del IDEAM y variables climáticas de Cenicaña; en Buga falta el 46,9 % del caudal.
3. Machine learning: cuatro imputadores iterativos (MissForest, XGBoost, CatBoost, LightGBM) con hiperparámetros elegidos por búsqueda aleatoria.
4. Deep learning: LSTM, BiLSTM y CNN-BiLSTM sobre ventanas de 23 días, con hiperparámetros elegidos por Hyperband.
5. Validación: se ocultan días observados y se compara lo reconstruido contra lo medido con NSE, KGE, R², MAE, RMSE y PBIAS.

Plan de estudio sugerido para la semana:

- Día 1–2: flujo general, modelos de árboles y búsqueda de hiperparámetros.
- Día 3: función de pérdida, optimizador y arquitecturas.
- Día 4: fuga de datos, hasta poder explicarla en dos minutos sin leer.
- Día 5–6: preguntas del jurado en voz alta, con cronómetro.
- Día 7: fórmulas y glosario, solo repaso.

## Flujo general del trabajo

Los dos enfoques comparten los datos y las métricas, pero difieren en cómo representan el tiempo: los árboles usan columnas de rezagos y adelantos; las redes usan ventanas de 23 días.

1. **Carga.** Hoja `Data` del Excel de cada estación. En Buga son 5841 días, con 2741 sin caudal (46,9 %).
2. **Relleno de variables climáticas.** Temperatura y humedad faltantes se llenan con el promedio de ese mismo día calendario en años anteriores (`shift().expanding().mean()`). Solo usa el pasado, así que no filtra información.
3. **Variables de entrada.**
   - Árboles (31 variables): clima del día, precipitación acumulada (3, 7, 15, 30 días) y máxima de 7 días, rezagos del caudal (1, 2, 3, 7, 15, 30 días), adelantos del caudal (1, 2, 3, 7, 15 días), adelantos de lluvia, una interacción lluvia × caudal y cuatro variables seno/coseno de estacionalidad.
   - Redes (10 variables por día): `Q_log_input` (caudal en logaritmo), precipitación, temperatura media, humedad media, evaporación, radiación y las cuatro variables seno/coseno.
4. **Transformación del objetivo.** El caudal se modela como log(1 + Q). Las métricas se calculan después de volver a m³/s.
5. **Escalado (solo redes).** MinMaxScaler a \[0, 1\] para entradas y objetivo.
6. **Validación.** Se ocultan días observados (10 %, 15 % y 20 %, con 20 máscaras cada uno) y se comparan contra lo medido. Las redes tienen además dos experimentos con vacíos continuos de hasta 3 y hasta 100 días, y cuatro divisiones entrenamiento/validación (90/10, 85/15, 80/20, 70/30).
7. **Reconstrucción final.** Solo se rellenan vacíos de 100 días o menos. En Buga son 115 días con el CNN-BiLSTM y 123 con XGBoost; 2618 días quedan sin reconstruir.

**Por qué es válido usar el futuro.** En reconstrucción, los días posteriores al vacío ya ocurrieron y están medidos. Usar adelantos (`Q_lead`) o leer la ventana en ambos sentidos (BiLSTM) no es fuga. Lo que sí es fuga es usar el valor que se está tratando de reconstruir, o cualquier otro valor que en un vacío real tampoco existiría.

## Machine learning: imputación iterativa con árboles

Los cuatro modelos se usan dentro de `IterativeImputer` de scikit-learn, y el mejor en Buga fue XGBoost (NSE 0,571 y R² 0,586 con 10 % de vacíos).

**Cómo funciona `IterativeImputer`.** Trata cada columna con faltantes como una regresión sobre las demás. Entrena con las filas donde esa columna está observada y predice donde falta. Repite el ciclo varias veces (`max_iter=5` en validación, 10 en la reconstrucción final), usando en cada vuelta lo imputado en la anterior. Con un bosque aleatorio como estimador, este esquema es el método MissForest.

| Modelo | Tipo de ensamble | Idea clave |
| --- | --- | --- |
| MissForest (Random Forest) | Bagging | Muchos árboles independientes sobre muestras bootstrap; se promedian |
| XGBoost | Boosting por gradiente | Árboles en secuencia; cada uno corrige el error del anterior, con regularización L1/L2 |
| LightGBM | Boosting por gradiente | Crece el árbol por la hoja de mayor ganancia (leaf-wise); muy rápido |
| CatBoost | Boosting ordenado | Árboles simétricos y un orden aleatorio que reduce el sesgo de predicción |

**Búsqueda de hiperparámetros: `RandomizedSearchCV`.**

- Prueba 15 combinaciones al azar por modelo, en lugar de todas (búsqueda aleatoria; Bergstra y Bengio, 2012).
- Valida con `TimeSeriesSplit` de 3 pliegues: cada pliegue entrena con el pasado y evalúa con el bloque siguiente, sin mezclar fechas.
- La métrica de selección es el NSE en m³/s (`make_scorer`), no el error por defecto.
- Se hace una sola vez y los mejores parámetros se reutilizan en las 240 validaciones.

| Modelo | Espacio de búsqueda | Mejor combinación (Buga) | NSE en la búsqueda |
| --- | --- | --- | --- |
| MissForest | n\_estimators, max\_depth, max\_leaf\_nodes, min\_samples\_leaf, max\_features | 100 árboles, sin límite de profundidad, 100 hojas, mínimo 5 por hoja, sqrt | 0,680 |
| XGBoost | n\_estimators, max\_depth, learning\_rate, subsample, colsample\_bytree, reg\_alpha, reg\_lambda | 100 árboles, profundidad 4, tasa 0,05, subsample 0,7, L1 0,5, L2 5 | 0,683 |
| CatBoost | iterations, depth, learning\_rate, l2\_leaf\_reg | 100 iteraciones, profundidad 4, tasa 0,05, L2 1 | 0,695 |
| LightGBM | n\_estimators, max\_depth, learning\_rate, num\_leaves, subsample, colsample\_bytree, min\_child\_samples | 200 árboles, profundidad 8, 127 hojas, tasa 0,05, mínimo 50 por hoja | 0,650 |

**Función de pérdida en los árboles.** XGBoost usa `reg:squarederror` (error cuadrático); Random Forest, LightGBM y CatBoost usan también el error cuadrático por defecto. Como el objetivo es log(1 + Q), en la práctica minimizan el error cuadrático del logaritmo del caudal.

**Qué decir si preguntan por qué el NSE de la búsqueda (0,65–0,70) es mayor que el de validación (0,52–0,57).** La búsqueda entrena el regresor con todas las variables completas; en la validación el imputador trabaja con el objetivo enmascarado y con rezagos y adelantos que a veces también faltan. Es esperable que la validación sea más dura.

## Deep learning: búsqueda con Hyperband

Los hiperparámetros de las tres redes se eligieron con Hyperband (Keras Tuner) y las tres convergieron a 64 unidades, dropout 0,1 y tasa de aprendizaje 0,001.

**Qué es Hyperband (Li et al., 2018).** Es una búsqueda aleatoria con descarte temprano. En vez de entrenar cada combinación hasta el final, entrena muchas durante pocas épocas, se queda con la mejor fracción (1/3 con el factor por defecto) y les da más épocas. Repite hasta llegar al máximo de épocas. Ese procedimiento se llama *successive halving*.

- **Bracket:** cada ronda completa de successive halving con un punto de partida distinto. Unos brackets prueban muchas combinaciones con pocas épocas; otros, pocas combinaciones con muchas. Así se cubre el dilema entre explorar mucho y evaluar bien.
- **Máximo de épocas:** 80 en tu búsqueda (`tuner/epochs` = 80 en el JSON).
- **Criterio:** la pérdida de validación (`val_loss`, MSE).
- **Ventaja frente a búsqueda en malla o aleatoria:** gasta poco cómputo en combinaciones malas, por eso cabe en horas en una CPU.

| Red | Hiperparámetros buscados | Valores elegidos | Bracket / ronda ganadora | Tiempo de búsqueda |
| --- | --- | --- | --- | --- |
| LSTM\_v2 | unidades, dropout, neuronas densas, tasa de aprendizaje | 64, 0,1, 8, 0,001 | 0 / 0 | 435,6 min |
| BiLSTM\_v2 | unidades, dropout, neuronas densas, tasa de aprendizaje | 64, 0,1, 32, 0,001 | 3 / 3 | 725,9 min |
| CNN\_BiLSTM\_v2 | además filtros y tamaño del kernel | 64, 0,1, 16, 0,001, 32 filtros, kernel 7 | 2 / 2 | 206,5 min |

**Cómo leer la columna bracket / ronda.** LSTM ganó en el bracket 0, el que entrena pocas combinaciones directamente con 80 épocas. BiLSTM y CNN-BiLSTM ganaron en brackets que empezaron con muchas combinaciones cortas; en la ronda final su entrenamiento continuó desde la época 27 (`tuner/initial_epoch`), después de sobrevivir a los descartes previos.

**Dos puntos débiles que debes conocer.**

- El script de la búsqueda no está en la carpeta; solo su resultado (`mejores_hp_dl.json`). Si el jurado pregunta por los rangos exactos que se probaron, necesitas ese script. Pregunta abierta: ¿dónde está el notebook de Keras Tuner?
- Se buscó una sola vez y los mismos valores se usan en las tres estaciones. Además, la búsqueda optimizó `val_loss` con la misma ventana que tiene la fuga descrita más abajo, así que también está afectada.

## Función de pérdida, optimizador y callbacks

Las redes minimizan el error cuadrático medio (MSE) del logaritmo del caudal escalado a \[0, 1\], con el optimizador Adam y tasa de aprendizaje 0,001.

**La función de pérdida.** Es el número que la red intenta bajar durante el entrenamiento:

```latex
\mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2, \qquad y_i = \mathrm{MinMax}\big(\log(1 + Q_i)\big)
```

- **Por qué MSE:** penaliza más los errores grandes, es derivable en todo punto y es la pérdida estándar en regresión. Además, minimizar el MSE equivale a maximizar el NSE sobre los mismos datos, porque el NSE es 1 − SSE / SST.
- **Por qué sobre log(1 + Q):** el caudal tiene una distribución muy sesgada, con pocas crecientes muy grandes. En escala original esas crecientes dominarían el MSE. El logaritmo comprime los picos y el "+1" evita log(0) cuando el caudal es cero.
- **Consecuencia que debes saber explicar:** al entrenar en logaritmo, la red cuida el error relativo más que el absoluto. Tiende a subestimar un poco las crecientes al volver a m³/s. Eso se ve en el PBIAS.
- **Alternativas que podrían preguntarte:** MAE (más robusta a extremos, pero con gradiente constante), Huber (cuadrática cerca de cero y lineal lejos) o una pérdida basada directamente en NSE o KGE.

**El optimizador Adam (Kingma y Ba, 2015).** Ajusta los pesos siguiendo el gradiente de la pérdida. Combina dos ideas: *momentum* (promedia los gradientes recientes para no zigzaguear) y una tasa de aprendizaje adaptada a cada peso (divide por el tamaño típico del gradiente). Funciona bien sin mucho ajuste, por eso es el estándar.

**Lotes y épocas.** Lotes de 32 secuencias (BATCH\_SIZE = 32); una época es una pasada completa por los datos de entrenamiento. Máximo 150 épocas en validación y 200 en el modelo final.

| Callback | Configuración | Para qué sirve |
| --- | --- | --- |
| EarlyStopping | monitor = val\_loss, paciencia 20 (25 en el modelo final), restaura los mejores pesos | Para el entrenamiento cuando la validación deja de mejorar; evita el sobreajuste |
| ReduceLROnPlateau | monitor = val\_loss, factor 0,5, paciencia 10 (12 en el final), mínimo 1e-6 | Baja la tasa de aprendizaje a la mitad cuando el entrenamiento se estanca, para afinar |

**Detalle técnico que conviene tener claro.** `validation_split` en Keras toma el último porcentaje de las muestras, sin barajar. Como las secuencias están en orden cronológico, la validación de EarlyStopping es el tramo final de la serie. Eso está bien para series de tiempo.

## Arquitecturas: capas, activaciones y parámetros

Las tres redes tienen la misma columna vertebral, dos capas recurrentes de 64 y 32 unidades, una capa densa con ReLU y una salida lineal; cambian en la dirección de lectura y en si hay una convolución al inicio. El diagrama capa por capa está en [Arquitecturas para reconstruir caudal](https://claude.ai/artifact/4fxtprWp86YYYwZJfDarac).

| Capa | LSTM\_v2 | BiLSTM\_v2 | CNN\_BiLSTM\_v2 | Activación |
| --- | --- | --- | --- | --- |
| Entrada | 23 días × 10 variables | 23 × 10 | 23 × 10 | — |
| Convolución 1D | — | — | 32 filtros, kernel 7, padding same | ReLU |
| Dropout | — | — | 0,05 | — |
| Recurrente 1 (devuelve la secuencia) | LSTM 64 | BiLSTM 64 por dirección (128) | BiLSTM 64 por dirección (128) | tanh; compuertas sigmoide |
| Dropout | 0,1 | 0,1 | 0,1 | — |
| Recurrente 2 (último estado) | LSTM 32 | BiLSTM 32 por dirección (64) | BiLSTM 32 por dirección (64) | tanh; compuertas sigmoide |
| Dropout | 0,1 | 0,1 | 0,1 | — |
| Densa oculta | 8 neuronas | 32 neuronas | 16 neuronas | ReLU |
| Salida | 1 neurona | 1 | 1 | Lineal |
| Parámetros totales | 31 889 | 81 729 | 94 209 |  |

**Capas ocultas.** Todas las capas entre la entrada y la salida: 5 en LSTM y BiLSTM (2 recurrentes, 2 dropout, 1 densa) y 7 en CNN-BiLSTM. Si el jurado pregunta "cuántas capas ocultas con parámetros", son 3 (LSTM y BiLSTM) y 4 (CNN-BiLSTM), porque el Dropout no aprende pesos.

**Qué hace cada activación.**

- **Sigmoide (compuertas LSTM):** devuelve un valor entre 0 y 1, que actúa como un porcentaje de "cuánto dejar pasar".
- **tanh (estado de la LSTM):** entre −1 y 1; centra los valores y evita que la memoria crezca sin control.
- **ReLU (convolución y densa):** max(0, x). Es simple, no se satura para valores positivos y aporta la no linealidad.
- **Lineal (salida):** no recorta nada; es lo correcto en regresión.

**Ecuaciones de una celda LSTM (Hochreiter y Schmidhuber, 1997).** Para cada día t, con entrada xₜ y estado oculto anterior hₜ₋₁:

```latex
\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) && \text{compuerta de olvido}\\
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) && \text{compuerta de entrada}\\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c) && \text{memoria candidata}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t && \text{estado de celda}\\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) && \text{compuerta de salida}\\
h_t &= o_t \odot \tanh(c_t) && \text{salida}
\end{aligned}
```

**Parámetros de una LSTM.** Son 4 bloques de pesos (tres compuertas y la memoria candidata):

```latex
P_{\mathrm{LSTM}} = 4\,\big[u\,(u + d) + u\big]
```

con u unidades y d entradas. Ejemplo: la primera LSTM tiene 4 × \[64 × (64 + 10) + 64\] = 19 200. Una BiLSTM tiene el doble. La Conv1D tiene kernel × entradas × filtros + filtros = 7 × 10 × 32 + 32 = 2272.

**Por qué cada pieza.**

- **Dos capas apiladas (64 → 32):** la primera extrae la dinámica día a día; la segunda la resume en un vector. Reducir a la mitad obliga a comprimir.
- **Bidireccional:** una LSTM lee de t−15 a t+7 y otra de t+7 a t−15, y se concatenan. Para reconstruir, ver lo que pasó antes y después del vacío es legítimo y útil.
- **Conv1D con kernel 7:** detecta patrones locales de una semana (respuesta a una lluvia, recesión) antes de la memoria recurrente.
- **Dropout:** apaga al azar una fracción de neuronas solo durante el entrenamiento; reduce el sobreajuste.
- **Ventana de 23 días (15 + 1 + 7):** el notebook la justifica con la autocorrelación del caudal, significativa hasta unos 15 días.

## Fuga de datos: qué hay y qué hacer

Sí hay fuga de datos en los tres notebooks de deep learning, y es grave. En los de árboles solo hay sesgos menores. Lo que te dije antes sobre deep learning estaba equivocado: revisé el uso del futuro, que es legítimo, y pasé por alto que el caudal del propio día objetivo entra en la ventana.

**La regla para reconstrucción.** El modelo puede usar todo lo que existiría en un vacío real: clima de cualquier día, y caudal medido antes y después del vacío. No puede usar el valor que reconstruye, ni otros valores que caen dentro del mismo vacío.

### Deep learning: tres problemas

1. **El objetivo está dentro de la entrada (crítico).** La ventana va de t−15 a t+7 *incluyendo t*. Una de las 10 variables es `Q_log_input`, que en los días observados es log(1 + Q). Así, la posición 16 de cada ventana trae exactamente el valor que la red debe predecir, solo reescalado. La red aprende a copiarlo.
2. **Las máscaras no ocultan nada.** La red se entrena una vez con todas las secuencias (`model.fit(X_all, y_all, …)`). Después, las "máscaras" solo eligen qué predicciones se califican. Los días "ocultos" estuvieron en el entrenamiento y su caudal sigue en la entrada. Los experimentos con vacíos de 3 y 100 días reutilizan esas mismas predicciones.
3. **Escalado con todos los datos (menor).** `MinMaxScaler` se ajusta con la serie completa antes de separar entrenamiento y validación. El efecto es pequeño, pero un jurado técnico lo señalaría.

&#91;embedded content: ventana de entrada de las redes · entrenamiento frente a uso real\]

La red se entrenó y se evaluó con la fila de arriba, pero reconstruye con la de abajo: nunca practicó el caso para el que se usa.

Estos problemas afectan también a la búsqueda con Hyperband, porque optimizó `val_loss` con las mismas ventanas.

### Prueba con los modelos finales de las tres estaciones

Evalué cada CNN-BiLSTM guardado de dos formas: como en el notebook, y ocultando el caudal de los días evaluados en todas las ventanas. Para ocultarlo usé el promedio histórico del día del año, que es exactamente lo que el modelo recibe en un vacío real.

| Escenario (NSE del CNN-BiLSTM guardado) | Buga | Santander | Totoró |
| --- | --- | --- | --- |
| Como en el notebook (caudal del día t visible) | 0,995 | 0,968 | 0,983 |
| 10 % de días al azar ocultos en todas las ventanas | 0,18 | 0,28 | 0,49 |
| Vacío de 1 día centrado en t | 0,34 | 0,32 | 0,54 |
| Vacío continuo de 3 días | 0,09 | 0,06 | −0,13 |
| Vacío continuo de 15 días | 0,18 | 0,02 | 0,03 |
| Mejor modelo de árboles (NSE medio de validación) | XGBoost 0,56 | XGBoost 0,68 | CatBoost 0,79 |

Aun así, las cifras sin fuga son optimistas: el modelo final se entrenó con esos mismos días. Con el caudal oculto, el CNN-BiLSTM queda por debajo de XGBoost.

**Consecuencia para la serie reconstruida.** En los 115 días reconstruidos de Buga, `Q_log_input` vale el promedio histórico, no el caudal real. Ese es el escenario sin fuga, así que esos valores tienen una calidad cercana a NSE 0,1–0,3, no 0,98. Lo mismo aplica a Santander y Totoró, y a los NSE que muestra la aplicación (0,96–0,98).

### Machine learning: sesgos menores, defendibles

- **El objetivo no está en las variables.** En cada máscara se borra el caudal del día y el `IterativeImputer` se vuelve a ajustar desde cero. Es una evaluación fuera de muestra real.
- **Rezagos y adelantos calculados antes de enmascarar.** Si dos días seguidos quedan ocultos, el valor real de uno entra como `Q_lag1` o `Q_lead1` del otro. Con 10 % de días ocultos al azar, cerca del 19 % de los días evaluados tiene un vecino oculto. Infla un poco las métricas.
- **La búsqueda de hiperparámetros usó todos los días observados,** incluidos los que luego se ocultan. Es un sesgo leve de selección.
- **Las máscaras son días sueltos.** Son más fáciles que los vacíos reales, que son continuos.

### Qué hacer antes de la sustentación

| Opción | Qué implica | Tiempo estimado |
| --- | --- | --- |
| Corregir el deep learning (recomendada) | Reemplazar `Q_log_input` del día t y de bloques al azar por el promedio histórico, tanto al entrenar como al evaluar; separar un bloque final de la serie como prueba; ajustar el escalado solo con entrenamiento | 1–2 días, con los hiperparámetros actuales |
| Declararlo como limitación | Retirar la conclusión de que el CNN-BiLSTM supera a los árboles; presentar XGBoost como modelo recomendado; mostrar la tabla de arriba | Horas |
| No hacer nada | El NSE 0,98 no resiste una pregunta técnica sobre la ventana | — |

**Cómo explicarlo en dos minutos si lo declaras.** "Al revisar la validación de las redes encontré que la ventana de entrada incluía el caudal del día a reconstruir. Eso infló el NSE hasta 0,98. Repetí la evaluación ocultando ese valor, como ocurre en un vacío real, y el NSE bajó a 0,1–0,3. Por eso el modelo recomendado es XGBoost, con NSE 0,57, cuya validación sí oculta el objetivo y reentrena en cada máscara."

La prueba se hizo en las tres estaciones con los modelos ya entrenados, sin reentrenar nada. En las tres, el CNN-BiLSTM con el caudal oculto queda por debajo del mejor modelo de árboles.

## Modelo final y resultados (actualizado el 27 de noviembre)

> **Frase para el jurado:** "El modelo final alcanza NSE de 0,74–0,78 en días aislados en Santander y Totoró (sin los picos aislados en Santander) y de 0,74 en Buga en 2016–2018; el desempeño baja en años con crecientes extremas y en vacíos largos."

El modelo final es el mismo en las tres estaciones: un **ensamble híbrido** que combina la red v4.2 con el método de árboles sin fuga. Solo cambia la arquitectura de la red y la forma de combinar las dos predicciones.

| Estación | Modelo final | Red del ensamble | NSE medio E1–E3 (protocolo B) | Umbral | Días reconstruidos |
| --- | --- | --- | --- | --- | --- |
| Buga | Ensamble 50 % red + 50 % árboles | BiLSTM | 0,407 | 100 días | 126 |
| Santander | Ensamble 50 % red + 50 % árboles | CNN-BiLSTM | 0,453 | 30 días | 5 |
| Totoró | Ensamble 50 % red + 50 % árboles | CNN-BiLSTM | 0,594 | 100 días | 73 |

En Totoró se restauraron 502 días con caudal medido que la limpieza original de los cuadernos había descartado por tener variables climáticas faltantes; por eso los días reconstruidos bajaron de 256 a 73. No afecta las métricas de validación.

La regla es la misma en las tres estaciones. Antes se elegía por estación el ensamble de mayor NSE medio en la misma validación que se reporta, y Totoró usaba la selección por distancia (árboles si hay un dato observado a 1 día, red si no). La revisión señaló que eso es un grado de libertad y un sesgo de selección; en Totoró ambas reglas empatan (0,594 frente a 0,596, dentro de la variación entre corridas).

### Cómo se llegó al modelo final

1. **v3, corrección de la fuga.** El caudal del día t se ocultó en su propia ventana. El NSE real de las redes cayó a 0,25–0,57.
2. **v4, red híbrida (probada primero en Buga).** Canal de máscara, relleno por interpolación, entrenamiento con tres modos de ocultamiento, lluvia antecedente (P\_7d, P\_30d) y objetivo residual: la red predice la corrección sobre el relleno. Fundamento: GRU-D (Che et al., 2018), BRITS (Cao et al., 2018) y SAITS (Du et al., 2023).
3. **v4.1, correcciones de una revisión externa.** Máscaras solo en el tramo con caudal observado, purga antes del EarlyStopping, XGBoost entrenado con los mismos vacíos que la red, métricas agregadas y criterio de selección de arquitectura (v4-7) fijado antes de correr.
4. **v4.2, vacíos largos.** Relleno amortiguado hacia la climatología (decaimiento de GRU-D, τ = 15 días), canales de distancia al dato observado y calendario diario continuo.
5. **Validación con el protocolo del notebook de árboles y ensamble.** Con el mismo protocolo para todos, el ensamble red + árboles fue el método sin fuga más consistente en las tres estaciones.
6. **Auditoría de fuga (29 de noviembre).** Escalador del canal de caudal ajustado solo con días visibles, climatología sin el propio día al entrenar (leave-one-out) y regla única de ensamble. Se repitieron las nueve validaciones y la reconstrucción final.

**Sin fuga en ninguna etapa:** prueba de perturbación (cambio de 0,000000 en la entrada), auditoría completa que altera el caudal de todos los días ocultos y reconstruye climatología, escaladores, relleno, distancias y matriz de árboles (0,000000), máscaras que ocultan en todas las ventanas, árboles con rezagos calculados después de ocultar, regla única de ensamble y comprobación final de que ningún valor observado cambió.

### Resultados para el documento: oficial y mejores NSE válidos

**Resultado oficial del modelo final** (protocolo B, todos los días). Es el que va en las tablas centrales del documento.

| Estación | Modelo final | NSE E1 | NSE E2 | NSE E3 | KGE E1 | MAE E1 (m³/s) |
| --- | --- | --- | --- | --- | --- | --- |
| Buga | Ensamble 50/50 (BiLSTM + árboles) | 0,489 | 0,475 | 0,256 | 0,541 | 0,67 |
| Santander | Ensamble 50/50 (CNN-BiLSTM + árboles) | 0,657 | 0,598 | 0,103 | 0,701 | 1,58 |
| Totoró | Ensamble 50/50 (CNN-BiLSTM + árboles) | 0,777 | 0,706 | 0,298 | 0,811 | 0,12 |

**NSE del mismo modelo final con condición declarada.** No son máximos escogidos entre métodos después de ver los resultados (la revisión señaló que eso es sesgo de selección): es siempre el ensamble 50/50, evaluado en un tramo o sin los picos aislados.

| Estación | Condición | NSE E1 | NSE E2 | NSE E3 |
| --- | --- | --- | --- | --- |
| Buga | Tramo 2016–2018 (el del protocolo A) | **0,744** | 0,695 | 0,343 |
| Buga | Sin picos aislados | 0,575 | 0,560 | 0,279 |
| Santander | Sin picos aislados | **0,744** | 0,688 | 0,093 |
| Santander | Tramo desde 2017-09 (el del protocolo A) | **0,716** | 0,658 | 0,034 |
| Totoró | Sin picos aislados | **0,788** | **0,713** | 0,303 |
| Totoró | Todos los días (resultado oficial) | **0,777** | **0,706** | 0,298 |

**Excluidos por tener fuga (no usar en el documento):** DL v2 (NSE 0,96–0,99) y los árboles con rezagos calculados antes de ocultar en vacíos de varios días.

**Cómo citarlos sin que el jurado los impugne:** el NSE oficial del modelo final va en la tabla principal; los mejores valores se presentan como análisis complementario, siempre con su condición ("0,74 en Buga en 2016–2018", "0,74 en Santander sin picos aislados"). Todos están en `tabla_resultados_finales.xlsx`, hojas `Resultados_modelo_final` y `Mejores_NSE_validos`, generadas por `consolidar_resultados.py`.

### Cómo leer las dos tablas

La tabla oficial dice cómo funciona el modelo **en general**; la de mejores valores dice hasta dónde llega **en las mejores condiciones válidas**. Las dos son verdaderas, pero no se pueden mezclar.

**Tabla oficial.** Se ocultaron días al azar en toda la serie observada (Buga 2010–2018, Santander 2010–2021, Totoró 2005–2015), con todos los días, también los años difíciles y los picos sospechosos. Es la prueba más exigente y la que va en la tabla principal del documento.

**Tabla de mejores valores.** Ningún número es inventado ni tiene fuga; cambia qué días se usan para calcular el NSE. Por eso cada valor lleva su condición entre paréntesis.

| Condición | Qué se hace | Por qué sube el NSE | Cómo citarlo |
| --- | --- | --- | --- |
| **2016–2018** (Buga 0,744 y 0,695) | Las mismas predicciones de la tabla oficial, evaluadas solo en el tramo que usaban los notebooks v4.x | Deja fuera 2010, con crecientes de hasta 44 m³/s que ningún método reconstruye bien | "En 2016–2018, el modelo alcanza NSE de 0,74 en días aislados" |
| **Sin picos aislados** (Santander 0,744 y 0,688; Totoró 0,788 y 0,713) | Se excluyen los días en que el caudal se multiplica por más de 5 y al día siguiente cae a menos de la mitad (18 en Santander, 1 en Totoró). Criterio fijado antes de calcular | Son días que parecen errores de registro; en Santander, el 0,7 % de los días baja el NSE de 0,74 a 0,66 | "Excluyendo 18 picos aislados de un día (0,7 % de los datos), el NSE en Santander sube a 0,74" |
| **Protocolo A** (Buga E3 0,416; Santander E3 0,104) | Notebooks v4.x: se entrena con el pasado y se evalúa el tramo final | Es otra forma de evaluar, no otra condición de los datos | "En la evaluación cronológica, la CNN-BiLSTM alcanza 0,42 en vacíos de hasta 100 días en Buga" |

**Ejemplo con Buga, días sueltos:**

| Qué se mide | NSE | Qué significa |
| --- | --- | --- |
| Toda la serie 2010–2018 (oficial) | 0,489 | Desempeño general, incluidas las crecientes de 2010 |
| Solo 2016–2018 | 0,744 | El mismo modelo en años sin crecientes extremas |
| Sin picos aislados | 0,575 | El mismo modelo sin los 9 días sospechosos |

Es como un estudiante con 3,5 de promedio en toda la carrera y 4,5 en los dos últimos años: en la hoja de vida va el promedio general, y el 4,5 se menciona como "en los dos últimos años".

**Lo que no se puede hacer:**

1. Poner el mejor valor sin su condición ("NSE de 0,74 en Buga" sin decir "en 2016–2018").
2. Tomar el mejor valor de cada celda y presentarlo como el desempeño del modelo: cada uno viene de una condición distinta.
3. Usar los valores excluidos: la DL v2 veía el caudal del día que debía adivinar, y los árboles con rezagos calculados antes de ocultar tenían el caudal real de los otros días ocultos (0,50–0,79 en vacíos largos, frente a −0,25 a 0,11 sin esa ventaja).

**Cómo queda en el documento:**

> **Tabla principal:** NSE del modelo final con validación cruzada en toda la serie (Buga 0,49; Santander 0,66; Totoró 0,78 en días aislados).
>
> **Análisis complementario:** el desempeño depende del periodo y de la calidad del registro. En 2016–2018, Buga alcanza 0,74; excluyendo picos aislados de un día, Santander alcanza 0,74 y Totoró 0,79. En vacíos de hasta 100 días el desempeño es bajo en todas las estaciones (0,10–0,30).

### Dos protocolos de evaluación: no se comparan entre sí

|  | Protocolo A · bloque cronológico final | Protocolo B · validación cruzada |
| --- | --- | --- |
| Dónde se usa | Notebooks v4.x (4 divisiones 90/10 a 70/30) | `validacion_cruzada_ensamble.py` (10 particiones) |
| Qué días se evalúan | Solo el tramo final de la serie (Buga: 2016–2018) | Días al azar en toda la serie; cada día una vez |
| Con qué se entrena | Solo con el pasado | Con todo lo demás, antes y después |
| Para qué sirve | Elegir la arquitectura de la red (criterio v4-7) y probar robustez en el tiempo | Elegir el modelo final: imita la reconstrucción real y es el protocolo del notebook de árboles |

E1 = días sueltos, E2 = vacíos de hasta 3 días, E3 = vacíos de hasta 100 días. NSE agregado: todos los días ocultos juntos.

### Protocolo A · Buga, notebook `2026-11-26-DL_v4_1_Buga`

| Modelo | NSE E1 | NSE E2 | NSE E3 | KGE E1 | MAE E1 (m³/s) |
| --- | --- | --- | --- | --- | --- |
| **BiLSTM v4.1 (elegida)** | 0,746 | **0,629** | 0,398 | 0,795 | 0,416 |
| CNN-BiLSTM v4.1 | 0,741 | 0,612 | **0,416** | 0,799 | 0,446 |
| LSTM v4.1 | 0,734 | 0,608 | 0,324 | 0,793 | 0,445 |
| Interpolación lineal | **0,747** | 0,597 | 0,306 | **0,812** | **0,341** |
| XGBoost (mismo bloque) | 0,728 | 0,618 | 0,383 | 0,810 | 0,519 |

### Protocolo B · NSE por estación y tipo de vacío

| Método | Buga E1 | Buga E2 | Buga E3 | Santander E1 | Santander E2 | Santander E3 | Totoró E1 | Totoró E2 | Totoró E3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Ensamble 50/50 (modelo final)** | 0,489 | 0,475 | **0,256** | 0,657 | 0,598 | **0,103** | **0,777** | **0,706** | 0,298 |
| Ensamble selección por distancia | 0,507 | 0,477 | 0,188 | **0,669** | 0,572 | 0,039 | 0,762 | **0,706** | 0,321 |
| Red v4.2 sola | 0,420 | 0,412 | 0,170 | 0,613 | 0,547 | 0,039 | 0,767 | 0,679 | **0,324** |
| Árboles sin fuga | **0,510** | **0,482** | 0,009 | 0,657 | **0,609** | −0,247 | 0,762 | 0,695 | 0,083 |
| Interpolación lineal | 0,363 | 0,330 | −0,832 | 0,612 | 0,538 | −0,098 | 0,773 | 0,672 | 0,019 |
| *Árboles como en el notebook ML (no comparable)* | *0,540* | *0,534* | *0,521* | *0,668* | *0,666* | *0,499* | *0,789* | *0,787* | *0,795* |

La última fila calcula los rezagos con el caudal real de los otros días ocultos. En vacíos de varios días eso infla el resultado; en días sueltos la diferencia es pequeña, así que los resultados publicados del notebook de árboles (que solo evalúa días sueltos) siguen siendo válidos.

El ensamble 50/50 tiene el mayor NSE medio en Buga y Santander y empata con la selección por distancia en Totoró. Los árboles ganan o empatan en días sueltos y vacíos cortos, pero colapsan en vacíos largos.

&#91;embedded content: validacion\_cruzada\_E1/E2/E3 de cada estación · 10 particiones · NSE agregado\]

La ventaja del modelo final es mayor donde los árboles colapsan en vacíos largos (Buga y Santander). En Totoró, la red sola ya casi iguala al ensamble.

### Por qué Buga baja en toda la serie

En el mismo tramo que el protocolo A (feb. 2016 – oct. 2018), el modelo final de Buga da **0,744 en E1 y 0,695 en E2**, igual o mejor que la BiLSTM del protocolo A. La caída a 0,49 en toda la serie viene de **2010** (variabilidad 1,12; picos de hasta 44,4 m³/s; NSE del ensamble 0,24) y de **2014** (NSE 0,43). En esos años todos los métodos caen, incluidos los árboles y la interpolación.

En 2010 hay señales de registros dudosos: picos de **un solo día** (de 3,3 a 33,5 m³/s con 4,7 mm de lluvia, y 9,3 al día siguiente), picos grandes en meses con poca lluvia mientras noviembre–diciembre, el periodo más lluvioso, no supera 18 m³/s, y tramos planos que sugieren datos estimados. Se debe verificar con IDEAM; no se modificó ningún dato.

### Sensibilidad a picos aislados

Criterio fijado **antes** de calcular: el caudal supera 5 veces el del día anterior y al día siguiente cae a menos de la mitad. Esos días solo se excluyen de la evaluación; la serie no se cambia. Se detectaron 9 picos en Buga, 18 en Santander (hasta 93 m³/s) y 1 en Totoró.

| Modelo final · NSE (protocolo B) | E1 con todos | E1 sin picos | E2 con todos | E2 sin picos | E3 con todos | E3 sin picos |
| --- | --- | --- | --- | --- | --- | --- |
| Buga | 0,489 | 0,575 | 0,475 | 0,560 | 0,256 | 0,279 |
| Santander | 0,657 | **0,744** | 0,598 | 0,688 | 0,103 | 0,093 |
| Totoró | **0,777** | **0,788** | **0,706** | **0,713** | 0,298 | 0,303 |

En negrita, los valores de 0,70 o más. En Santander, excluir el 0,7 % de los días sube el NSE de días sueltos de 0,66 a 0,74. El resultado principal es el NSE con todos los días; el NSE sin picos es un análisis de sensibilidad y se presenta como tal. El criterio no se ajustó para alcanzar un valor objetivo.

### Qué afirmar y qué no

| Puedes afirmar | No puedes afirmar |
| --- | --- |
| Con el mismo protocolo, el ensamble red v4.2 + árboles es el método más consistente en las tres estaciones | Que el modelo tiene NSE mayor de 0,70 en las tres estaciones en toda la serie |
| La red sola supera a los árboles en el promedio de los tres tipos de vacío, porque no colapsa en vacíos largos | Que la red sola supera a los árboles en días aislados (ahí empatan o ganan los árboles) |
| NSE de 0,74–0,78 en días aislados en Santander (sin picos aislados) y Totoró, y de 0,74 en Buga en 2016–2018 | Que el NSE alto de la v2 (0,96–0,99) era real: tenía fuga |
| La serie final no tiene fuga y su integridad se comprueba en el código | Que los vacíos largos se reconstruyen bien: el NSE oficial es 0,10–0,30 |

**Limitaciones a declarar:** hiperparámetros heredados de la búsqueda Hyperband de la v2; bloques anidados en el protocolo A; no se calculó el ensamble con el protocolo A (solo sus componentes); Santander reconstruye solo 5 días con el umbral de 30 días; picos dudosos en Buga 2010 y Santander pendientes de verificar con IDEAM.

## Preguntas probables del jurado

Practica estas respuestas en voz alta; cada una debería caber en 30–60 segundos.

**1. ¿Por qué usar datos futuros no es trampa?** Porque el objetivo es reconstruir el pasado, no pronosticar. Cuando falta el caudal de un día de 2014, los días posteriores ya están medidos. Lo que no se puede usar es el valor que se reconstruye ni otros valores dentro del mismo vacío.

**2. ¿Cómo eligieron los hiperparámetros de los árboles?** Con `RandomizedSearchCV`: 15 combinaciones al azar por modelo, validación `TimeSeriesSplit` de 3 pliegues y el NSE como métrica de selección. La búsqueda aleatoria encuentra buenas combinaciones con muchas menos pruebas que una malla completa.

**3. ¿Qué es Hyperband y por qué no búsqueda en malla?** Es búsqueda aleatoria con descarte temprano: entrena muchas combinaciones pocas épocas, se queda con el mejor tercio y les da más épocas, hasta 80. En redes, una malla completa costaría días de CPU.

**4. ¿Por qué MSE como función de pérdida y por qué sobre el logaritmo?** MSE es derivable, penaliza los errores grandes y minimizarla equivale a maximizar el NSE. El logaritmo evita que unas pocas crecientes dominen el entrenamiento. El costo es una leve subestimación de los picos al volver a m³/s.

**5. ¿Por qué ReLU en las capas densas y salida lineal?** ReLU aporta no linealidad sin saturarse para valores positivos. La salida es lineal porque es regresión: una sigmoide o ReLU recortaría los valores predichos.

**6. ¿Qué diferencia hay entre R² y NSE?** NSE = 1 − SSE/SST penaliza forma, sesgo y escala. R² es el cuadrado de la correlación de Pearson y solo mide si las series se mueven juntas. Un modelo que predice el doble del caudal real tiene R² = 1 y NSE bajo.

**7. Con 3100 días observados y 94 000 parámetros, ¿no hay sobreajuste?** Hay riesgo, y se controla con Dropout, EarlyStopping (restaura los mejores pesos) y ReduceLROnPlateau. Pero la forma honesta de comprobarlo es evaluar en días que el modelo no vio y cuyo caudal está oculto en la entrada. Ver la sección de fuga de datos.

**8. ¿Hubo fuga de datos?** Responde con el guión de dos minutos de la sección anterior. Si ya corregiste el deep learning, explica qué cambiaste y muestra el NSE nuevo. Nunca respondas solo "no": es la pregunta donde más se nota la preparación.

**9. ¿Por qué no reconstruyeron vacíos de más de 100 días?** En un vacío largo, la ventana casi no tiene caudal medido alrededor y el modelo depende solo del clima y del promedio histórico. La incertidumbre crece mucho, así que esos días se dejan marcados como no reconstruidos.

**10. ¿Por qué los mismos hiperparámetros en las tres estaciones?** La búsqueda se hizo una vez por su costo (de 3 a 12 horas por red). Es una limitación; lo ideal es buscar por estación o al menos verificar que el desempeño no cambia mucho.

**11. ¿Por qué validar con días sueltos si los vacíos reales son continuos?** En árboles se siguió el diseño de Magyari-Sáska et al. (2025). Es una limitación: los días sueltos son más fáciles. Los experimentos con vacíos de 3 y 100 días intentaban cubrirlo, pero en las redes heredaron la fuga.

**12. ¿Qué aporta el modelo frente al promedio histórico?** Usar solo el promedio histórico del día del año da NSE negativo en Buga. Cualquier modelo con NSE mayor que 0 aporta información por encima de la climatología.

**13. ¿Cuál es su modelo final y por qué un ensamble?** Un ensamble de la red v4.2 con el método de árboles sin fuga. Los árboles aciertan cuando hay vecinos observados y la red cuando no los hay; como sus errores no coinciden, combinarlos reduce el error. Con el mismo protocolo tiene el mayor NSE medio en Buga y Santander y empata en Totoró, y nunca colapsa en vacíos largos como los árboles. Se combina con una regla única (50/50) en las tres estaciones.

**14. ¿Por qué en Buga el NSE es 0,74 en un protocolo y 0,49 en el otro?** Porque evalúan periodos distintos. En 2016–2018 el modelo final da 0,74–0,75 con cualquiera de los dos protocolos; la serie completa incluye 2010, con picos de hasta 44 m³/s que todos los métodos subestiman.

**15. ¿Excluyó datos para mejorar el NSE?** No en el resultado principal. El análisis sin picos aislados es de sensibilidad, con un criterio fijado antes de calcular y aplicado igual en las tres estaciones. La serie no se modificó.

**16. ¿Cómo eligió el método sin sesgo de selección?** Respuesta honesta: al principio se elegía por estación el ensamble de mayor NSE medio en la misma validación que se reporta, y eso es sesgo de selección. Tras la revisión se fijó una regla única (50/50) para las tres estaciones; en Totoró, la única que cambió, la diferencia es 0,002. La arquitectura sí viene de un criterio fijado de antemano, pero aplicado al protocolo A, cuyos días también se evalúan en el B; en el protocolo A las arquitecturas difieren en 0,02 NSE o menos en E1 y E2, así que ese sesgo es pequeño. Los días que se reconstruyen nunca entran en la decisión.

**17. ¿Por qué sus árboles dan 0,66 en el notebook y aquí menos?** En días sueltos la diferencia es pequeña (0,668 frente a 0,657 en Santander). En vacíos de varios días, calcular los rezagos antes de ocultar deja pasar el caudal de los otros días ocultos; sin esa fuga, los árboles colapsan en vacíos largos.

**18. ¿Qué haría para mejorar Santander?** Usar lluvia satelital sobre la cuenca (CHIRPS) o el caudal de una estación vecina como entrada, y verificar con IDEAM los 18 picos aislados.

**19. ¿Cómo sabe que no queda fuga?** Con una auditoría que altera el caudal de todos los días ocultos de un pliegue (+5 en log) y reconstruye todo lo que depende del caudal: climatología, escaladores, relleno amortiguado, canales de distancia, ventanas, objetivo residual y matriz de los árboles. Nada cambia (0,000000). La primera vez encontró que el escalador del canal de caudal usaba el rango de los días ocultos; se corrigió, se repitieron las nueve validaciones y el NSE cambió menos de 0,01. Script: `auditoria_fuga_validacion.py`.

**20. ¿La climatología del relleno incluye el día que se evalúa?** No. En validación se calcula sin los días de prueba ni de EarlyStopping, y al entrenar cada muestra usa la climatología sin su propio día (leave-one-out), para que el relleno sea igual de difícil al entrenar que al evaluar. El efecto medido de quitar ese día es el 0,1 % del residuo.

## Fórmulas y glosario

Estas son las fórmulas que el jurado puede pedirte escribir o interpretar.

```latex
\mathrm{NSE} = 1 - \frac{\sum_i (Q_{\mathrm{obs},i} - Q_{\mathrm{sim},i})^2}{\sum_i (Q_{\mathrm{obs},i} - \overline{Q}_{\mathrm{obs}})^2}
```

```latex
R^2 = \left( \frac{\sum_i (Q_{\mathrm{obs},i} - \overline{Q}_{\mathrm{obs}})(Q_{\mathrm{sim},i} - \overline{Q}_{\mathrm{sim}})}{\sqrt{\sum_i (Q_{\mathrm{obs},i} - \overline{Q}_{\mathrm{obs}})^2}\,\sqrt{\sum_i (Q_{\mathrm{sim},i} - \overline{Q}_{\mathrm{sim}})^2}} \right)^2
```

```latex
\mathrm{KGE} = 1 - \sqrt{(r - 1)^2 + (\alpha - 1)^2 + (\beta - 1)^2}, \quad \alpha = \frac{\sigma_{\mathrm{sim}}}{\sigma_{\mathrm{obs}}}, \quad \beta = \frac{\mu_{\mathrm{sim}}}{\mu_{\mathrm{obs}}}
```

```latex
\mathrm{PBIAS} = 100 \cdot \frac{\sum_i (Q_{\mathrm{obs},i} - Q_{\mathrm{sim},i})}{\sum_i Q_{\mathrm{obs},i}}
```

```latex
\mathrm{MAE} = \frac{1}{n}\sum_i |Q_{\mathrm{obs},i} - Q_{\mathrm{sim},i}|, \qquad \mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_i (Q_{\mathrm{obs},i} - Q_{\mathrm{sim},i})^2}
```

| Métrica | Ideal | Cómo leerla |
| --- | --- | --- |
| NSE | 1 | 0 = igual que predecir el promedio; negativo = peor que el promedio. Moriasi et al. (2007): > 0,75 muy bueno, 0,65–0,75 bueno, 0,50–0,65 satisfactorio |
| R² | 1 | Solo correlación; no detecta sesgo ni errores de escala |
| KGE | 1 | Separa correlación (r), variabilidad (α) y sesgo (β) |
| PBIAS | 0 % | Positivo = el modelo subestima; negativo = sobrestima. Con tu fórmula, ±25 % es el límite usual |
| MAE y RMSE | 0 | En m³/s. RMSE castiga más los errores grandes |

| Término | Definición corta |
| --- | --- |
| Reconstrucción (imputación) | Estimar valores faltantes de una serie usando todo lo observado antes y después |
| Fuga de datos | Usar al entrenar o evaluar información que no estaría disponible en el uso real |
| Rezago / adelanto | Valor de días anteriores (`shift(n)`) / posteriores (`shift(-n)`) |
| Ventana deslizante | Bloque de días consecutivos que la red recibe como una muestra |
| Época | Una pasada completa por los datos de entrenamiento |
| Lote (batch) | Grupo de muestras con el que se actualizan los pesos una vez |
| Tasa de aprendizaje | Tamaño del paso al ajustar los pesos |
| Dropout | Apagar neuronas al azar durante el entrenamiento para reducir el sobreajuste |
| Sobreajuste | Memorizar el entrenamiento y fallar en datos nuevos |
| Bagging / boosting | Promediar árboles independientes / encadenar árboles que corrigen el error del anterior |
| Successive halving | Entrenar muchas opciones poco tiempo y quedarse con las mejores para entrenarlas más |
| Climatología | Promedio histórico de un día o mes del año, usado como referencia |

### Referencias citadas en esta guía

- Bergstra, J. y Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13.
- Hochreiter, S. y Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8).
- Kingma, D. P. y Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
- Legates, D. R. y McCabe, G. J. (1999). Evaluating the use of "goodness-of-fit" measures in hydrologic and hydroclimatic model validation. *Water Resources Research*, 35(1).
- Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A. y Talwalkar, A. (2018). Hyperband: A novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research*, 18.
- Magyari-Sáska, Z. et al. (2025). *Applied Sciences*, 15(3), 1242. https://doi.org/10.3390/app15031242
- Moriasi, D. N. et al. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. *Transactions of the ASABE*, 50(3).

Las referencias se citan de memoria; verifica volumen y páginas antes de ponerlas en el documento.
