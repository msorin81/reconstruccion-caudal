# Reconstrucción de caudal con deep learning — versión final (v4.2 + ensamble)

Este paquete contiene el flujo final de deep learning de la tesis, corregido para no tener fuga de datos, y la reconstrucción final de las series de caudal de Buga, Santander de Quilichao y Totoró.

Autor: Oscar Mauricio Montaño Bolaños · Noviembre de 2026

## Modelo final

En las tres estaciones el modelo final es un **ensamble híbrido**: la red v4.2 (relleno amortiguado + corrección con red recurrente) combinada con el método de árboles sin fuga (IterativeImputer + XGBoost) con una regla única: promedio 50/50 en log(1+Q).

| Estación | Modelo final | Red | NSE medio E1–E3* | Umbral de reconstrucción | Días reconstruidos |
|---|---|---|---|---|---|
| Buga | Ensamble 50 % red + 50 % árboles | BiLSTM | 0,407 | 100 días | 126 |
| Santander | Ensamble 50 % red + 50 % árboles | CNN-BiLSTM | 0,453 | 30 días | 5 |
| Totoró | Ensamble 50 % red + 50 % árboles | CNN-BiLSTM | 0,594 | 100 días | 73 |

\* Validación cruzada de 10 particiones con el protocolo del notebook de árboles. E1 = días sueltos, E2 = vacíos de hasta 3 días, E3 = vacíos de hasta 100 días.

## Estructura

```
├── reconstruccion_final.py          ← paso 3: reconstrucción final de una estación
├── resultados_finales.ipynb         ← notebook de presentación: tablas y figuras finales (solo lee resultados)
├── generar_notebook_resultados.py   ← regenera y ejecuta resultados_finales.ipynb
├── consolidar_resultados.py         ← paso 4: tablas consolidadas (oficial y NSE con condición)
├── restaurar_observados.py          ← restaura caudales medidos descartados por la limpieza (lo llama el paso 3)
├── auditoria_fuga_validacion.py     ← prueba de perturbación completa de la validación cruzada (debe dar 0,000000)
├── exportar_escaladores.py          ← modelos y escaladores para la aplicación
├── actualizar_csv_repositorio.py    ← actualiza datos/reconstruidos/ desde las series finales
├── Buga/ · Santander/ · Totoro/
│   ├── 2026-11-26-DL_v4_2_<estación>.ipynb   ← paso 1: red v4.2, protocolo A (bloque final)
│   ├── 2026-11-26-DL_v4_1_<estación>.ipynb   ← (Buga y Totoró) evidencia de la arquitectura elegida
│   ├── validacion_cruzada_ensamble.py        ← paso 2: protocolo B + ensambles
│   └── <datos de entrada>.xlsx
├── resultados/
│   ├── tabla_resultados_finales.xlsx         ← decisión final, tablas por estación, sensibilidad
│   ├── validacion_cruzada_E{1,2,3}_<estación>.xlsx
│   ├── <estación>_caudal_reconstruccion_final.xlsx   ← serie final
│   └── figuras/
├── modelos/   ← redes finales entrenadas (.keras)
└── documentacion/
    ├── Explicaciones_metodologia_y_resultados.md   ← empezar por aquí
    ├── Guia_estudio_sustentacion.pdf / .docx / .md
    ├── Informe_resultados_finales_reconstruccion_caudal.docx
    └── Fuga_datos_DL_correccion_v3_historico.docx  ← documento histórico de la corrección v3
```

Para entender las decisiones y cómo leer los resultados, ver `documentacion/Explicaciones_metodologia_y_resultados.md`.

## Cómo ejecutar

Requisitos: Python 3.12, TensorFlow 2.21, scikit-learn 1.5, xgboost, pandas, openpyxl, matplotlib, hydroeval.

1. **Notebook v4.2 de la estación** (opcional para reproducir el protocolo A; unos 30 minutos). Ábrelo en su carpeta y ejecútalo completo. Para una prueba rápida, define la variable de entorno `MODO_PRUEBA=1`.
2. **Validación cruzada con ensamble** (unos 60–90 minutos por experimento), desde la carpeta de la estación:
   ```
   python validacion_cruzada_ensamble.py E1
   python validacion_cruzada_ensamble.py E2
   python validacion_cruzada_ensamble.py E3
   ```
   Se pueden correr en paralelo; `NHILOS` fija los hilos por proceso (p. ej., `NHILOS=4`). Con `--rapido` se hace una prueba de 3 particiones y 2 épocas.
3. **Reconstrucción final**, desde la carpeta raíz del paquete:
   ```
   python reconstruccion_final.py Buga
   python reconstruccion_final.py Santander
   python reconstruccion_final.py Totoro
   ```
   Usa la regla única (ensamble promedio 50/50); la tabla de la validación del paso 2 se exporta solo como referencia (busca los archivos en la carpeta de la estación o en `resultados/`).
4. **Consolidación de resultados**, desde la carpeta raíz del paquete:
   ```
   python consolidar_resultados.py
   ```
   Actualiza `resultados/tabla_resultados_finales.xlsx` con las hojas `Resultados_modelo_final` (resultado oficial), `Mejores_NSE_validos` (máximo por condición entre todos los métodos; solo referencia, no es el desempeño del modelo final) y `Todos_los_resultados`. Excluye los resultados con fuga (DL v2 y árboles con rezagos calculados antes de ocultar).

## Qué hace cada versión

| Versión | Cambio principal |
|---|---|
| v3 | Corrección de la fuga: el caudal del día *t* nunca entra en su propia ventana; bloque de prueba con purga; escaladores solo con entrenamiento |
| v4 | Canal de máscara, relleno por interpolación, tres modos de ocultamiento, lluvia antecedente (P_7d, P_30d) y objetivo residual |
| v4.1 | Máscaras en el tramo observado, purga antes del EarlyStopping, XGBoost con el mismo entrenamiento, métricas agregadas, criterio de selección fijado antes de correr |
| v4.2 | Relleno amortiguado hacia la climatología, canales de distancia, calendario continuo, umbral por estación |
| Ensamble | Validación con el protocolo del notebook de árboles y combinación red + árboles |

## Garantías contra la fuga de datos

- **Prueba de perturbación** en el PASO 4 de cada notebook: al alterar el caudal real del día *t*, su entrada no cambia (diferencia 0,000000); si cambiara, la ejecución se detiene.
- Las máscaras de evaluación ocultan el caudal en **todas** las ventanas antes de predecir.
- El método de árboles calcula sus rezagos **después** de ocultar los días.
- **Auditoría de fuga** (`auditoria_fuga_validacion.py`): altera el caudal de todos los días ocultos de un pliegue y reconstruye climatología, escaladores, relleno, distancias, ventanas, objetivo residual y matriz de árboles. Da 0,000000 en todos los componentes. Encontró y se corrigió que el escalador del canal de caudal usaba el rango de los días ocultos; además, el relleno de entrenamiento usa la climatología sin el propio día (leave-one-out). Efecto en el NSE: menos de 0,01.
- El ensamble usa una regla única en las tres estaciones (promedio 50/50), no la de mayor NSE en la misma validación que se reporta. La arquitectura de cada estación se eligió con un criterio fijado de antemano aplicado al protocolo A, cuyos días también se evalúan en el protocolo B (sesgo pequeño: las arquitecturas difieren en 0,02 NSE o menos en E1 y E2). Los días reconstruidos nunca intervienen.
- `reconstruccion_final.py` comprueba que ningún valor observado cambió y que solo se escribieron días que eran vacíos reales.

## Limitaciones

- Los hiperparámetros de las redes vienen de la búsqueda Hyperband de la v2; no se repitió la búsqueda.
- En el protocolo A los bloques de prueba están anidados; se reportan por división.
- Los vacíos largos se reconstruyen con desempeño bajo (NSE 0,10–0,30).
- Buga 2010 y Santander tienen picos aislados de un día que deben verificarse con IDEAM; el análisis de sensibilidad está en `tabla_resultados_finales.xlsx`.
- Santander reconstruye solo 5 días con el umbral de 30 días.

## Referencias principales

Verificar volumen y páginas antes de citar.

- Che, Z. et al. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports* 8:6085.
- Cao, W. et al. (2018). BRITS: Bidirectional recurrent imputation for time series. *NeurIPS 31*.
- Du, W., Côté, D., Liu, Y. (2023). SAITS: Self-attention-based imputation for time series. *Expert Systems with Applications* 219:119619.
- Kratzert, F. et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23:5089–5110.
- Pushpalatha, R. et al. (2012). A review of efficiency criteria suitable for evaluating low-flow simulations. *Journal of Hydrology* 420–421:171–182.
- Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography. *International Journal of Forecasting* 5.
