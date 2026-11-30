# Material histórico de la versión v1.0 (con fuga de datos)

> **Los resultados de deep learning de esta carpeta no son válidos.** En la red v2 la ventana de entrada incluía el caudal real del día que se debía reconstruir (canal `Q_log_input` del día t), y las máscaras de evaluación se aplicaban después de predecir. Por eso los NSE de 0,82 a 0,99 que aparecen aquí están inflados. Al ocultar solo el caudal del día t, el NSE de estos mismos modelos cae a 0,32–0,54.

Este material se conserva para la trazabilidad del trabajo y para explicar la corrección. No lo usan la aplicación ni el flujo final. Los resultados vigentes están en [`../dl_v4_2/`](../dl_v4_2/) y la explicación de la fuga en [`../dl_v4_2/documentacion/`](../dl_v4_2/documentacion/).

| Carpeta o archivo | Contenido | Estado |
|---|---|---|
| `notebooks/02_dl_reconstruccion_*.ipynb` | Cuadernos de la red v2 (LSTM, BiLSTM, CNN-BiLSTM) | Fuga de datos |
| `modelos/modelo_cnn_bilstm_v2_*.keras` | Modelos CNN-BiLSTM v2 que usaba la aplicación v1.0 | Fuga de datos |
| `resultados/tablas/` | Tablas generadas por los cuadernos v2: comparación integrada de experimentos, resumen anual-mensual y análisis de vacíos | Las métricas de la red tienen fuga |
| `resultados/ablacion/` | Ablación de variables de la red v2 y comparación con XGBoost | La parte de la red tiene fuga |
| `docs/video_proyecto_grado.mp4` | Video del proyecto grabado el 18 de noviembre de 2026, antes de la corrección | Muestra resultados con fuga |

Los cuadernos `02_dl_*` se movieron desde `notebooks/`; sus rutas relativas (`../datos/`, `../modelos/`) apuntan a la ubicación original, así que para volver a ejecutarlos hay que usar la etiqueta [`v1.0-tesis`](https://github.com/msorin81/reconstruccion-caudal/tree/v1.0-tesis).
