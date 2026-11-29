# Explicaciones de la metodología y de los resultados

Complemento de la guía de estudio. Explica, con los números finales, por qué se hizo cada cambio, cómo leer los resultados y qué se puede afirmar.

Autor: Oscar Mauricio Montaño Bolaños · 27 de noviembre de 2026

---

## 1. Reconstruir no es pronosticar

En reconstrucción, el modelo **sí** puede usar información del pasado y del futuro del vacío: los caudales observados antes y después, y la lluvia y el clima de toda la ventana. Lo único que no puede usar es **el caudal del día que intenta reconstruir**, porque en un vacío real ese valor no existe.

| Información | En un vacío real | ¿Se puede usar? |
|---|---|---|
| Caudal de días vecinos observados (antes y después) | Existe | Sí |
| Lluvia, temperatura, humedad, evaporación y radiación | Existe | Sí |
| Calendario (mes, día del año) | Existe | Sí |
| Caudal del día *t* | **No existe** | **No** |
| Caudal de los otros días del mismo vacío | **No existe** | **No** |

Separar pasado y futuro evita la *fuga temporal*, propia del pronóstico. Aquí el riesgo es otro: la **fuga del objetivo**, cuando la respuesta viaja dentro de la entrada.

## 2. La fuga de la versión v2 y su corrección

**El problema.** En la v2, la ventana de 23 días de cada muestra incluía el canal `Q_log_input` del propio día *t*, que es exactamente la respuesta (correlación 1,000). La red aprendió a copiar esa casilla y obtuvo NSE de 0,96–0,99. Además, las máscaras de evaluación se aplicaban **después** de predecir: solo elegían qué predicciones calificar, sin ocultar nada.

**La prueba.** Con los modelos v2 guardados, al ocultar solo el caudal del día *t* (sus vecinos seguían visibles), el NSE cayó de 0,97–0,99 a 0,32–0,54.

**La corrección** se hizo en varias versiones:

| Versión | Qué se cambió | Por qué |
|---|---|---|
| v3 | El caudal del día *t* nunca entra en su ventana; bloque de prueba cronológico con purga; escaladores solo con entrenamiento; máscaras que ocultan en todas las ventanas | Eliminar la fuga |
| v4 | Canal de máscara, relleno por interpolación, tres modos de ocultamiento, lluvia antecedente (P_7d, P_30d), objetivo residual | En la v3 la red no distinguía un dato real de un relleno y partía de un valor pobre (el promedio histórico) |
| v4.1 | Máscaras solo en el tramo observado, purga antes del EarlyStopping, XGBoost con el mismo entrenamiento, métricas agregadas, criterio de selección fijado de antemano | Correcciones de una revisión externa |
| v4.2 | Relleno amortiguado hacia la climatología, canales de distancia, calendario continuo, umbral por estación | Mejorar los vacíos largos y eliminar los saltos de fecha |
| Ensamble | Validación con el protocolo del notebook de árboles y combinación red + árboles | Comparación justa y modelo más consistente |

**Garantía en el código.** Cada notebook v4.2 altera el caudal real de 300 días y verifica que su entrada no cambia (diferencia 0,000000). Si cambiara, la ejecución se detiene.

## 3. Por qué el método de árboles sí es válido

En el notebook de árboles, la máscara pone `NaN` **antes** de reentrenar el `IterativeImputer`, y la fila del día oculto no contiene su propio caudal. Eso cumple la regla de reconstrucción.

Tiene un matiz que se declara: los rezagos y adelantos de caudal se calculan **antes** de ocultar. En días sueltos el efecto es pequeño (NSE 0,668 frente a 0,657 en Santander), así que sus resultados publicados, que solo evalúan días sueltos, siguen siendo válidos. En vacíos de varios días, en cambio, esos rezagos contienen el caudal real de los otros días ocultos e inflan mucho el resultado (en vacíos largos, 0,50–0,79 frente a −0,25 a 0,11 sin esa ventaja). Por eso, para comparar con el deep learning se usó la versión "estricta", con los rezagos calculados después de ocultar.

## 4. Los dos protocolos de evaluación

| | Protocolo A · bloque cronológico final | Protocolo B · validación cruzada |
|---|---|---|
| Dónde | Notebooks v4.x (divisiones 90/10 a 70/30) | `validacion_cruzada_ensamble.py` (10 particiones) |
| Qué días se evalúan | Solo el tramo final de la serie | Días al azar en toda la serie; cada día una vez |
| Con qué se entrena | Solo con el pasado | Con todo lo demás, antes y después |
| Para qué sirve | Elegir la arquitectura de la red y probar robustez en el tiempo | Elegir el modelo final; imita la reconstrucción real y es el protocolo del notebook de árboles |

**No se comparan entre sí.** Cada método se compara con los demás dentro del mismo protocolo.

Tipos de vacío: **E1** = días sueltos; **E2** = vacíos de hasta 3 días; **E3** = vacíos de hasta 100 días.

## 5. Por qué el método de árboles parecía mejor que el deep learning

El notebook de árboles reportaba NSE de 0,66 en Santander y las notebooks DL 0,45. Esa diferencia venía del **protocolo**, no del modelo:

| | Árboles | Red |
|---|---|---|
| Con el protocolo de las notebooks DL (bloque final) | 0,37 | 0,45 |
| Con el protocolo del notebook de árboles (toda la serie) | 0,66 | 0,63 |

Con el mismo protocolo, los árboles ganan por poco en días sueltos, empatan en vacíos cortos y **colapsan en vacíos largos**, mientras que la red no. Los árboles aciertan en días sueltos porque sus 31 variables (caudal del día anterior y siguiente, lluvia de los días posteriores) funcionan como una interpolación corregida por lluvia; sin vecinos observados pierden sus variables más fuertes.

## 6. El modelo final: ensamble red + árboles

Como los dos métodos fallan en casos distintos, combinarlos reduce el error:

```
caudal reconstruido = 0,5 × red v4.2 + 0,5 × árboles (en escala logarítmica)
```

- Se probaron tres formas de combinar. El **promedio simple** fue el mejor y el más robusto: no tiene pesos que ajustar y no puede sobreajustarse (Clemen, 1989).
- **Regla única** en las tres estaciones: promedio 50/50. Antes se elegía por estación el candidato de mayor NSE medio en la misma validación que se reporta; una revisión externa señaló que eso es sesgo de selección y un grado de libertad extra, y se fijó una sola regla (en Totoró, la única estación que cambió, la diferencia es 0,002 NSE).

| Estación | Modelo final | Red | NSE medio E1–E3 | Red sola | Árboles sin fuga |
|---|---|---|---|---|---|
| Buga | Ensamble 50/50 | BiLSTM | **0,407** | 0,334 | 0,334 |
| Santander | Ensamble 50/50 | CNN-BiLSTM | **0,453** | 0,400 | 0,339 |
| Totoró | Ensamble 50/50 | CNN-BiLSTM | **0,594** | 0,590 | 0,513 |

Tiene el mayor NSE medio en Buga y Santander y empata con la selección por distancia en Totoró; a diferencia de los árboles, nunca colapsa en vacíos largos.

### Auditoría de fuga (29 de noviembre de 2026)

La prueba de perturbación de los notebooks deja fijos la climatología y los escaladores. `auditoria_fuga_validacion.py` altera el caudal de **todos** los días ocultos de un pliegue y reconstruye todo lo que depende de él: climatología, escaladores, relleno amortiguado, canales de distancia, ventanas, objetivo residual y matriz de los árboles.

- Encontró que el escalador del canal de caudal tomaba su mínimo y máximo de toda la serie, incluidos los días ocultos (el rango cambiaba en 2 a 4 de 10 particiones). No entraba el valor de ningún día, pero en sentido estricto es una fuga. Se corrigió: el escalador se ajusta solo con días visibles.
- La climatología del relleno ya excluía los días de prueba y de EarlyStopping. Además, ahora cada muestra de entrenamiento usa la climatología sin su propio día (leave-one-out); el efecto medido era el 0,1 % del residuo.
- Tras la corrección la auditoría da 0,000000 en todos los componentes. Se repitieron las nueve validaciones y la reconstrucción final: el NSE cambió menos de 0,01.

## 7. Cómo leer las dos tablas de resultados

**Tabla oficial** (protocolo B, todos los días). Es la que va en la tabla principal del documento.

| Estación | NSE E1 | NSE E2 | NSE E3 |
|---|---|---|---|
| Buga | 0,489 | 0,475 | 0,256 |
| Santander | 0,657 | 0,598 | 0,103 |
| Totoró | 0,777 | 0,706 | 0,298 |

**NSE con condición declarada.** El mismo modelo final, en condiciones más favorables y declaradas. No son máximos escogidos entre métodos después de ver los resultados. Cada valor debe citarse con su condición.

| Condición | Qué se hace | Valores |
|---|---|---|
| **2016–2018** | Las mismas predicciones, evaluadas solo en el tramo de los notebooks v4.x; deja fuera 2010, con crecientes de hasta 44 m³/s | Buga 0,744 (E1) y 0,695 (E2) |
| **Sin picos aislados** | Se excluyen los días en que el caudal se multiplica por más de 5 y al día siguiente cae a menos de la mitad; criterio fijado antes de calcular | Santander 0,744 (E1) y 0,688 (E2); Totoró 0,788 (E1) y 0,713 (E2) |

**Ejemplo con Buga, días sueltos:** 0,489 en toda la serie, 0,744 en 2016–2018 y 0,575 sin los 9 picos sospechosos. Es como un promedio de carrera de 3,5 con 4,5 en los dos últimos años: en la hoja de vida va el promedio general, y el 4,5 se menciona como "en los dos últimos años".

**Lo que no se puede hacer:**

1. Poner el mejor valor sin su condición.
2. Tomar el mejor valor de cada celda y presentarlo como el desempeño del modelo.
3. Usar los valores con fuga: la DL v2 (0,96–0,99) y los árboles con rezagos calculados antes de ocultar en vacíos de varios días.

## 8. Por qué cada estación rinde distinto

| | Buga | Santander | Totoró |
|---|---|---|---|
| Variabilidad del caudal (CV) | 0,71 | **1,59** | 0,60 |
| Pico máximo / mediana | 14 | **29** | 9 |
| % de días con caudal | 96 % | **64 %** | 89 % |
| Vacíos reales (mediana) | 2 d | **56 d** | 1 d |
| Correlación caudal–lluvia de 7 días | 0,37 | 0,34 | **0,52** |

- **Totoró** es la más fácil: río regular, buena relación con la lluvia y pocos vacíos.
- **Santander** es la más difícil: crecientes muy bruscas, muchos datos faltantes, un periodo de prueba más húmedo que el de entrenamiento y una estación de lluvia que representa poco la cuenca. Tiene 18 picos aislados de un día (hasta 93 m³/s) que deben verificarse con IDEAM.
- **Buga** rinde 0,74 en 2016–2018, pero baja en toda la serie por **2010**: picos de un solo día de hasta 44 m³/s con poca lluvia registrada, tramos planos que sugieren datos estimados, y un noviembre–diciembre muy lluvioso con caudales moderados. Todos los métodos fallan en ese año.

## 9. Umbral de reconstrucción

- **Buga y Totoró: 100 días.** Se reconstruyen 126 y 73 días. En Totoró se restauraron además 502 días con caudal medido que la limpieza original de los cuadernos había descartado (ver `restaurar_observados.py`).
- **Santander: 30 días.** En vacíos largos ningún método superó un NSE de alrededor de 0,1. Con este umbral se reconstruyen solo 5 días, porque la mayoría de sus vacíos reales duran más; es un resultado y una limitación que se reportan.

## 10. Qué afirmar y qué no

| Se puede afirmar | No se puede afirmar |
|---|---|
| Con el mismo protocolo, el ensamble es el método más consistente en las tres estaciones | Que el modelo tiene NSE mayor de 0,70 en las tres estaciones en toda la serie |
| La red sola supera a los árboles en el promedio de los tres tipos de vacío | Que la red sola supera a los árboles en días aislados |
| El modelo final alcanza NSE de 0,74–0,78 en días aislados en Santander (sin picos aislados) y Totoró, y de 0,74 en Buga en 2016–2018 | Que los NSE de la v2 (0,96–0,99) eran reales |
| La serie final no tiene fuga y su integridad se verifica en el código | Que los vacíos largos se reconstruyen bien |
| La regla del ensamble es la misma en las tres estaciones | Que toda la configuración se fijó sin ver resultados: la arquitectura se eligió con el protocolo A |

**Frase para el jurado:** "El modelo final alcanza NSE de 0,74–0,78 en días aislados en Santander y Totoró (sin los picos aislados en Santander) y de 0,74 en Buga en 2016–2018; el desempeño baja en años con crecientes extremas y en vacíos largos."

## 11. Limitaciones

- Los hiperparámetros de las redes vienen de la búsqueda Hyperband de la v2; no se repitió la búsqueda.
- En el protocolo A los bloques de prueba están anidados (todos terminan el último día con caudal).
- El ensamble no se evaluó con el protocolo A; solo sus componentes.
- La arquitectura de cada estación se eligió con el protocolo A, cuyos días también se evalúan en el protocolo B; el sesgo es pequeño (las arquitecturas difieren en 0,02 NSE o menos en E1 y E2).
- El cambio del NSE al KGE en vacíos largos en la v4 fue posterior a ver los resultados; desde la v4.1 se reportan ambos.
- Picos dudosos en Buga 2010 y en Santander, pendientes de verificar con IDEAM.

## 12. Trabajo futuro

- Lluvia satelital sobre la cuenca (por ejemplo CHIRPS) para Santander.
- Caudal de una estación vecina o aguas arriba como variable de entrada, el método más efectivo en la literatura para vacíos largos.
- Repetir la búsqueda de hiperparámetros con el esquema v4.2.
- Validación cruzada por bloques temporales independientes (Roberts et al., 2017).

## Referencias

Verificar volumen y páginas antes de citar.

- Bergmeir, C., Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences* 191.
- Cao, W. et al. (2018). BRITS: Bidirectional recurrent imputation for time series. *NeurIPS 31*.
- Che, Z. et al. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports* 8:6085.
- Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography. *International Journal of Forecasting* 5.
- Du, W., Côté, D., Liu, Y. (2023). SAITS: Self-attention-based imputation for time series. *Expert Systems with Applications* 219:119619.
- Grinsztajn, L., Oyallon, E., Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 35*.
- Kratzert, F. et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23:5089–5110.
- Legates, D. R., McCabe, G. J. (1999). Evaluating the use of "goodness-of-fit" measures in hydrologic and hydroclimatic model validation. *Water Resources Research* 35(1).
- Pushpalatha, R. et al. (2012). A review of efficiency criteria suitable for evaluating low-flow simulations. *Journal of Hydrology* 420–421:171–182.
- Ren, H. et al. (2022). Technical note: Using long short-term memory models to fill data gaps in hydrological monitoring networks. *HESS* 26:1727–1743.
- Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8).
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks* 5.
