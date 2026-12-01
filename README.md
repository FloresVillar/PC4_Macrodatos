#  Análisis Predictivo y Segmentación del Consumo Eléctrico Rural (ADINELSA) con Apache Spark ML

> **Curso:** CC531 – Análisis en Macrodatos | **Práctica Calificada 04**  
> **Stack Tecnológico:** Apache Spark 3.3.2 | Scala 2.12.15 | OpenJDK 1.8.0_202 | Spark MLlib (`org.apache.spark.ml`)

> **Integrantes:**
```
    - Flores Villar, Esau
    
    - Montalvo Espinoza, José Manuel
```

---

##  Tabla de Contenidos
1. [Introducción y Objetivo del Proyecto](#1-introducción-y-objetivo-del-proyecto)
2. [Descripción Detallada del Dataset (Punto 2)](#2-descripción-detallada-del-dataset-punto-2)
3. [Arquitectura del Pipeline y Proceso de Limpieza](#3-arquitectura-del-pipeline-y-proceso-de-limpieza)
4. [Explicación Técnica Detallada del Código (`Practica04_ADINELSA.scala`)](#4-explicación-técnica-detallada-del-código-practica04_adinelsascala)
5. [Resultados y Evaluación de Modelos de Machine Learning (Punto 3)](#5-resultados-y-evaluación-de-modelos-de-machine-learning-punto-3)
   - [5.1 Modelos de Clasificación Multiclase](#51-modelos-de-clasificación-multiclase)
   - [5.2 Modelos de Regresión](#52-modelos-de-regresión)
   - [5.3 Modelo de Agrupamiento No Supervisado (K-Means)](#53-modelo-de-agrupamiento-no-supervisado-k-means)
6. [Curvas de Pérdida y Convergencia](#6-curvas-de-pérdida-y-convergencia)
7. [Pruebas de Inferencia Post-Entrenamiento](#7-pruebas-de-inferencia-post-entrenamiento)
8. [Estructura del Repositorio y Guía de Ejecución](#8-estructura-del-repositorio-y-guía-de-ejecución)

---

## 1. Introducción y Objetivo del Proyecto

El presente proyecto implementa un flujo completo de ingeniería de datos y aprendizaje automático distribuido utilizando **Apache Spark MLlib** en **Scala** sobre el registro histórico de facturación y consumo eléctrico de la **Empresa de Administración de Infraestructura Eléctrica S.A. (ADINELSA)** correspondiente al periodo marzo 2023.

El propósito técnico abarca tres frentes analíticos:
1. **Clasificación Multiclase:** Categorizar el nivel de demanda energética de cada suministro en **Bajo**, **Medio** o **Alto** a partir de sus características contractuales y ubicación geográfica.
2. **Regresión Supervisada:** Estimar el monto económico facturado (`MONTO_SOLES`) en función del consumo activo, potencia contratada, tarifa eléctrica y departamento.
3. **Agrupamiento No Supervisado (Clustering):** Descubrir perfiles naturales de usuarios rurales y comerciales mediante **K-Means**, validando la granularidad óptima con el **Método del Codo (WSSSE)** y el **Coeficiente de Silhouette**.

---

## 2. Descripción Detallada del Dataset (Punto 2)

El conjunto de datos utilizado proviene de la Plataforma Nacional de Datos Abiertos del Perú (`ConsumoEnergiaADINELSA202303.csv`), con un volumen inicial de **77,196 registros** (8.45 MB) y **12 atributos** que describen la actividad eléctrica en **13 departamentos**, **58 provincias** y **284 distritos** del país.

### 2.1 Diccionario de Variables

| N° | Nombre del Campo | Tipo de Dato | Rol en el Pipeline | Descripción Técnica |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `FECHA_CORTE` | `Integer` | Descartada (Metadata) | Fecha de publicación y corte administrativo del registro (`20230414`). |
| 2 | `PERIODO_FACTURACION` | `Integer` | Descartada (Constante) | Año y mes de facturación evaluado (`202303`). |
| 3 | `UUID` | `String` | Clave de Deduplicación | Identificador único anonimizado del suministro eléctrico. |
| 4 | `DEPARTAMENTO` | `String` | Feature Categórica | Región geográfica del suministro (13 departamentos; ej. Lima, Arequipa, Ancash, Ayacucho). |
| 5 | `PROVINCIA` | `String` | Descartada (Granularidad) | Provincia donde se ubica el punto de suministro (58 categorías). |
| 6 | `DISTRITO` | `String` | Descartada (Alta Cardinalidad) | Distrito específico (284 categorías, omitida para evitar dispersión excesiva en One-Hot Encoding). |
| 7 | `LOCALIDAD` | `String` | Descartada (Alta Cardinalidad) | Centro poblado o comunidad rural atendida. |
| 8 | `TARIFA` | `String` | Feature Categórica (`TARIFA_CLEAN`) | Pliego tarifario regulado por OSINERGMIN (`BT5B`, `BT8`, `BT6`, `MT2`, `MT3`, etc.). |
| 9 | `CONSUMO_KW` | `Double` | Target Clasificación / Feature Regresión | Energía activa consumida durante el mes medida en kilovatios-hora ($\text{kWh}$). |
| 10 | `POTENCIA_CONTRATADA` | `Double` | Feature Numérica | Capacidad máxima de potencia acordada en el contrato de suministro ($\text{kW}$). |
| 11 | `MONTO_SOLES` | `Double` | Target Regresión / Feature Clustering | Importe total facturado al usuario en moneda nacional ($\text{S/}$). |
| 12 | `UBIGEO` | `Integer` | Descartada (Redundante) | Código geográfico estándar INEI de 6 dígitos (redundante con `DEPARTAMENTO`). |

### 2.2 Estadísticos Descriptivos y Perfil de la Población

La distribución del consumo eléctrico rural presenta una fuerte asimetría positiva (cola larga hacia la derecha), característica de redes que atienden mayoritariamente hogares subsidiados bajo el Fondo de Compensación Social Eléctrica (**FOSE**) junto a un pequeño porcentaje de cargas comerciales o de alumbrado público:

| Variable Numérica | Mínimo | Percentil 25 (Q1) | Mediana (Q2) | Percentil 75 (Q3) | Percentil 95 | Percentil 99 | Percentil 99.9 | Máximo Original |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CONSUMO_KW` ($\text{kWh}$)** | 0.00 | 1.00 | 8.63 | 23.00 | 95.00 | 264.00 | 1,377.61 | 78,276.36 |
| **`POTENCIA_CONTRATADA` ($\text{kW}$)** | 1.00 | 1.00 | 1.00 | 3.00 | 85.00 | 120.00 | 120.00 | 300.00 |
| **`MONTO_SOLES` ($\text{S/}$)** | -3.80 | 0.00 | 7.10 | 46.60 | 401.83 | 706.80 | 4,086.80 | 220,444.00 |

---

## 3. Arquitectura del Pipeline y Proceso de Limpieza

Para garantizar integridad estadística, evitar fuga de datos (*data leakage*) y preparar tensores numéricos estandarizados, se diseñó un proceso de depuración en dos fases:

### Fase 1: Auditoría y Limpieza Determinística (`DataFrame`)
1. **Eliminación de valores nulos:** Aplicación de `.na.drop()` para descartar registros incompletos (0 nulos detectados en origen).
2. **Saneamiento de dominio físico y contable:** Filtrado mediante `MONTO_SOLES >= 0 && CONSUMO_KW >= 0 && POTENCIA_CONTRATADA > 0`. Se removieron **12 registros** con montos negativos (hasta `-3.80` soles) correspondientes a notas de crédito o refacturaciones administrativas.
3. **Deduplicación por clave de negocio (`UUID`):** Se detectaron **34 filas** duplicadas exactas y **304 registros** con `UUID` repetido por refacturación en el mismo periodo. Al ejecutar `.dropDuplicates("UUID")` *después* de filtrar montos negativos, se conservó únicamente el registro válido por suministro.
4. **Control de valores atípicos extremos (*Outliers*):** El 0.1% superior del dataset concentra suministros industriales atípicos (hasta `78,276.36 kWh` y `S/ 220,444.00`) que distorsionan el error cuadrático medio (MSE) de los regresores lineales. Se acotó la muestra al **99.9% de la población operativa** (`CONSUMO_KW <= 1500.0 && MONTO_SOLES <= 5000.0`).
5. **Ingeniería de características (`TARIFA_CLEAN`):** Las tarifas mayoritarias (`BT5B` residencial, `BT8` sistemas fotovoltaicos domiciliarios y `BT6` alumbrado público) se mantuvieron explícitas, consolidando las tarifas de media tensión minoritarias en la categoría `"OTRAS"`.

| Paso de Depuración | Criterio Aplicado | Registros Resultantes |
| :--- | :--- | :---: |
| **Dataset Crudo** | Lectura inicial con `inferSchema` | `77,196` |
| **Integridad y Negativos** | Eliminación de nulos, `MONTO_SOLES < 0` y `POTENCIA_CONTRATADA <= 0` | `77,184` |
| **Deduplicación** | Eliminación de suministros duplicados por clave única (`UUID`) | `76,880` |
| **Filtrado de Outliers** | Exclusión del percentil $>99.9$ (`CONSUMO_KW <= 1500` y `MONTO_SOLES <= 5000`) | **`76,808`** |

> **Balance de Depuración:** De **77,196 registros iniciales**, se depuraron **388 registros anómalos** (0.50%), consolidando una base limpia de **76,808 suministros** dividida mediante muestreo aleatorio reproducible (`seed = 42L`) en **80% Entrenamiento (`trainData`)** y **20% Prueba (`testData`)**.

### Fase 2: `org.apache.spark.ml.Pipeline` de Transformación
Cada modelo supervisado encapsula secuencialmente las siguientes etapas:
```text
[DEPARTAMENTO, TARIFA_CLEAN] ──► StringIndexer (handleInvalid="keep") ──► OneHotEncoder
                                                                               │
[Variables Numéricas] ─────────────────────────────────────────────────────────┼──► VectorAssembler ──► StandardScaler (Z-Score) ──► Estimador ML
```

---

## 4. Explicación Técnica Detallada del Código (`Practica04_ADINELSA.scala`)

La solución está implementada íntegramente en **Scala 2.12.15** sobre **Apache Spark 3.3.2**, siguiendo el paradigma declarativo de la API `org.apache.spark.ml` (basada en `DataFrames`, `Transformers` y `Estimators`). El programa se estructura dentro del objeto singleton `Practica04_ADINELSA` y se divide en **6 etapas funcionales** secuenciales:

### 4.1 Inicialización del Entorno Distribuido y Carga de Datos
El script comienza configurando el punto de entrada `SparkSession` en modo local multi-hilo (`local[*]`), lo que permite aprovechar todos los núcleos físicos y lógicos del procesador para paralelizar tanto las transformaciones de tablas como el entrenamiento de los árboles y pliegues de validación cruzada:

```scala
val spark = SparkSession.builder()
  .appName("CC531_Practica04_ADINELSA")
  .master("local[*]")
  .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
import spark.implicits._

val rawDf = spark.read
  .option("header", "true")
  .option("inferSchema", "true")
  .csv("ConsumoEnergiaADINELSA202303.csv")
```
* **Inferencia automática de esquema (`inferSchema`):** Spark realiza una pasada inicial sobre el CSV para tipar automáticamente las variables numéricas (`Double` para consumos, potencias y montos) y categóricas (`String` para departamentos y tarifas).
* **Control de verbosidad (`setLogLevel("ERROR")`):** Suprime las trazas informativas internas de planificación de tareas (`DAGScheduler`/`TaskSetManager`), permitiendo que la salida estándar (`salidas_ejecucion.txt`) contenga únicamente las métricas y tablas requeridas.

### 4.2 Ingeniería de Limpieza y Construcción del Dataset Base
Antes de instanciar cualquier algoritmo de aprendizaje automático, el `DataFrame` crudo atraviesa una cadena de transformaciones inmutables para asegurar consistencia física y estadística:

```scala
val cleanDf = rawDf
  .na.drop()
  .filter($"MONTO_SOLES" >= 0 && $"CONSUMO_KW" >= 0 && $"POTENCIA_CONTRATADA" > 0)
  .dropDuplicates("UUID")
  .filter($"CONSUMO_KW" <= 1500.0 && $"MONTO_SOLES" <= 5000.0)
  .drop("FECHA_CORTE", "PERIODO_FACTURACION", "UUID", "UBIGEO", "PROVINCIA", "DISTRITO", "LOCALIDAD")
  .withColumn("TARIFA_CLEAN",
    when($"TARIFA".isin("BT5B", "BT8", "BT6"), $"TARIFA").otherwise("OTRAS")
  )
```
* **Orden lógico de depuración:** Primero se eliminan registros con valores nulos (`.na.drop()`) y montos negativos por notas de crédito (`MONTO_SOLES >= 0`). Ejecutar `.dropDuplicates("UUID")` *posteriormente* garantiza que, ante un suministro refacturado en el mismo mes, se conserve el registro válido y no el asiento de anulación.
* **Acotamiento de outliers (`<= 1500 kWh` y `<= S/ 5000`):** Elimina el 0.1% de clientes industriales atípicos que sesgarían la función de pérdida cuadrática (MSE) en los regresores.
* **Agrupación de cardinalidad (`TARIFA_CLEAN`):** Consolida pliegues tarifarios de media tensión con baja frecuencia en `"OTRAS"`, evitando columnas dispersas innecesarias durante la codificación One-Hot.

### 4.3 Etiquetado Supervisado, Partición Train/Test y Caché en Memoria
Para habilitar los modelos de clasificación multiclase, se discretiza la variable continua `CONSUMO_KW` en tres categorías operativas (`0.0`: Bajo, `1.0`: Medio, `2.0`: Alto) y se divide el conjunto de datos de forma reproducible:

```scala
val dfModels = cleanDf.withColumn("label_class",
  when($"CONSUMO_KW" <= 5.0, 0.0)
    .when($"CONSUMO_KW" <= 30.0, 1.0)
    .otherwise(2.0)
)

val Array(trainData, testData) = dfModels.randomSplit(Array(0.8, 0.2), seed = 42L)
trainData.cache()
testData.cache()
```
* **Optimización con `.cache()`:** Dado que los 6 modelos supervisados con validación cruzada (`CrossValidator`) iteran decenas de veces sobre `trainData`, persistir ambos subconjuntos en memoria RAM evita releer y recalcular la limpieza desde disco en cada fold.

### 4.4 Arquitectura del `Pipeline` de Transformación de Características
Para prevenir fuga de datos (*data leakage*) entre entrenamiento y validación, todos los preprocesadores se encapsulan dentro de objetos `org.apache.spark.ml.Pipeline`:

```scala
val depIndexer = new StringIndexer().setInputCol("DEPARTAMENTO").setOutputCol("DEP_IDX").setHandleInvalid("keep")
val tarifaIndexer = new StringIndexer().setInputCol("TARIFA_CLEAN").setOutputCol("TARIFA_IDX").setHandleInvalid("keep")
val ohe = new OneHotEncoder().setInputCols(Array("DEP_IDX", "TARIFA_IDX")).setOutputCols(Array("DEP_OHE", "TARIFA_OHE"))

val assemblerClass = new VectorAssembler()
  .setInputCols(Array("DEP_OHE", "TARIFA_OHE", "POTENCIA_CONTRATADA"))
  .setOutputCol("rawFeaturesClass")

val scalerClass = new StandardScaler()
  .setInputCol("rawFeaturesClass")
  .setOutputCol("features")
  .setWithStd(true)
  .setWithMean(true)
```
1. **`StringIndexer` (`handleInvalid = "keep"`):** Mapea cada categoría textual a un índice numérico ordenado por frecuencia descendente. El parámetro `"keep"` protege el pipeline ante posibles categorías no vistas en particiones de prueba.
2. **`OneHotEncoder`:** Convierte los índices enteros en vectores binarios dispersos (*SparseVectors*), eliminando cualquier relación de orden artificial entre departamentos o tarifas.
3. **`VectorAssembler`:** Concatena los vectores dispersos codificados con las variables numéricas continuas en un único tensor de entrada (`rawFeatures`).
4. **`StandardScaler` (`withMean = true, withStd = true`):** Estandariza cada característica a distribución Z-Score ($\mu = 0, \sigma = 1$), paso indispensable para la convergencia numérica del optimizador L-BFGS en Regresión Logística, Regresión Lineal y distancias euclidianas en K-Means.

### 4.5 Entrenamiento Supervisado con `ParamGridBuilder` y `CrossValidator`
Cada algoritmo supervisado (3 de clasificación y 3 de regresión) se acopla al final de su `Pipeline` respectivo y se somete a una búsqueda sistemática de hiperparámetros (*Grid-Search*) mediante validación cruzada de 2 pliegues:

```scala
val rfClass = new RandomForestClassifier().setLabelCol("label_class").setFeaturesCol("features").setSeed(42L)
val pipeRFClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, rfClass))

val gridRFClass = new ParamGridBuilder()
  .addGrid(rfClass.numTrees, Array(10, 20))
  .addGrid(rfClass.maxDepth, Array(4, 6))
  .build()

val modelRFClass = new CrossValidator()
  .setEstimator(pipeRFClass)
  .setEvaluator(evalF1)
  .setEstimatorParamMaps(gridRFClass)
  .setNumFolds(2)
  .fit(trainData)
```
* **Mecanismo de Evaluación:** `CrossValidator` entrena $N_{\text{combinaciones}} \times 2\text{ folds}$ modelos independientes, selecciona automáticamente el `bestModel` que maximiza `F1-Score` (en clasificación) o minimiza `RMSE` (en regresión) y expone `cvModel.avgMetrics` para auditar el rendimiento promedio de cada combinación de la grilla.
* **Extracción de Curvas de Pérdida (`objectiveHistory`):** En los modelos lineales optimizados mediante descenso de gradiente quasi-Newton (**L-BFGS**), se realiza un *cast* seguro al último *stage* del `PipelineModel` (`LogisticRegressionModel` y `LinearRegressionModel`) para extraer el arreglo histórico de la función de costo iteración por iteración:
```scala
  val bestLinRegStage = modelLinReg.bestModel.asInstanceOf[PipelineModel].stages.last.asInstanceOf[LinearRegressionModel]
  println(bestLinRegStage.summary.objectiveHistory.mkString(", "))
```

### 4.6 Modelado No Supervisado (`K-Means`) e Inferencia Final
En la etapa de agrupamiento, se construye un pipeline dedicado sobre las variables numéricas estandarizadas `(CONSUMO_KW, POTENCIA_CONTRATADA, MONTO_SOLES)` y se evalúa iterativamente el número óptimo de clústeres $K \in \{2, 3, 4, 5\}$:

```scala
for (k <- Array(2, 3, 4, 5)) {
  val kmModel = new KMeans().setK(k).setSeed(42L).setFeaturesCol("features").setMaxIter(25).fit(dataClust)
  val silhouette = clustEval.evaluate(kmModel.transform(dataClust))
  println(f"K = $k | Silhouette: $silhouette%.4f | Perdida WSSSE: ${kmModel.summary.trainingCost}%.2f")
}
```
* **Doble Criterio de Selección:** Combina la métrica interna de cohesión (**WSSSE** — *Within Set Sum of Squared Errors* para el Método del Codo) con el **Coeficiente de Silhouette** (distancia euclidiana intra-cluster vs. inter-cluster), garantizando una segmentación matemáticamente robusta antes de ejecutar las pruebas de inferencia sobre `testData.limit(8)` y cerrar ordenadamente la sesión con `spark.stop()`.

---

## 5. Resultados y Evaluación de Modelos de Machine Learning (Punto 3)

Visualización del proceso desde http://192.168.1.2:4040

![alt text](image.png)

### 5.1 Modelos de Clasificación Multiclase

El objetivo es predecir el segmento de consumo (`label_class`) utilizando únicamente variables contractuales y geográficas (`DEPARTAMENTO`, `TARIFA_CLEAN`, `POTENCIA_CONTRATADA`).

| Modelo Evaluado | Hiperparámetros Explorados (Grid-Search) | Accuracy | Precision (Ponderada) | Recall (Ponderado) | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Decision Tree Classifier** | `maxDepth`: `[3, 6]`, `impurity`: `["gini", "entropy"]` | **0.5563** | **0.6789** | **0.5563** | 0.5225 |
| **Multiclass Logistic Regression** | `regParam`: `[0.01, 0.1]`, `maxIter`: `[25, 50]` | 0.5556 | 0.6397 | 0.5556 | **0.5230** |
| **Random Forest Classifier** | `numTrees`: `[10, 20]`, `maxDepth`: `[4, 6]` | 0.5473 | 0.6761 | 0.5473 | 0.4898 |

#### Interpretación Técnica de Clasificación:
* **Rendimiento Comparativo:** El **Árbol de Decisión (`DecisionTreeClassifier`)** alcanzó la mayor exactitud global (**Accuracy = 55.63%**) y precisión ponderada (**67.89%**), mientras que la **Regresión Logística Multiclase** obtuvo el mejor equilibrio armónico (**F1-Score = 0.5230**).
* **Explicación del Fenómeno Físico:** El techo predictivo cercano al 55.6% responde a la naturaleza contractual de la electrificación rural peruana: más del 75% de los usuarios poseen la misma tarifa (`BT5B`) y potencia mínima contratada (`1.0 kW`), pero su consumo efectivo mensual varía entre `0 kWh` (viviendas rurales deshabitadas temporalmente) y `> 50 kWh` (viviendas con comercio doméstico). Sin variables socioeconómicas internas del hogar, los límites de decisión contractuales alcanzan su frontera óptima en torno al 55.6%.

---

### 5.2 Modelos de Regresión

El objetivo es predecir el monto exacto facturado en soles (`MONTO_SOLES`) incorporando el consumo activo registrado (`CONSUMO_KW`), `POTENCIA_CONTRATADA`, `TARIFA_CLEAN` y `DEPARTAMENTO`.

| Modelo Evaluado | Hiperparámetros Explorados (Grid-Search) | RMSE ($\text{S/}$) | MSE ($\text{S/}^2$) | MAE ($\text{S/}$) | Coeficiente $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linear Regression (L-BFGS)** | `regParam`: `[0.01, 0.1]`, `elasticNetParam`: `[0.0, 0.5]` | **113.5719** | **12,898.5875** | 50.8886 | **0.7016** |
| **Decision Tree Regressor** | `maxDepth`: `[4, 7]` | 114.7049 | 13,157.2043 | **38.0988** | 0.6956 |
| **Random Forest Regressor** | `numTrees`: `[10, 20]`, `maxDepth`: `[4, 6]` | 136.7770 | 18,707.9563 | 42.5764 | 0.5672 |

#### Interpretación Técnica de Regresión:
* **Superioridad de la Regresión Lineal ($R^2 = 0.7016$):** La **Regresión Lineal** logró explicar el **70.16% de la varianza** de la facturación con el menor error cuadrático medio (**RMSE = S/ 113.57**). Este resultado refleja directamente la estructura regulada del pliego tarifario eléctrico: el importe de la factura responde a una combinación lineal entre el cargo fijo mensual, el costo unitario por $\text{kWh}$ consumido y el cargo por potencia.
* **Ventaja del Árbol de Decisión en MAE (`S/ 38.10`):** Aunque su RMSE es ligeramente mayor (`114.70`), el `DecisionTreeRegressor` redujo el error absoluto medio a **S/ 38.10**, capturando eficazmente los escalones no lineales introducidos por los tramos de subsidio cruzado FOSE (0–30 kWh vs. 31–140 kWh). En contraste, el `RandomForestRegressor` con profundidad limitada (`maxDepth=6`) promedia las hojas extremas, subestimando los consumos altos (`R^2 = 0.5672`).

---

### 5.3 Modelo de Agrupamiento No Supervisado (K-Means)

Se aplicó **K-Means** sobre el espacio tridimensional estandarizado `(CONSUMO_KW, POTENCIA_CONTRATADA, MONTO_SOLES)` evaluando $K \in \{2, 3, 4, 5\}$:

| Número de Clusters ($K$) | Coeficiente de Silhouette | Pérdida WSSSE (Inercia Intra-Cluster) | Reducción Relativa WSSSE |
| :---: | :---: | :---: | :---: |
| $K = 2$ | 0.8281 | 140,989.95 | — |
| **$K = 3$ (Óptimo)** | **0.8943** | **69,611.33** | **-50.63%** |
| $K = 4$ | 0.8882 | 49,460.80 | -28.95% |
| $K = 5$ | 0.8523 | 44,679.45 | -9.67% |

#### Caracterización de los 3 Segmentos Descubiertos ($K = 3$):
Con un **Coeficiente de Silhouette de `0.8943`** (indicador de una cohesión interna y separación entre grupos sobresaliente) y un punto de inflexión claro en el Método del Codo, los centroides normalizados identifican tres perfiles operativos en ADINELSA:

1. **Cluster 1 — Suministro Domiciliario Rural Estándar (Segmento Mayoritario):**
   * *Centroide Z-Score:* `[-0.0401, -0.3400, -0.2015]`
   * *Perfil:* Usuarios residenciales (`BT5B`) con potencia contratada mínima (`1–3 kW`), consumo moderado o nulo y facturación baja cubierta parcialmente por subsidios estatales.
2. **Cluster 0 — Suministros de Alta Potencia Contratada / Alumbrado y Servicios:**
   * *Centroide Z-Score:* `[-0.2044, +2.6336, +1.0570]`
   * *Perfil:* Instalaciones con potencia contratada elevada (`+2.63` desviaciones estándar sobre la media, como tarifas `BT8` de `85 kW`) cuya facturación (`+1.06 SD`) está dominada por cargos fijos de capacidad/potencia más que por consumo variable.
3. **Cluster 2 — Grandes Consumidores Comerciales y Productivos:**
   * *Centroide Z-Score:* `[+9.1089, -0.2552, +8.7897]`
   * *Perfil:* Cargas intensivas en energía activa y facturación (`+9.11 SD` y `+8.79 SD`), correspondientes a agroindustrias rurales, antenas de telecomunicaciones y comercios de alto impacto.

---

## 6. Curvas de Pérdida y Convergencia

A partir del historial interno de optimización (`objectiveHistory`) extraído de los modelos entrenados en Spark ML y de la evaluación de inercia de K-Means, se construyeron las curvas de convergencia:

![Curvas de Pérdida y Convergencia - ADINELSA](curvas_perdida_adinelsa.png)

* **Regresión Logística Multiclase (Izquierda):** La función de pérdida de entropía cruzada (*Multinomial Log-Loss*) desciende de `1.05589` en la iteración 0 a `0.90320` en la iteración 3, alcanzando su asíntota mínima en **`0.90174`** a partir de la iteración 14. Esto confirma que el algoritmo L-BFGS convergió de manera monótona y sin oscilaciones.
* **Regresión Lineal (Centro):** La función objetivo (MSE regularizado con ElasticNet) experimenta una caída pronunciada del **67.3%** en las primeras tres iteraciones (de `0.49999` a `0.16344`) y se estabiliza en **`0.15842`** en la iteración 11.
* **K-Means — Método del Codo y Silhouette (Derecha):** Se visualiza el quiebre pronunciado en la curva roja de pérdida WSSSE al pasar de $K=2$ (`140,989.95`) a $K=3$ (`69,611.33`), coincidiendo exactamente con el pico máximo de la curva púrpura de Silhouette (`0.8943`).

---

## 7. Pruebas de Inferencia Post-Entrenamiento

Sobre un subconjunto reservado de prueba (`testData.limit(8)`), se ejecutaron predicciones con los modelos entrenados para verificar su comportamiento extremo a extremo:

### 7.1 Prueba de Clasificación (`Random Forest Classifier`)
| DEPARTAMENTO | TARIFA_CLEAN | POTENCIA_CONTRATADA | CONSUMO_KW | `label_class` (Real) | `prediction` (Modelo) | Resultado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ANCASH | BT5B | 1.0 | 2.00 | `0.0` (Bajo) | `0.0` (Bajo) | ✅ Acierto |
| APURIMAC | BT5B | 1.0 | 0.00 | `0.0` (Bajo) | `0.0` (Bajo) | ✅ Acierto |
| AREQUIPA | BT5B | 1.0 | 0.00 | `0.0` (Bajo) | `0.0` (Bajo) | ✅ Acierto |
| AREQUIPA | BT5B | 1.0 | 2.00 | `0.0` (Bajo) | `0.0` (Bajo) | ✅ Acierto |
| AREQUIPA | BT5B | 3.0 | 33.00 | `2.0` (Alto) | `0.0` (Bajo) | ⚠️ Varianza contractual |
| AREQUIPA | BT5B | 1.0 | 54.00 | `2.0` (Alto) | `0.0` (Bajo) | ⚠️ Varianza contractual |
| AREQUIPA | BT8 | 85.0 | 10.77 | `1.0` (Medio) | `1.0` (Medio) | ✅ Acierto |
| AYACUCHO | BT5B | 1.0 | 0.00 | `0.0` (Bajo) | `0.0` (Bajo) | ✅ Acierto |

### 7.2 Prueba de Regresión y Agrupamiento (`Random Forest Regressor` & `K-Means`)
| DEPARTAMENTO | TARIFA_CLEAN | CONSUMO_KW | POTENCIA_CONTRATADA | `MONTO_SOLES` (Real) | Predicción Regresión ($\text{S/}$) | Cluster Asignado (`K-Means`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ANCASH | BT5B | 2.00 | 1.0 | 0.00 | `9.82` | **Cluster 1** (Rural Estándar) |
| APURIMAC | BT5B | 0.00 | 1.0 | 22.40 | `11.00` | **Cluster 1** (Rural Estándar) |
| AREQUIPA | BT5B | 0.00 | 1.0 | 0.00 | `13.36` | **Cluster 1** (Rural Estándar) |
| AREQUIPA | BT5B | 2.00 | 1.0 | 0.00 | `13.36` | **Cluster 1** (Rural Estándar) |
| AREQUIPA | BT5B | 33.00 | 3.0 | 64.00 | `28.46` | **Cluster 1** (Rural Estándar) |
| AREQUIPA | BT5B | 54.00 | 1.0 | 38.60 | `72.13` | **Cluster 1** (Rural Estándar) |
| AREQUIPA | BT8 | 10.77 | 85.0 | 224.20 | `347.28` | **Cluster 0** (Alta Potencia) |
| AYACUCHO | BT5B | 0.00 | 1.0 | 0.00 | `10.42` | **Cluster 1** (Rural Estándar) |

> **Observación Analítica:** Nótese cómo el modelo **K-Means** discrimina de forma precisa el registro de Arequipa con tarifa `BT8` y potencia contratada de `85.0 kW`, asignándolo automáticamente al **Cluster 0 (Alta Potencia Contratada)**, mientras agrupa los suministros domiciliarios `BT5B` en el **Cluster 1**.

---

## 8. Estructura del Repositorio y Guía de Ejecución

```text
PC4_BigData/
├── ConsumoEnergiaADINELSA202303.csv   # Dataset original (77,196 registros)
├── Practica04_ADINELSA.scala          # Código fuente completo en Scala + Spark ML
├── salidas_ejecucion.txt              # Log completo con métricas, Grid-Search y pruebas
├── curvas_perdida_adinelsa.png        # Gráficas de pérdida (Log-Loss, MSE, WSSSE/Silhouette)
└── README.md                          # Documentación técnica del proyecto
```

![alt text](image-1.png)

### Instrucciones de Reproducción (Windows / Linux)
1. Ubíquese en el directorio raíz del proyecto donde se encuentran el script `.scala` y el archivo `.csv`.
2. Ejecute el pipeline completo mediante `spark-shell` asignando 4 GB de memoria al *driver*:
```bash
   spark-shell --driver-memory 4g -i Practica04_ADINELSA.scala > salidas_ejecucion.txt
```
3. Al finalizar la ejecución, los resultados tabulados, el historial de pérdida y las pruebas de inferencia quedarán almacenados en `salidas_ejecucion.txt`.

Observación: Visualización referencial solo para la documentación

![alt text](image-2.png)
