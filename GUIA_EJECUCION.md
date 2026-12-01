# GUÍA DE EJECUCIÓN — PC4: Análisis del consumo eléctrico ADINELSA con Spark ML

> **Qué es este documento.** Guía de ejecución y análisis del proyecto ADINELSA:
> qué hace cada pieza, por qué lo hace y qué teoría de la carpeta `macro-datos` está
> detrás. Cada tarea trae **su teoría, su código, su comando y su salida** juntos.
>
> **Dataset:** `ConsumoEnergiaADINELSA202303.csv` — consumo eléctrico de los
> clientes de ADINELSA (Empresa de Administración de Infraestructura Eléctrica S.A.),
> publicado en la Plataforma Nacional de Datos Abiertos (PNDA).
> Enlace del dataset y de la presentación: ver [`Enlace.txt`](Enlace.txt).

---

## 0. Pre-requisitos y estado del entorno

El código usa el **mismo stack de clase** (igual que el de `macro-datos`):

| Componente | Versión / ubicación | Para qué se usa aquí |
|---|---|---|
| Apache Spark | 3.3.2 (`C:\spark`) | Motor distribuido; `spark-shell` ejecuta los `.scala` |
| Scala | 2.12.15 | Lenguaje (es el que trae Spark 3.3.2) |
| OpenJDK | 1.8 (`C:\java`) | La JVM sobre la que corre Spark |
| Spark ML (`org.apache.spark.ml`) | incluido en Spark | Pipeline, modelos, evaluación |
| `ConsumoEnergiaADINELSA202303.csv` | junto a los `.scala` | Dataset (NO está en el repo; hay que descargarlo) |

Verificación rápida (cada comando te dice si la pieza está bien instalada):

```powershell
# 1) Spark está en el Path y es la versión correcta
spark-shell --version

# 2) Java
java -version

# 3) Scala (opcional; spark-shell ya trae su propio compilador Scala)
scala -version
```

> **Dónde está la teoría de instalación.** La guía de instalación de Spark/Scala
> de clase está en `macro-datos\semana_9\GUIA_EJECUCION.md` y en
> `macro-datos\semana_9\instalacion spark3.3.2.pdf.md`. Este código **no** necesita
> Hadoop ni XGBoost (a diferencia del de `macro-datos/PC4`): todo es Spark ML puro
> corriendo en local.

---

## 1. Teoría general (no saltar)

Base conceptual que aparece en la carpeta `macro-datos` (`semana_9` y `semana_12`).
Léela antes de las tareas; cada tarea aplica estos conceptos.

### 1.1 Spark, RDD, DataFrame y SparkSession

- **Spark** es un motor de cómputo distribuido en memoria. No es una base de datos:
  es un *framework* que reparte el trabajo entre los núcleos de tu máquina (o de un
  clúster) y tolera fallos.
- **RDD** (`Resilient Distributed Dataset`): la abstracción más básica — una colección
  distribuida de elementos, con **evaluación perezosa** (lazy): las *transformaciones*
  (`map`, `filter`) no ejecutan nada hasta que llega una *acción* (`count`, `collect`).
  Ver `macro-datos\semana_9\09 RDD_v02.pdf.md`.
- **DataFrame**: un RDD con **esquema** (nombres y tipos de columnas), equivalente a
  una tabla relacional. Es lo que usa Spark ML. Ver
  `macro-datos\semana_9\09 SparkSqlDataframees.pdf.md`.
- **SparkSession**: el punto de entrada único. En Spark 2.x+ reemplaza a `SparkContext`
  como "manija" para leer datos y hacer todo. Ver sección "Punto de inicio:
  SparkSession" en el pdf de DataFrames.

### 1.2 `spark.ml`: Transformer, Estimator y Pipeline

De `macro-datos\semana_12\09 SparkMllibBasices.pdf.md`:

- **`Transformer`** — transforma un DataFrame en otro (añade columnas). Ejemplos:
  `StringIndexer`, `OneHotEncoder`, `VectorAssembler`, `StandardScaler` y **un modelo
  ya entrenado** (que añade la columna `prediction`).
- **`Estimator`** — se entrena (`fit`) sobre un DataFrame y **produce un Transformer**
  (el modelo). Ejemplos: `DecisionTreeClassifier`, `LinearRegression`, `KMeans`.
- **`Pipeline`** — una cadena ordenada de Transformers + Estimators. `pipeline.fit(df)`
  recorre las etapas en orden. Es a su vez un Estimator (produce un `PipelineModel`).

```text
[StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler → Estimador ML]
                          Pipeline (Estimator)
```

> **Por qué importa.** Encapsular todo en un `Pipeline` evita la **fuga de datos**
> (*data leakage*): cada etapa se ajusta (`fit`) **solo sobre el conjunto de
> entrenamiento** y luego se aplica (`transform`) igual sobre entrenamiento y prueba.

### 1.3 Los 4 transformers de features que usa este código

| Transformer | Qué hace | Teoría detrás |
|---|---|---|
| `StringIndexer` | Mapea una categoría de texto (`"AREQUIPA"`, `"BT5B"`) a un **índice numérico**, asignado **por frecuencia** (la más frecuente = `0.0`). `handleInvalid="keep"` guarda categorías no vistas. | Necesario porque los algoritmos ML trabajan con números, no texto. |
| `OneHotEncoder` | Convierte el índice en un **vector binario disperso** (one-hot): la categoría `k` se vuelve un vector con un `1` en la posición `k` y `0` en el resto. | Evita que el algoritmo crea que `TARIFA=2` es "el doble" de `TARIFA=1` (relación de orden falsa). |
| `VectorAssembler` | **Concatena** varias columnas en una sola columna vector `features`. | Spark ML exige que las características estén en **una sola columna** tipo `Vector`. |
| `StandardScaler` | Estandariza cada característica a **z-score**: `x' = (x − μ) / σ` (media 0, desviación 1). | Imprescindible para algoritmos **sensibles a la escala** (regresión logística, regresión lineal con regularización, K-Means). |

### 1.4 Grid Search + Cross Validation

De `semana_12\09 SparkMllibBasices.pdf.md` (secciones "Grid Search" y "Cross
Validation"):

- **`ParamGridBuilder`** — enumera **todas las combinaciones** (producto cartesiano)
  de los hiperparámetros. Ej.: `maxDepth ∈ {3,6} × impurity ∈ {gini,entropy}` = 4 combinaciones.
- **`CrossValidator`** — para cada combinación, parte el entrenamiento en **K pliegues
  (folds)**, entrena K veces y **promedia la métrica**. Al final elige el `bestModel`
  con mejor métrica promedio. Aquí usa **2 folds** (`setNumFolds(2)`).

> En `macro-datos/PC4` se usó `TrainValidationSplit` (más rápido: una sola partición
> de validación, sin K pliegues). Aquí se usa `CrossValidator`, que es **más robusto
> pero más lento** (entrena `#combinaciones × folds` modelos).

### 1.5 Aprendizaje supervisado vs no supervisado

De `semana_12\09 SparkMllibBasices.pdf.md` (sección "Machine Learning Casos de uso"):

- **Clasificación** — predecir una **categoría discreta** (aquí: nivel de consumo
  Bajo/Medio/Alto). Métricas: Accuracy, Precision, Recall, F1.
- **Regresión** — predecir un **número continuo** (aquí: `MONTO_SOLES`). Métricas:
  RMSE, MSE, MAE, R².
- **Agrupamiento (clustering)** — **no supervisado**: descubrir grupos **sin etiquetas**
  (aquí: K-Means sobre consumo/potencia/monto). Métricas: Silhouette y WSSSE.

### 1.6 Teoría del dominio: ¿qué miden los datos?

El dataset registra la facturación eléctrica de suministros rurales. Conceptos clave
para interpretar por qué los modelos se comportan como lo hacen:

- **Tarifa** (`BT5B` residencial, `BT8` fotovoltaica domiciliaria, `BT6` alumbrado
  público, etc.) es un **pliego tarifario regulado por OSINERGMIN**.
- **FOSE** (Fondo de Compensación Social Eléctrica): subsidio cruzado que abarata la
  electricidad a los usuarios de bajo consumo → por eso la mayoría de registros tienen
  tarifa `BT5B` y potencia mínima (`1.0 kW`), pero su **consumo real** varía mucho.
- El monto (`MONTO_SOLES`) ≈ **combinación lineal** de cargo fijo + cargo por kWh
  consumido + cargo por potencia. Esto explica que la **Regresión Lineal** funcione bien.

---

## 2. Arquitectura general del código

```text
CSV (77 196 filas)
   │  spark.read.csv(header + inferSchema)
   ▼
LIMPIEZA (na.drop → filtros de negativos → dropDuplicates(UUID) → recorte de outliers
   │        → drop de columnas inútiles → TARIFA_CLEAN)                     → 76 808 filas
   ▼
ETIQUETA + SPLIT (label_class = discretizar CONSUMO_KW; randomSplit 80/20, seed 42, cache)
   │
   ├──► TAREA 2 · CLASIFICACIÓN  (StringIndexer + OneHotEncoder + Assembler + StandardScaler)
   │        ├── DecisionTreeClassifier   (+ GridSearch × CrossValidator 2 folds)
   │        ├── RandomForestClassifier   (+ GridSearch)
   │        └── LogisticRegression       (+ GridSearch)   → objectiveHistory
   │
   ├──► TAREA 3 · REGRESIÓN  (mismas features + CONSUMO_KW → target MONTO_SOLES)
   │        ├── DecisionTreeRegressor    (+ GridSearch)
   │        ├── LinearRegression         (+ GridSearch)   → objectiveHistory
   │        └── RandomForestRegressor    (+ GridSearch)
   │
   └──► TAREA 4 · K-MEANS (features estandarizadas: CONSUMO_KW, POTENCIA_CONTRATADA, MONTO_SOLES)
            for K in {2,3,4,5}:  silhouette + WSSSE  → elige mejor K
```

El análisis está **repartido en 4 scripts** autocontenidos, uno por tarea:

| # | Tarea | Script | Comando (`.\spark.ps1`) |
|---|---|---|---|
| 1 | Preparación de datos | `01_preparacion_datos.scala` | `preparacion` |
| 2 | Clasificación | `02_clasificacion.scala` | `clasificacion` |
| 3 | Regresión | `03_regresion.scala` | `regresion` |
| 4 | Agrupamiento K-Means | `04_kmeans.scala` | `kmeans` |

> **Diferencia estructural con `macro-datos/PC4`.** Allí el análisis es un **script**
> único. Aquí el código está **repartido en 4 scripts** autocontenidos, cada uno
> ejecutable por separado con `spark-shell -i`. Además hay una versión monolítica
> (`Practica04_ADINELSA.scala`, como `object + main`) que corre todo de una vez.

> **Atajo con recetas (`spark.ps1`):** cada tarea se corre con `.\spark.ps1 <tarea>`.
> Las tareas son `preparacion`, `clasificacion`, `regresion` y `kmeans`
> (y `.\spark.ps1 help` lista todas). Hace exactamente lo mismo que el
> `spark-shell -i <script>.scala` equivalente y guarda la salida en su `.txt`.

> **SIEMPRE al comenzar:** PowerShell **como administrador**, ubicado en la carpeta
> `C:\Users\USUARIO\OneDrive\Desktop\PC4_Macrodatos`, con el CSV descargado ahí.

### 2.0 Descargar el dataset (una sola vez)

El repo no incluye el CSV (pesa ~8.5 MB). Descárgalo de la PNDA:

- Página del dataset (ver también [`Enlace.txt`](Enlace.txt)):
  `https://www.datosabiertos.gob.pe/dataset/consumo-de-energía-eléctrica-de-los-clientes-de-adinelsa-empresa-de-administración-en-0`
- Guarda el archivo como `ConsumoEnergiaADINELSA202303.csv` **en la misma carpeta**
  que los `.scala` (el código lo lee con ruta **relativa**).

```powershell
cd C:\Users\USUARIO\OneDrive\Desktop\PC4_Macrodatos
dir ConsumoEnergiaADINELSA202303.csv   # debe existir aquí
```

---

## 3. Tarea 1 — Preparación de datos

### 3.1 Teoría: qué se hace y por qué

Antes de entrenar cualquier modelo, el `DataFrame` crudo atraviesa una cadena de
transformaciones **inmutables** (cada una devuelve un DataFrame nuevo):

| Paso | Operación | Motivo |
|---|---|---|
| 1 | `.na.drop()` | Elimina filas con **nulos**. (Hay 0 nulos; se deja por higiene.) |
| 2 | `.filter(montos ≥ 0, consumo ≥ 0, potencia > 0)` | Descarta **12 registros** con `MONTO_SOLES < 0` (notas de crédito / refacturaciones). |
| 3 | `.dropDuplicates("UUID")` | **Deduplicación por clave de negocio**: un solo registro por suministro. Hay **304** `UUID` repetidos. Va **después** del filtro de negativos para conservar el registro válido. |
| 4 | `.filter(CONSUMO_KW≤1500 && MONTO≤5000)` | Recorta el **0.1% de outliers** (industriales de hasta `78 276 kWh` / `S/ 220 444`) que disparan el MSE de la regresión. |
| 5 | `.drop(...)` | Descarta columnas constantes/redundantes/alta cardinalidad (`FECHA_CORTE`, `UUID`, `PROVINCIA`, `DISTRITO`, etc.). |
| 6 | `.withColumn("TARIFA_CLEAN", ...)` | **Reduce cardinalidad**: deja explícitas `BT5B/BT8/BT6` y agrupa el resto en `"OTRAS"`. |

Luego se crea la **etiqueta de clasificación** discretizando `CONSUMO_KW`:

| `label_class` | Rango | Significado |
|---|---|---|
| `0.0` | `≤ 5 kWh` | Bajo |
| `1.0` | `6 – 30 kWh` | Medio |
| `2.0` | `> 30 kWh` | Alto |

> Los umbrales `5` y `30` son una **decisión de diseño** (razonable para electrificación
> rural; podrían ser cuartiles u otros cortes).

Por último, partición **80/20 reproducible** con `randomSplit(..., seed = 42L)` y
`.cache()` (persiste en RAM, porque `CrossValidator` itera muchas veces sobre el train).

### 3.2 Código (`01_preparacion_datos.scala`)

```scala
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._

val spark = SparkSession.builder()
  .appName("CC531_PC4_01_preparacion")
  .master("local[*]")
  .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
import spark.implicits._

// 1. Lectura del CSV (header + inferencia de tipos)
val rawDf = spark.read
  .option("header", "true")
  .option("inferSchema", "true")
  .csv("ConsumoEnergiaADINELSA202303.csv")

// 2. Limpieza determinística
val cleanDf = rawDf
  .na.drop()
  .filter($"MONTO_SOLES" >= 0 && $"CONSUMO_KW" >= 0 && $"POTENCIA_CONTRATADA" > 0)
  .dropDuplicates("UUID")
  .filter($"CONSUMO_KW" <= 1500.0 && $"MONTO_SOLES" <= 5000.0)
  .drop("FECHA_CORTE", "PERIODO_FACTURACION", "UUID", "UBIGEO", "PROVINCIA", "DISTRITO", "LOCALIDAD")
  .withColumn("TARIFA_CLEAN",
    when($"TARIFA".isin("BT5B", "BT8", "BT6"), $"TARIFA").otherwise("OTRAS")
  )

println(s"Registros iniciales: ${rawDf.count()}")
println(s"Registros despues de limpieza: ${cleanDf.count()}")

spark.stop()
System.exit(0)
```

- `object`/`main` no hace falta aquí: es un script de `spark-shell -i` (código suelto).
- `setLogLevel("ERROR")` silencia los logs para que en consola solo salgan los `println`.
- `count()` es una **acción**: aquí Spark ejecuta de verdad el plan de lectura/limpieza.

### 3.3 Comando

```powershell
cd C:\Users\USUARIO\OneDrive\Desktop\PC4_Macrodatos
spark-shell --driver-memory 4g -i 01_preparacion_datos.scala > salida_01_preparacion.txt
```

> Equivalente con receta: `.\spark.ps1 preparacion`

### 3.4 Salida

```text
Registros iniciales: 77196
Registros despues de limpieza: 76808
```

> **Balance:** `77 196 → 76 808` = se eliminaron **388 registros anómalos (0.50%)**.

---

## 4. Tarea 2 — Clasificación (Decision Tree, Random Forest, Regresión Logística)

### 4.1 Teoría: qué se hace y por qué

Se predice el **nivel de consumo** (`label_class`) usando **solo** variables
contractuales y geográficas (`DEPARTAMENTO`, `TARIFA_CLEAN`, `POTENCIA_CONTRATADA`),
sin mirar `CONSUMO_KW` (no "hacer trampa").

**Pipeline de features:**

```text
[DEPARTAMENTO, TARIFA_CLEAN] ─► StringIndexer ─► OneHotEncoder
                                                          └─► VectorAssembler ─► StandardScaler ─► modelo
[POTENCIA_CONTRATADA] ────────────────────────────────────┘
```

**Los 3 modelos (Estimators) y su grilla de Grid Search:**

| Modelo | Grilla | Qué es (teoría) |
|---|---|---|
| `DecisionTreeClassifier` | `maxDepth ∈ {3,6}`, `impurity ∈ {gini, entropy}` | Árbol que parte los datos recursivamente por umbrales maximizando pureza. Interpretable pero propenso a sobreajustar. |
| `RandomForestClassifier` | `numTrees ∈ {10,20}`, `maxDepth ∈ {4,6}` | Ensamble (bagging) de muchos árboles con submuestras de datos y features; vota la clase mayoritaria. Robusto. |
| `LogisticRegression` (`multinomial`) | `regParam ∈ {0.01,0.1}`, `maxIter ∈ {25,50}` | Modelo lineal + softmax; minimiza entropía cruzada con regularización L2 vía L-BFGS. Sensible a escala. |

Cada uno se entrena con `CrossValidator` (2 folds) que elige el mejor `bestModel`
según **F1**. Luego se evalúa sobre `testData` con `MulticlassClassificationEvaluator`
(accuracy, weightedPrecision, weightedRecall, f1).

### 4.2 Código (`02_clasificacion.scala`)

```scala
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.feature.{StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, RandomForestClassifier, LogisticRegression, LogisticRegressionModel}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.tuning.{ParamGridBuilder, CrossValidator, CrossValidatorModel}

val spark = SparkSession.builder().appName("CC531_PC4_02_clasificacion").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
import spark.implicits._

// --- Preparación (idéntica a la tarea 1) ---
val rawDf = spark.read.option("header", "true").option("inferSchema", "true").csv("ConsumoEnergiaADINELSA202303.csv")
val cleanDf = rawDf
  .na.drop()
  .filter($"MONTO_SOLES" >= 0 && $"CONSUMO_KW" >= 0 && $"POTENCIA_CONTRATADA" > 0)
  .dropDuplicates("UUID")
  .filter($"CONSUMO_KW" <= 1500.0 && $"MONTO_SOLES" <= 5000.0)
  .drop("FECHA_CORTE", "PERIODO_FACTURACION", "UUID", "UBIGEO", "PROVINCIA", "DISTRITO", "LOCALIDAD")
  .withColumn("TARIFA_CLEAN", when($"TARIFA".isin("BT5B", "BT8", "BT6"), $"TARIFA").otherwise("OTRAS"))

val dfModels = cleanDf.withColumn("label_class",
  when($"CONSUMO_KW" <= 5.0, 0.0)
    .when($"CONSUMO_KW" <= 30.0, 1.0)
    .otherwise(2.0))

val Array(trainData, testData) = dfModels.randomSplit(Array(0.8, 0.2), seed = 42L)
trainData.cache()
testData.cache()

// --- Pipeline de features (clasificación) ---
val depIndexer = new StringIndexer().setInputCol("DEPARTAMENTO").setOutputCol("DEP_IDX").setHandleInvalid("keep")
val tarifaIndexer = new StringIndexer().setInputCol("TARIFA_CLEAN").setOutputCol("TARIFA_IDX").setHandleInvalid("keep")
val ohe = new OneHotEncoder().setInputCols(Array("DEP_IDX", "TARIFA_IDX")).setOutputCols(Array("DEP_OHE", "TARIFA_OHE"))
val assemblerClass = new VectorAssembler().setInputCols(Array("DEP_OHE", "TARIFA_OHE", "POTENCIA_CONTRATADA")).setOutputCol("rawFeaturesClass")
val scalerClass = new StandardScaler().setInputCol("rawFeaturesClass").setOutputCol("features").setWithStd(true).setWithMean(true)

val evalAcc  = new MulticlassClassificationEvaluator().setLabelCol("label_class").setMetricName("accuracy")
val evalPrec = new MulticlassClassificationEvaluator().setLabelCol("label_class").setMetricName("weightedPrecision")
val evalRec  = new MulticlassClassificationEvaluator().setLabelCol("label_class").setMetricName("weightedRecall")
val evalF1   = new MulticlassClassificationEvaluator().setLabelCol("label_class").setMetricName("f1")

def evaluarClasificacion(nombre: String, cvModel: CrossValidatorModel): Unit = {
  val preds = cvModel.transform(testData)
  println(f"$nombre%-28s | Accuracy: ${evalAcc.evaluate(preds)}%.4f | Precision: ${evalPrec.evaluate(preds)}%.4f | Recall: ${evalRec.evaluate(preds)}%.4f | F1-Score: ${evalF1.evaluate(preds)}%.4f")
  println(s"  -> GridSearch (F1): ${cvModel.avgMetrics.map(m => f"$m%.4f").mkString(", ")}")
}

println("==================== MODELOS DE CLASIFICACION ====================")

// Decision Tree
val dtClass = new DecisionTreeClassifier().setLabelCol("label_class").setFeaturesCol("features")
val pipeDTClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, dtClass))
val gridDTClass = new ParamGridBuilder().addGrid(dtClass.maxDepth, Array(3, 6)).addGrid(dtClass.impurity, Array("gini", "entropy")).build()
val modelDTClass = new CrossValidator().setEstimator(pipeDTClass).setEvaluator(evalF1).setEstimatorParamMaps(gridDTClass).setNumFolds(2).fit(trainData)
evaluarClasificacion("Decision Tree Classifier", modelDTClass)

// Random Forest
val rfClass = new RandomForestClassifier().setLabelCol("label_class").setFeaturesCol("features").setSeed(42L)
val pipeRFClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, rfClass))
val gridRFClass = new ParamGridBuilder().addGrid(rfClass.numTrees, Array(10, 20)).addGrid(rfClass.maxDepth, Array(4, 6)).build()
val modelRFClass = new CrossValidator().setEstimator(pipeRFClass).setEvaluator(evalF1).setEstimatorParamMaps(gridRFClass).setNumFolds(2).fit(trainData)
evaluarClasificacion("Random Forest Classifier", modelRFClass)

// Regresión Logística multiclase
val lrClass = new LogisticRegression().setLabelCol("label_class").setFeaturesCol("features").setFamily("multinomial")
val pipeLRClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, lrClass))
val gridLRClass = new ParamGridBuilder().addGrid(lrClass.regParam, Array(0.01, 0.1)).addGrid(lrClass.maxIter, Array(25, 50)).build()
val modelLRClass = new CrossValidator().setEstimator(pipeLRClass).setEvaluator(evalF1).setEstimatorParamMaps(gridLRClass).setNumFolds(2).fit(trainData)
evaluarClasificacion("Multiclass Logistic Reg.", modelLRClass)

// Curva de pérdida de la Regresión Logística
val bestLRClassStage = modelLRClass.bestModel.asInstanceOf[PipelineModel].stages.last.asInstanceOf[LogisticRegressionModel]
println(s"  -> ObjectiveHistory LR Multiclase: ${bestLRClassStage.summary.objectiveHistory.map(v => f"$v%.5f").mkString(", ")}")

// Ejemplos de prueba (clasificación)
println("\n--- Prueba Clasificacion (Random Forest) ---")
modelRFClass.transform(testData.limit(8)).select("DEPARTAMENTO", "TARIFA_CLEAN", "POTENCIA_CONTRATADA", "CONSUMO_KW", "label_class", "prediction").show(false)

spark.stop()
System.exit(0)
```

### 4.3 Comando

```powershell
spark-shell --driver-memory 4g -i 02_clasificacion.scala > salida_02_clasificacion.txt
```

> Equivalente con receta: `.\spark.ps1 clasificacion`

### 4.4 Salida

```text
==================== MODELOS DE CLASIFICACION ====================
Decision Tree Classifier     | Accuracy: 0,5563 | Precision: 0,6789 | Recall: 0,5563 | F1-Score: 0,5225
  -> GridSearch (F1): 0,5100, 0,5100, 0,5232, 0,5232
Random Forest Classifier     | Accuracy: 0,5473 | Precision: 0,6761 | Recall: 0,5473 | F1-Score: 0,4898
  -> GridSearch (F1): 0,4777, 0,4664, 0,4807, 0,4793
Multiclass Logistic Reg.     | Accuracy: 0,5556 | Precision: 0,6397 | Recall: 0,5556 | F1-Score: 0,5230
  -> GridSearch (F1): 0,5234, 0,5234, 0,4983, 0,4983
  -> ObjectiveHistory LR Multiclase: 1,05589, 0,93415, 0,91098, 0,90320, 0,90267, 0,90210, 0,90189, 0,90185, 0,90180, 0,90179, 0,90177, 0,90176, 0,90175, 0,90175, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174, 0,90174

--- Prueba Clasificacion (Random Forest) ---
+------------+------------+-------------------+----------+-----------+----------+
|DEPARTAMENTO|TARIFA_CLEAN|POTENCIA_CONTRATADA|CONSUMO_KW|label_class|prediction|
+------------+------------+-------------------+----------+-----------+----------+
|ANCASH      |BT5B        |1.0                |2.0       |0.0        |0.0       |
|APURIMAC    |BT5B        |1.0                |0.0       |0.0        |0.0       |
|AREQUIPA    |BT5B        |1.0                |0.0       |0.0        |0.0       |
|AREQUIPA    |BT5B        |1.0                |2.0       |0.0        |0.0       |
|AREQUIPA    |BT5B        |3.0                |33.0      |2.0        |0.0       |
|AREQUIPA    |BT5B        |1.0                |54.0      |2.0        |0.0       |
|AREQUIPA    |BT8         |85.0               |10.77     |1.0        |1.0       |
|AYACUCHO    |BT5B        |1.0                |0.0       |0.0        |0.0       |
+------------+------------+-------------------+----------+-----------+----------+
```

### 4.5 Interpretación de resultados

| Modelo | Accuracy | Precision (pond.) | Recall (pond.) | F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 0.5563 | 0.6789 | 0.5563 | 0.5225 |
| Random Forest | 0.5473 | 0.6761 | 0.5473 | 0.4898 |
| Regresión Logística multiclase | 0.5556 | 0.6397 | 0.5556 | **0.5230** |

- **Accuracy** = fracción de aciertos. **Precision** = de lo predicho como clase X,
  cuánto era X. **Recall** = de lo que era X, cuánto detectó. **F1** = media armónica
  de ambas. "Ponderadas" = promediadas pesando por el tamaño de cada clase.
- **¿Por qué el techo es ~55%?** Más del 75% de los suministros comparten `BT5B` +
  `1.0 kW`, pero su consumo varía entre `0` (vivienda vacía) y `>50 kWh` (comercio).
  Sin variables socioeconómicas, la frontera óptima se estanca ~55%. **No es un bug,
  es un límite de la información.**
- En los ejemplos, el RF predice `0.0` (Bajo) casi siempre (clase mayoritaria), incluso
  para `AREQUIPA, BT5B, 3.0 kW, 33 kWh` (real `2.0` Alto).

---

## 5. Tarea 3 — Regresión (Decision Tree, Lineal, Random Forest)

### 5.1 Teoría: regresión, los 3 modelos y cómo Spark los entrena

**¿Qué es regresión?** Es un tipo de **aprendizaje supervisado** cuya salida es un
**número continuo**, no una categoría. Mientras la clasificación (Tarea 2) devuelve una
etiqueta ("Bajo/Medio/Alto"), la regresión devuelve un valor en una escala numérica:
cuántos soles, cuántos kWh, etc. Formalmente, el modelo aprende una función `f` que,
dado un vector de entrada `x`, produce una estimación `ŷ = f(x)` lo más cercana posible
al valor real `y`.

**La regresión EN ESTE contexto (ADINELSA).** El objetivo es predecir el **monto
facturado** `MONTO_SOLES` de cada suministro, a partir de:

- `CONSUMO_KW` — energía activa (kWh),
- `POTENCIA_CONTRATADA` — capacidad máxima (kW),
- `DEPARTAMENTO` y `TARIFA_CLEAN` — variables categóricas (pasan por one-hot).

Es regresión **multivariada** (una salida continua a partir de varias entradas). La
intuición de negocio: la factura eléctrica es aproximadamente
`cargo fijo + tarifa × kWh + cargo por potencia`, es decir, **casi lineal**. Por eso la
Regresión Lineal rinde bien (R² ≈ 0.70).

**a) Regresión Lineal (`LinearRegression`, `solver="l-bfgs"`)**

Asume que la salida es una **combinación lineal** de las entradas:

```text
ŷ = w0 + w1·x1 + w2·x2 + … + wn·xn
```

Entrenar = encontrar los **pesos** `w` que minimizan la **suma de errores al cuadrado
(MSE)** entre `ŷ` y el valor real `y`. Spark lo resuelve con **L-BFGS**
(Limited-memory Broyden–Fletcher–Goldfarb–Shanno), un optimizador **quasi-Newton**:
en lugar de dar miles de pasos pequeños como el descenso de gradiente clásico, usa una
aproximación de la **curvatura** (Hessiana) para dar pasos grandes y converger en pocas
iteraciones. Por eso en la salida el `objectiveHistory` se aplana en ~11 iteraciones.

Hiperparámetros que explora la grilla:

- `regParam` → fuerza de la **regularización L2 (Ridge)**: penaliza pesos grandes para
  evitar sobreajuste. `0.0` = sin penalización; `0.01` y `0.1` son valores suaves.
- `elasticNetParam` → mezcla **L1 (Lasso)** y **L2 (Ridge)**. `0.0` = L2 puro,
  `1.0` = L1 puro, `0.5` = Elastic Net. El L1 tiende a poner pesos en 0 (selecciona
  variables).

**b) Árbol de Decisión para regresión (`DecisionTreeRegressor`)**

Un árbol **no es lineal**: divide el espacio de features en regiones mediante
**preguntas binarias sobre umbrales**, por ejemplo *"¿CONSUMO_KW ≤ 30?"*, *"¿TARIFA =
BT8?"*. Cada pregunta abre dos ramas; al final de cada camino hay una **hoja** que
devuelve la **media de `MONTO_SOLES`** de los ejemplos que cayeron ahí.

- `maxDepth` limita cuántas preguntas encadenadas se permiten (aquí se prueba `4` y `7`).
  Muy profundo → memoriza ruido (sobreajuste); muy poco profundo → no captura estructura.
- En cada nodo, el árbol elige el corte que **más reduce la varianza** de la salida
  (en regresión; en clasificación reduce la impureza gini/entropía).
- Ventaja aquí: captura **escalones no lineales**, como los tramos del subsidio FOSE
  (0–30 vs 31–140 kWh), que la línea recta no puede modelar. Por eso gana en **MAE**
  (38.10 S/, el menor error absoluto).

**c) Random Forest para regresión (`RandomForestRegressor`)**

Es un **ensamble (bagging)** de árboles: entrena `numTrees` árboles (10 o 20), cada uno
sobre una **submuestra aleatoria** de filas **y** de columnas. La predicción final es el
**promedio** de todos los árboles. Promediar muchos árboles ruidosos reduce la
**varianza** y el sobreajuste. Su debilidad aquí: al promediar, **suaviza** los valores
extremos y subestima las facturas altas → su R² es el más bajo (0.5672).

**d) ¿Cómo ejecuta Spark la regresión por dentro?** (los mecanismos)

1. **DataFrame particionado.** Las ~76 800 filas viven **repartidas en particiones** en
   memoria. En la salida ves `(N + 8) / 200`: son las **200 particiones**
   (`spark.sql.shuffle.partitions` por defecto) que se procesan **en paralelo** en los
   núcleos de tu CPU.
2. **Pipeline → un solo vector.** `StringIndexer` (texto→índice) → `OneHotEncoder`
   (índice→vector binario) → `VectorAssembler` (concatena + `CONSUMO_KW` +
   `POTENCIA_CONTRATADA`) → `StandardScaler` (z-score). Solo al final el algoritmo ve
   una columna `features` numérica.
3. **CrossValidator (2 folds).** Para cada combinación de la grilla divide `trainData`
   en 2 mitades, entrena en una, valida en la otra y promedia el RMSE. Es la "búsqueda
   de hiperparámetros": **varios modelos se entrenan en paralelo** sobre las mismas
   particiones (por eso ves cientos de *stages*).
4. **Gradiente distribuido.** En L-BFGS, Spark calcula el **gradiente** (derivadas de la
   pérdida respecto a cada peso) **sumando los aportes parciales de cada partición**
   (una agregación distribuida tipo `reduce`). El driver junta esos parciales y actualiza
   los pesos `w`.
5. **`objectiveHistory`.** Cada actualización de pesos registra el valor de la función
   objetivo (MSE + regularización). Esa secuencia es la **curva de pérdida** (ver §7).

**e) Métricas de regresión** (con `y` = real, `ŷ` = predicción, `n` = ejemplos):

- **MSE** = `(1/n)·Σ(y − ŷ)²` — promedio de errores al cuadrado (penaliza mucho los
  errores grandes). Unidad: S/².
- **RMSE** = `√MSE` — devuelve el error a las unidades originales (soles). Es el "error
  típico" del modelo.
- **MAE** = `(1/n)·Σ|y − ŷ|` — promedio de errores absolutos; no exagera los outliers.
- **R²** = `1 − Σ(y−ŷ)² / Σ(y−ȳ)²` — proporción de la varianza de `y` que el modelo
  explica. `1.0` = perfecto; `0.0` = igual que predecir siempre la media; negativo =
  peor que la media.

### 5.2 Código (`03_regresion.scala`)

```scala
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.feature.{StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler}
import org.apache.spark.ml.regression.{DecisionTreeRegressor, LinearRegression, LinearRegressionModel, RandomForestRegressor}
import org.apache.spark.ml.evaluation.RegressionEvaluator
import org.apache.spark.ml.tuning.{ParamGridBuilder, CrossValidator, CrossValidatorModel}

val spark = SparkSession.builder().appName("CC531_PC4_03_regresion").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
import spark.implicits._

// --- Preparación (idéntica a la tarea 1) ---
val rawDf = spark.read.option("header", "true").option("inferSchema", "true").csv("ConsumoEnergiaADINELSA202303.csv")
val cleanDf = rawDf
  .na.drop()
  .filter($"MONTO_SOLES" >= 0 && $"CONSUMO_KW" >= 0 && $"POTENCIA_CONTRATADA" > 0)
  .dropDuplicates("UUID")
  .filter($"CONSUMO_KW" <= 1500.0 && $"MONTO_SOLES" <= 5000.0)
  .drop("FECHA_CORTE", "PERIODO_FACTURACION", "UUID", "UBIGEO", "PROVINCIA", "DISTRITO", "LOCALIDAD")
  .withColumn("TARIFA_CLEAN", when($"TARIFA".isin("BT5B", "BT8", "BT6"), $"TARIFA").otherwise("OTRAS"))

val Array(trainData, testData) = cleanDf.randomSplit(Array(0.8, 0.2), seed = 42L)
trainData.cache()
testData.cache()

// --- Pipeline de features (regresión, incluye CONSUMO_KW) ---
val depIndexer = new StringIndexer().setInputCol("DEPARTAMENTO").setOutputCol("DEP_IDX").setHandleInvalid("keep")
val tarifaIndexer = new StringIndexer().setInputCol("TARIFA_CLEAN").setOutputCol("TARIFA_IDX").setHandleInvalid("keep")
val ohe = new OneHotEncoder().setInputCols(Array("DEP_IDX", "TARIFA_IDX")).setOutputCols(Array("DEP_OHE", "TARIFA_OHE"))
val assemblerReg = new VectorAssembler().setInputCols(Array("DEP_OHE", "TARIFA_OHE", "CONSUMO_KW", "POTENCIA_CONTRATADA")).setOutputCol("rawFeaturesReg")
val scalerReg = new StandardScaler().setInputCol("rawFeaturesReg").setOutputCol("features").setWithStd(true).setWithMean(true)

val evalRMSE = new RegressionEvaluator().setLabelCol("MONTO_SOLES").setMetricName("rmse")
val evalMSE  = new RegressionEvaluator().setLabelCol("MONTO_SOLES").setMetricName("mse")
val evalMAE  = new RegressionEvaluator().setLabelCol("MONTO_SOLES").setMetricName("mae")
val evalR2   = new RegressionEvaluator().setLabelCol("MONTO_SOLES").setMetricName("r2")

def evaluarRegresion(nombre: String, cvModel: CrossValidatorModel): Unit = {
  val preds = cvModel.transform(testData)
  println(f"$nombre%-28s | RMSE: ${evalRMSE.evaluate(preds)}%.4f | MSE: ${evalMSE.evaluate(preds)}%.4f | MAE: ${evalMAE.evaluate(preds)}%.4f | R2: ${evalR2.evaluate(preds)}%.4f")
  println(s"  -> GridSearch (RMSE): ${cvModel.avgMetrics.map(m => f"$m%.4f").mkString(", ")}")
}

println("==================== MODELOS DE REGRESION ====================")

// Decision Tree Regressor
val dtReg = new DecisionTreeRegressor().setLabelCol("MONTO_SOLES").setFeaturesCol("features")
val pipeDTReg = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerReg, scalerReg, dtReg))
val gridDTReg = new ParamGridBuilder().addGrid(dtReg.maxDepth, Array(4, 7)).build()
val modelDTReg = new CrossValidator().setEstimator(pipeDTReg).setEvaluator(evalRMSE).setEstimatorParamMaps(gridDTReg).setNumFolds(2).fit(trainData)
evaluarRegresion("Decision Tree Regressor", modelDTReg)

// Linear Regression
val linReg = new LinearRegression().setLabelCol("MONTO_SOLES").setFeaturesCol("features").setSolver("l-bfgs")
val pipeLinReg = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerReg, scalerReg, linReg))
val gridLinReg = new ParamGridBuilder().addGrid(linReg.regParam, Array(0.01, 0.1)).addGrid(linReg.elasticNetParam, Array(0.0, 0.5)).build()
val modelLinReg = new CrossValidator().setEstimator(pipeLinReg).setEvaluator(evalRMSE).setEstimatorParamMaps(gridLinReg).setNumFolds(2).fit(trainData)
evaluarRegresion("Linear Regression", modelLinReg)

// Curva de pérdida de la Regresión Lineal
val bestLinRegStage = modelLinReg.bestModel.asInstanceOf[PipelineModel].stages.last.asInstanceOf[LinearRegressionModel]
println(s"  -> ObjectiveHistory Linear Reg.: ${bestLinRegStage.summary.objectiveHistory.map(v => f"$v%.5f").mkString(", ")}")

// Random Forest Regressor
val rfReg = new RandomForestRegressor().setLabelCol("MONTO_SOLES").setFeaturesCol("features").setSeed(42L)
val pipeRFReg = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerReg, scalerReg, rfReg))
val gridRFReg = new ParamGridBuilder().addGrid(rfReg.numTrees, Array(10, 20)).addGrid(rfReg.maxDepth, Array(4, 6)).build()
val modelRFReg = new CrossValidator().setEstimator(pipeRFReg).setEvaluator(evalRMSE).setEstimatorParamMaps(gridRFReg).setNumFolds(2).fit(trainData)
evaluarRegresion("Random Forest Regressor", modelRFReg)

// Ejemplos de prueba (regresión)
println("\n--- Prueba Regresion (Random Forest Regressor) ---")
modelRFReg.transform(testData.limit(8)).select("DEPARTAMENTO", "TARIFA_CLEAN", "CONSUMO_KW", "POTENCIA_CONTRATADA", "MONTO_SOLES", "prediction").show(false)

spark.stop()
System.exit(0)
```

### 5.3 Comando

```powershell
spark-shell --driver-memory 4g -i 03_regresion.scala > salida_03_regresion.txt
```

> Equivalente con receta: `.\spark.ps1 regresion`

### 5.4 Salida

```text
==================== MODELOS DE REGRESION ====================
Decision Tree Regressor      | RMSE: 114,7049 | MSE: 13157,2043 | MAE: 38,0988 | R2: 0,6956
  -> GridSearch (RMSE): 118,3142, 117,1584
Linear Regression            | RMSE: 113,5719 | MSE: 12898,5875 | MAE: 50,8886 | R2: 0,7016
  -> GridSearch (RMSE): 116,8445, 116,8445, 116,8444, 116,8449
  -> ObjectiveHistory Linear Reg.: 0,49999, 0,26271, 0,17995, 0,16344, 0,16010, 0,15884, 0,15866, 0,15859, 0,15855, 0,15852, 0,15845, 0,15842, 0,15842, 0,15842, 0,15842, 0,15842, 0,15842
Random Forest Regressor      | RMSE: 136,7770 | MSE: 18707,9563 | MAE: 42,5764 | R2: 0,5672
  -> GridSearch (RMSE): 128,1276, 128,9663, 122,7487, 122,9739

--- Prueba Regresion (Random Forest Regressor) ---
+------------+------------+----------+-------------------+-----------+------------------+
|DEPARTAMENTO|TARIFA_CLEAN|CONSUMO_KW|POTENCIA_CONTRATADA|MONTO_SOLES|prediction        |
+------------+------------+----------+-------------------+-----------+------------------+
|ANCASH      |BT5B        |2.0       |1.0                |0.0        |9.819752061126854 |
|APURIMAC    |BT5B        |0.0       |1.0                |22.4       |10.997971262742956|
|AREQUIPA    |BT5B        |0.0       |1.0                |0.0        |13.363344109978053|
|AREQUIPA    |BT5B        |2.0       |1.0                |0.0        |13.363344109978053|
|AREQUIPA    |BT5B        |33.0      |3.0                |64.0       |28.46329568554588 |
|AREQUIPA    |BT5B        |54.0      |1.0                |38.6       |72.1257311517788  |
|AREQUIPA    |BT8         |10.77     |85.0               |224.2      |347.27639906951174|
|AYACUCHO    |BT5B        |0.0       |1.0                |0.0        |10.423105140943775|
+------------+------------+----------+-------------------+-----------+------------------+
```

### 5.5 Interpretación de resultados

| Modelo | RMSE (S/) | MSE (S/²) | MAE (S/) | R² |
|---|---:|---:|---:|---:|
| Regresión Lineal | **113.5719** | 12 898.59 | 50.8886 | **0.7016** |
| Decision Tree | 114.7049 | 13 157.20 | **38.0988** | 0.6956 |
| Random Forest | 136.7770 | 18 707.96 | 42.5764 | 0.5672 |

- **RMSE** = error típico en soles (penaliza fuerte los errores grandes). **MSE** =
  RMSE². **MAE** = error típico sin penalizar los grandes. **R²** = varianza explicada.
- **Gana la Regresión Lineal (R²=0.70)** porque la factura es, por diseño regulatorio,
  casi lineal: cargo fijo + tarifa×kWh + cargo por potencia.
- El **árbol gana en MAE (38.10)** porque captura los escalones no lineales del
  subsidio FOSE (tramos 0–30 vs 31–140 kWh).

---

## 6. Tarea 4 — Agrupamiento K-Means

### 6.1 Teoría: clustering, K-Means y cómo Spark lo ejecuta

**¿Qué es el clustering (agrupamiento)?** Es aprendizaje **no supervisado**: **no hay
una columna "respuesta correcta"** que predecir (a diferencia de clasificación y
regresión). El objetivo es descubrir **grupos naturales** en los datos según su
similitud. Aquí se agrupan los ~76 800 suministros por su
`(CONSUMO_KW, POTENCIA_CONTRATADA, MONTO_SOLES)` para descubrir **perfiles de cliente**:
rural estándar, alta potencia y gran consumidor.

**El algoritmo K-Means (algoritmo de Lloyd).** Dado un número `K` de clústeres:

1. **Inicializar** K centroides (puntos representativos). Spark usa **k-means||**
   (k-means parallel), una inicialización mejor que la aleatoria pura: esparce los
   centroides iniciales para no empezar "apilados" ni caer en malos óptimos locales.
2. **Asignar**: cada punto se asigna al centroide **más cercano** (distancia euclidiana).
3. **Actualizar**: cada centroide se mueve a la **media** de los puntos asignados.
4. **Repetir** 2–3 hasta que los centroides casi no se muevan (o se alcance
   `maxIter = 25`).

El resultado es una partición de los datos en K grupos compactos. La **función que
K-Means minimiza** es la **suma de cuadrados intra-clúster (WSSSE)**:

```text
WSSSE = Σ_clúster Σ_punto (distancia(punto, centroide))²
```

**¿Por qué estandarizar antes?** K-Means mide cercanía con **distancia euclidiana**,
que es muy sensible a la escala: `CONSUMO_KW` va de 0 a 1 500 y `POTENCIA_CONTRATADA`
de 1 a 300; sin escalar, el consumo "aplastaría" a la potencia en la distancia.
`StandardScaler` convierte cada columna a z-score (media 0, desviación 1) para que las
tres variables pesen por igual.

**Cómo ejecuta Spark K-Means de forma distribuida.** El DataFrame está repartido en
particiones. En cada iteración, cada partición calcula **parcialmente** las asignaciones
y las sumas de sus puntos; luego Spark **agrega** esos parciales (un `reduce`) para
recalcular los centroides. Así K-Means recorre todo el dataset **sin traerlo a una sola
máquina**. `setSeed(42)` hace reproducible la inicialización; `setMaxIter(25)` limita
las iteraciones.

**Elegir K (¿cuántos clústeres?).** Se prueban `K = 2, 3, 4, 5` con dos criterios
complementarios:

- **Método del Codo (WSSSE):** a mayor K, la WSSSE siempre baja. Se busca el **codo**:
  el punto donde añadir un clúster más ya casi no reduce la inercia. Aquí la mayor
  caída relativa ocurre al pasar de 2 a 3 (−50.6%).
- **Coeficiente de Silhouette:** para cada punto, `s = (b − a) / max(a, b)`, donde
  `a` = distancia media a los puntos de **su** clúster (cohesión) y `b` = distancia
  media al clúster vecino más cercano (separación). Va de −1 a 1; más cerca de 1 =
  clústeres compactos y bien separados. El máximo es `0.8943` en `K = 3`.

Ambos criterios coinciden en **K = 3**, por eso se elige 3.

### 6.2 Código (`04_kmeans.scala`)

```scala
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
import org.apache.spark.ml.clustering.{KMeans, KMeansModel}
import org.apache.spark.ml.evaluation.ClusteringEvaluator

val spark = SparkSession.builder().appName("CC531_PC4_04_kmeans").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
import spark.implicits._

// --- Preparación (idéntica a la tarea 1) ---
val rawDf = spark.read.option("header", "true").option("inferSchema", "true").csv("ConsumoEnergiaADINELSA202303.csv")
val cleanDf = rawDf
  .na.drop()
  .filter($"MONTO_SOLES" >= 0 && $"CONSUMO_KW" >= 0 && $"POTENCIA_CONTRATADA" > 0)
  .dropDuplicates("UUID")
  .filter($"CONSUMO_KW" <= 1500.0 && $"MONTO_SOLES" <= 5000.0)
  .drop("FECHA_CORTE", "PERIODO_FACTURACION", "UUID", "UBIGEO", "PROVINCIA", "DISTRITO", "LOCALIDAD")
  .withColumn("TARIFA_CLEAN", when($"TARIFA".isin("BT5B", "BT8", "BT6"), $"TARIFA").otherwise("OTRAS"))

val dfModels = cleanDf.withColumn("label_class",
  when($"CONSUMO_KW" <= 5.0, 0.0)
    .when($"CONSUMO_KW" <= 30.0, 1.0)
    .otherwise(2.0))
val Array(trainData, testData) = dfModels.randomSplit(Array(0.8, 0.2), seed = 42L)

// --- Pipeline de features para agrupamiento (solo numéricas, estandarizadas) ---
val assemblerClust = new VectorAssembler().setInputCols(Array("CONSUMO_KW", "POTENCIA_CONTRATADA", "MONTO_SOLES")).setOutputCol("rawFeaturesClust")
val scalerClust = new StandardScaler().setInputCol("rawFeaturesClust").setOutputCol("features").setWithStd(true).setWithMean(true)
val prepClustPipe = new Pipeline().setStages(Array(assemblerClust, scalerClust)).fit(cleanDf)
val dataClust = prepClustPipe.transform(cleanDf).cache()
val clustEval = new ClusteringEvaluator().setFeaturesCol("features").setMetricName("silhouette")

println("==================== MODELO DE AGRUPAMIENTO (K-MEANS) ====================")

var bestKMeansModel: KMeansModel = null
var bestSilhouette = -1.0

for (k <- Array(2, 3, 4, 5)) {
  val kmModel = new KMeans().setK(k).setSeed(42L).setFeaturesCol("features").setMaxIter(25).fit(dataClust)
  val silhouette = clustEval.evaluate(kmModel.transform(dataClust))
  println(f"K = $k | Silhouette: $silhouette%.4f | Perdida WSSSE: ${kmModel.summary.trainingCost}%.2f")
  if (silhouette > bestSilhouette) {
    bestSilhouette = silhouette
    bestKMeansModel = kmModel
  }
}

println(s"\nCentroides del mejor modelo K-Means (K = ${bestKMeansModel.getK}):")
bestKMeansModel.clusterCenters.zipWithIndex.foreach { case (c, idx) => println(s"  Cluster $idx: $c") }

// Ejemplos de prueba (agrupamiento)
println("\n--- Prueba Agrupamiento (K-Means) ---")
bestKMeansModel.transform(prepClustPipe.transform(testData.limit(8))).select("DEPARTAMENTO", "TARIFA_CLEAN", "CONSUMO_KW", "POTENCIA_CONTRATADA", "MONTO_SOLES", "prediction").show(false)

spark.stop()
System.exit(0)
```

### 6.3 Comando

```powershell
spark-shell --driver-memory 4g -i 04_kmeans.scala > salida_04_kmeans.txt
```

> Equivalente con receta: `.\spark.ps1 kmeans`

### 6.4 Salida

```text
==================== MODELO DE AGRUPAMIENTO (K-MEANS) ====================
K = 2 | Silhouette: 0,8281 | Perdida WSSSE: 140989,95
K = 3 | Silhouette: 0,8943 | Perdida WSSSE: 69611,33
K = 4 | Silhouette: 0,8882 | Perdida WSSSE: 49460,80
K = 5 | Silhouette: 0,8523 | Perdida WSSSE: 44679,45

Centroides del mejor modelo K-Means (K = 3):
  Cluster 0: [-0.20440590683832874,2.6335945795158966,1.0569779907639867]
  Cluster 1: [-0.040087153175869264,-0.33995109106498117,-0.20146908617941386]
  Cluster 2: [9.108893766846249,-0.25515653937157,8.789688905127408]

--- Prueba Agrupamiento (K-Means) ---
+------------+------------+----------+-------------------+-----------+----------+
|DEPARTAMENTO|TARIFA_CLEAN|CONSUMO_KW|POTENCIA_CONTRATADA|MONTO_SOLES|prediction|
+------------+------------+----------+-------------------+-----------+----------+
|ANCASH      |BT5B        |2.0       |1.0                |0.0        |1         |
|APURIMAC    |BT5B        |0.0       |1.0                |22.4       |1         |
|AREQUIPA    |BT5B        |0.0       |1.0                |0.0        |1         |
|AREQUIPA    |BT5B        |2.0       |1.0                |0.0        |1         |
|AREQUIPA    |BT5B        |33.0      |3.0                |64.0       |1         |
|AREQUIPA    |BT5B        |54.0      |1.0                |38.6       |1         |
|AREQUIPA    |BT8         |10.77     |85.0               |224.2      |0         |
|AYACUCHO    |BT5B        |0.0       |1.0                |0.0        |1         |
+------------+------------+----------+-------------------+-----------+----------+
```

### 6.5 Interpretación de resultados

| K | Silhouette | WSSSE (inercia) | Reducción relativa |
|---|---:|---:|---:|
| 2 | 0.8281 | 140 989.95 | — |
| **3** | **0.8943** | **69 611.33** | **−50.63%** |
| 4 | 0.8882 | 49 460.80 | −28.95% |
| 5 | 0.8523 | 44 679.45 | −9.67% |

- **K=3 es el óptimo**: mayor **Silhouette (0.8943)** y coincide con el **codo** de la
  curva WSSSE (la mayor caída relativa ocurre al pasar de 2 a 3).
- Los **centroides** (en z-score) dibujan 3 perfiles:
  - **Cluster 1** `[-0.04, -0.34, -0.20]` → **rural estándar** (mayoría: BT5B, 1–3 kW,
    consumo bajo).
  - **Cluster 0** `[-0.20, +2.63, +1.06]` → **alta potencia contratada** (ej. BT8 de
    85 kW, facturación dominada por cargo fijo de capacidad).
  - **Cluster 2** `[+9.11, -0.26, +8.79]` → **grandes consumidores** (agroindustria,
    antenas, comercio intensivo).
- K-Means discrimina bien: el registro `BT8 / 85 kW` va al **Cluster 0** (alta
  potencia), mientras que los `BT5B` van al **Cluster 1**.

---

## 7. Curvas de pérdida (`objectiveHistory`)

**¿Qué es una función de pérdida (u objetivo)?** Es el número que el algoritmo intenta
**minimizar** durante el entrenamiento: mide "qué tan mal" está el modelo. En Regresión
Lineal es el **MSE + la penalización de regularización**; en Regresión Logística es la
**entropía cruzada** (qué tan lejos están las probabilidades predichas de la clase real);
en K-Means es la **WSSSE** (inercia intra-clúster).

**¿Qué es el optimizador?** Es el mecanismo que ajusta los pesos iteración a iteración
para bajar esa pérdida. Los modelos lineales de Spark (`LinearRegression`,
`LogisticRegression`) usan **L-BFGS** (quasi-Newton): usa una aproximación de la
curvatura (Hessiana) para dar pasos grandes y converger en pocas iteraciones. En cada
iteración, Spark calcula el **gradiente de forma distribuida** (suma los aportes de cada
partición) y el driver actualiza los pesos.

**`objectiveHistory`** es exactamente eso: la lista con el valor de la pérdida **al
final de cada iteración**. Es la materia prima de las curvas de pérdida que pide el
enunciado (aquí alimentan [`curvas_perdida_adinelsa.png`](curvas_perdida_adinelsa.png)).

**Cómo leer una curva de pérdida:**

- **Desciende y se aplana** → el modelo convergió (lo sano).
- **Oscila mucho** → el paso de aprendizaje / la regularización está mal ajustado.
- **Diverge (sube)** → suele haber un problema de escalado o un `regParam`/`lr` malo.
- **Plana desde el inicio** → o ya era óptimo, o el modelo no está aprendiendo nada.

**En este proyecto:**

- **Regresión Logística multiclase** (Tarea 2): la entropía cruzada baja de `1.05589`
  a `0.90174` y se estabiliza → L-BFGS **convergió monótonamente**.
- **Regresión Lineal** (Tarea 3): el objetivo baja de `0.49999` a `0.15842` (caída del
  ~68% en las 3 primeras iteraciones) y se aplana → convergencia rápida.

---

## 8. Observaciones críticas (para evaluar el código, no solo correrlo)

Estos son puntos a tener en cuenta al evaluar el código. No son errores fatales,
pero conviene conocerlos:

1. **`StandardScaler` también estandariza las columnas one-hot.** El scaler se aplica a
   `rawFeaturesClass = [DEP_OHE, TARIFA_OHE, POTENCIA_CONTRATADA]`, es decir, también
   centra/escala las columnas *dummy* (0/1). Estandarizar dummies no aporta nada y puede
   degradar levemente la interpretación. Lo correcto suele ser estandarizar **solo las
   variables continuas**.

2. **`CrossValidator` con solo 2 folds.** Es válido, pero con más folds (3 o 5) la
   estimación de la métrica promedio sería más estable. El costo es tiempo de cómputo.

3. **Umbrales de la etiqueta arbitrarios** (`<=5`, `<=30`). Cambiarlos cambia los
   resultados. No hay justificación estadística explícita (pudo usarse cuartiles).

4. **Desbalance de clases en clasificación.** La clase "Bajo" (0.0) domina, por eso el
   RF predice casi siempre `0.0`. Una métrica como **macro-F1** o un
   re-muestreo/ponderación por clase mostraría mejor el desempeño por clase.

5. **Salida con decimales en coma** (`0,5563` en vez de `0.5563`): el `f"$m%.4f"` usa
   el *locale* del sistema (español → coma decimal). Cosmético, no afecta resultados.

> **En resumen:** el código es **correcto y cumple el enunciado 2026-2** (3
> clasificadores + 3 regresores + agrupamiento, pipeline, grid search, métricas,
> gráficas de pérdida y ejemplos de prueba). Las observaciones de arriba son mejoras de
> calidad, no defectos que invaliden la entrega.

---

## 9. Comparación con `macro-datos/PC4` (magnetómetro IGP)

| Aspecto | Magnetómetro IGP (`macro-datos/PC4`) | ADINELSA (este código) |
|---|---|---|
| Dataset / rubro | Ciencia y tecnología (IGP) | Energía (ADINELSA) |
| Modelos de clasificación | DT, RF, LR multiclase, **Naive Bayes** | DT, RF, LR multiclase |
| Modelos de regresión | Lineal, **MLP manual**, **SVR (Huber)**, **XGBoost** | **Decision Tree**, Lineal, Random Forest |
| Agrupamiento | no | **K-Means** |
| Ajuste de hiperparámetros | `TrainValidationSplit` (1 split) | `CrossValidator` (2 folds) |
| Escalado | `MinMaxScaler` (solo Naive Bayes) | `StandardScaler` (z-score) |
| Estructura | script (código suelto) | `object + main` / 4 scripts |
| Enunciado que sigue | 2026-1 (`P4cc531_261`) | 2026-2 (`P4cc531_262`) |

> **Lectura:** este código evita el MLP manual y XGBoost (lo más complejo del otro
> enfoque) pero, a cambio, usa `CrossValidator` (más lento que `TrainValidationSplit`)
> y agrega K-Means. Ningún enfoque es "mejor" en abstracto: **depende del enunciado
> que corresponda**.

---

## 10. Referencias de teoría (carpeta `macro-datos`)

| Tema de esta guía | Archivo de teoría |
|---|---|
| RDD, transformaciones/acciones, lazy | `macro-datos\semana_9\09 RDD_v02.pdf.md` |
| Spark MapReduce | `macro-datos\semana_9\09 SparkMapReduce_es.pdf.md` |
| DataFrame, SparkSession, Spark SQL | `macro-datos\semana_9\09 SparkSqlDataframees.pdf.md` |
| Instalación Spark 3.3.2 + spark-shell | `macro-datos\semana_9\GUIA_EJECUCION.md` |
| **spark.ml: Transformer/Estimator/Pipeline, Grid Search, CV** | `macro-datos\semana_12\09 SparkMllibBasices.pdf.md` |
| Enunciado PC4 2026-2 (el que cumple este código) | `macro-datos\semana_13\P4cc531_262.pdf.md` |
| Enunciado PC4 2026-1 (el que sigue `macro-datos/PC4`) | `macro-datos\semana_14\P4cc531_261.pdf.md` |

---

## Resumen en 10 líneas

1. `Practica04_ADINELSA.scala` — análisis del consumo eléctrico ADINELSA con Spark ML.
2. Dataset: consumo eléctrico **ADINELSA** (77 196 filas → 76 808 tras limpieza).
3. Limpieza: nulos, negativos, dedup por `UUID`, recorte de outliers, `TARIFA_CLEAN`.
4. Etiqueta: discretiza `CONSUMO_KW` en Bajo/Medio/Alto; split 80/20 con seed fija.
5. Features: `StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler`.
6. Clasificación: DT, RF, LR multiclase con **GridSearch + CrossValidator (2 folds)**.
7. Regresión: DT, Lineal, RF (target `MONTO_SOLES`); gana la **Lineal (R²=0.70)**.
8. Agrupamiento: **K-Means**, óptimo **K=3** (Silhouette 0.8943, codo en WSSSE).
9. Curvas de pérdida vía `objectiveHistory` (Logística y Lineal).
10. Se ejecuta por tareas: `.\spark.ps1 preparacion|clasificacion|regresion|kmeans`.
