# TEORÍA + BALOTARIO — Spark SQL, Spark MLlib y Spark Streaming (examen)

> Fuentes (en `macro-datos`):
> - **Spark SQL** → `semana_9\09 SparkSqlDataframees.pdf.md`
> - **Spark MLlib** → `semana_12\09 SparkMllibBasices.pdf.md`
> - **Spark Streaming** → `semana_13\13 Spark.pdf.md`

---

> **Nota de imagenes:** el conversor PDF→MD dejo en NEGRO la mayoria de diagramas.
> Solo se incluyen las 4 legibles (DataFrame, discretizado, ventana y throughput).
> El resto (Pipeline, Grid Search, DStream, tolerancia, operaciones SQL, etc.) esta en los PDFs originales.

## 1. Spark SQL

**Definición.** Parte de la distribución principal desde **Spark 1.0 (abril de 2014)**. Ejecuta consultas **SQL/HiveQL**, opcionalmente junto con implementaciones de Hive existentes o reemplazándolas.

**DataFrame.**
- Colección distribuida de filas con el **mismo esquema** (los RDD sufren de **borrado de tipos**).
- Puede construirse a partir de fuentes de datos externas o de RDD.
- Admite operadores relacionales (`where`, `groupby`) y operaciones de Spark.
- **Evaluado perezosamente** → plan lógico no materializado.

**Dataset.** Colección distribuida de datos; ofrece las ventajas de los RDD junto con el motor de ejecución optimizado de Spark SQL. En Scala, **DataFrame es simplemente un alias de tipo de `Dataset[Row]`** (en Java se usa `Dataset<Row>`).

**RDD vs DataFrame.**
- `RDD[Person]`: aunque `Person` se usa como parámetro de tipo, Spark **no entiende la estructura interna** de la clase.
- **DataFrame** proporciona información estructural detallada (esquema: columnas, nombres y tipos), lo que permite que el optimizador de consultas (Catalyst) las optimice.


![DataFrame (Spark SQL)](imgs_sql/img-010-030.png)

**Modelo de datos.** Anidado: admite tipos SQL primitivos (booleano, entero, doble, decimal, cadena, fecha, marca de tiempo) y tipos complejos (estructuras, matrices, mapas, uniones); también tipos definidos por el usuario.

**Operaciones.** Transformaciones sin tipo (select, filter, groupBy) mediante un DSL; los operadores construyen un AST optimizado por **Catalyst**. Alternativa: registrar como tabla temporal y usar cadenas de consulta SQL.

**Punto de entrada: `SparkSession`.**

```scala
import org.apache.spark.sql.SparkSession
val spark = SparkSession
  .builder()
  .appName("Spark SQL basic example")
  .config("spark.some.config.option", "some-value")
  .getOrCreate()

// For implicit conversions like converting RDDs to DataFrames
import spark.implicits._
```

**Crear DataFrames y operar.**

```scala
val df = spark.read.json("examples/src/main/resources/people.json")
df.show()

df.printSchema()          // esquema: name (string), age (long)

df.select("name").show()          // selecciona una columna
df.select($"name", $"age" + 1).show()
df.filter($"age" > 21).show()     // filtra
df.groupBy("age").count().show()  // agrupa y cuenta
```


**Ejecutar consultas SQL mediante programación** (registrar como vista temporal):

```scala
// Register the DataFrame as a SQL temporary view
df.createOrReplaceTempView("people")

val sqlDF = spark.sql("SELECT * FROM people")
sqlDF.show()
```

**Ventajas sobre los lenguajes de consulta relacionales.**
- Optimización holística en funciones compuestas en diferentes lenguajes.
- Estructuras de control (if, for).
- Plan lógico analizado → identifica errores de código asociados a problemas del esquema sobre la marcha.

---

## 2. Spark MLlib (y la API `spark.ml`)

**Historia.**
- **Mlbase (2012)**: comenzó en AMPLab; objetivo: facilitar el aprendizaje automático distribuido.
- **MLlib** ingresa en **Spark v0.8 (2013)**: una de las cuatro grandes bibliotecas sobre Spark.
- **Nueva API de alto nivel (`spark.ml`, 2015)**: API construida sobre **DataFrames** para construir pipelines de ML.

**Misión de MLlib.** Hacer que el aprendizaje automático práctico sea **escalable y sencillo**. ¿Cómo? Implementando algoritmos de ML distribuidos con Spark.

**spark.mllib vs spark.ml.**

| | `spark.mllib` | `spark.ml` |
|---|---|---|
| Base | API original basada en **RDD** | API uniforme de alto nivel basada en **DataFrames** |
| Estado | En modo de mantenimiento desde 2.0 | API principal (recomendada para nuevos desarrollos) |
| Extras | — | Añade el concepto de **pipeline** (feature extractors, transformers, estimators) |

**Conceptos clave de `spark.ml`.**
- **DataFrames (DF)**: usados para los datos de ML.
- **Pipelines**: combinan múltiples algoritmos en un único flujo de trabajo; consiste en etapas (DAG en orden topológico según los nombres de columnas de entrada/salida de cada etapa).
- **Transformers**: transforman un DataFrame en otro añadiendo una o más columnas (inmutabilidad). Implementan `transform()`. Ej.: `Tokenizer`, `PCA`, `StringIndexer`, `IndexToString`, `SQLTransformer`, `VectorSlicer`, `RFormula`, `ChiSqSelector`, `Word2Vec`, `CountVectorizer`.
- **Estimators**: se ajustan (`fit`) sobre un DataFrame y producen un Transformer (modelo). Implementan `fit()`. **Pipeline es un Estimator.** Ej.: `LogisticRegression`, `Decision Trees`, `Random Forest`, `Gradient-boosted Trees`, `Multilayer Perceptron`, `One-vs-Rest`, `Naïve Bayes`, `Generalized Linear Regression`, `k-means`, `LDA`.


**Pipeline (cadena de Transformers + Estimators).**
```text
Transformer1 → Estimator → Transformer2
      transform      fit        transform
```
- `pipeline.fit(dataset)` entrena → produce un `PipelineModel`.
- Para las etapas Transformer se llama `transform()`; para las etapas Estimator se llama `fit()`.

**Grid Search y Cross Validation** (ajuste de parámetros).
- **Grid Search**: enumera todas las combinaciones posibles de parámetros.
- **Cross Validation**: evalúa qué combinación funciona mejor (pliegues; métrica promedio).



**Casos de uso de ML.**
- **Clasificación** (supervisado): clasificar observaciones en dos o más clases. Ej.: detección de spam, detección de fraude, clasificación de clientes.
- **Regresión** (supervisado): el resultado es **continuo**. Ej.: estimación del precio de acciones, pronóstico del tiempo.
- **Agrupamiento** (no supervisado): dividir observaciones en grupos desconocidos de antemano. Ej.: segmentación de clientes, detección de anomalías.

**Familias de algoritmos.**
- Aprendizaje **supervisado**: modelo a partir de observaciones con clasificación conocida (árboles de decisión, redes neuronales, vecino más cercano).
- Aprendizaje **no supervisado**: agrupación según propiedades (k-medias, agrupamiento jerárquico, PCA).

**Ejemplo completo de pipeline (`spark.ml`).**

```scala
import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.classification.LogisticRegression
import org.apache.spark.ml.feature.{Tokenizer, HashingTF}

val training = data.toDF("id", "texto", "label")

// Etapa 1: Transformer - Tokenizer
val tokenizer = new Tokenizer()
  .setInputCol("texto")
  .setOutputCol("palabras")

// Etapa 2: Transformer - HashingTF (convierte palabras en vector)
val hashingTF = new HashingTF()
  .setInputCol("palabras")
  .setOutputCol("features")
  .setNumFeatures(1000)

// Etapa 3: Estimator - Logistic Regression
val lr = new LogisticRegression()
  .setMaxIter(10)
  .setRegParam(0.01)

// Crear pipeline con 3 etapas
val pipeline = new Pipeline().setStages(Array(tokenizer, hashingTF, lr))

// Entrenar modelo
val model = pipeline.fit(training)

// Datos nuevos para predecir
val test = Seq(
  (4L, "Gratis ahora"),
  (5L, "Nos reunimos luego")
).toDF("id", "texto")

// Aplicar modelo
val predictions = model.transform(test)

// Mostrar resultados
predictions.select("id", "texto", "probability", "prediction").show()
```

**Algoritmos disponibles en `spark.ml`:** Logistic Regression, Decision Tree Classifier, Random Forest Classifier, Multilayer Perceptron (MLP), Linear Regression, SVM, KMEANS.

---

## 3. Spark Streaming

**¿Qué es Spark Streaming?** Framework para **procesamiento de flujos a gran escala**:
- Se escala a cientos de nodos.
- Puede lograr latencias del orden de **segundos**.
- Se integra con el procesamiento batch e interactivo de Spark.
- Proporciona una **API simple tipo batch** para implementar algoritmos complejos.
- Puede absorber flujos de datos en vivo desde **Kafka, Flume, ZeroMQ**, etc.

**Motivación.** Aplicaciones que procesan grandes flujos de datos en vivo y entregan resultados en tiempo casi real: tendencias en redes sociales, estadísticas de sitios web, sistemas de detección de intrusos. Requieren clústeres grandes y latencias de pocos segundos.

**Requerimientos.**
- Escalable a grandes clústeres.
- Latencias de segunda escala.
- Modelo de programación simple.
- **Integrado con procesamiento por lotes e interactivo.**
- **Tolerancia a fallos eficiente en cálculos con estado.**

**Procesamiento de flujo con estado (problema).** Los sistemas de streaming tradicionales usan un modelo de procesamiento basado en eventos, registro por registro, con **estado mutable** en cada nodo; el estado se pierde si el nodo muere. Lograr procesamiento de flujos **con estado y tolerante a fallos** es un desafío.

**Sistemas existentes (comparación).**
- **Storm**: reproduce el registro si no es procesado; procesa cada registro **al menos una vez**; puede actualizar el estado mutable dos veces; el estado puede perderse ante fallos.
- **Trident**: usa transacciones para actualizar el estado; procesa cada registro **exactamente una vez**; las actualizaciones por transacción son lentas.

**Procesamiento de flujo discretizado (la idea de Spark Streaming).** Ejecutar un cálculo de transmisión como una **serie de trabajos por lotes muy pequeños y deterministas**:
1. Divide la transmisión en vivo en **lotes de X segundos**.
2. Trata cada lote como un **RDD** y lo procesa con operaciones RDD.
3. Los resultados procesados se devuelven en lotes.
- Tamaños de lote de tan solo **½ segundo**; latencia de aproximadamente **1 segundo**.
- Potencial para combinar batch y streaming en el mismo sistema.


![Procesamiento de flujo discretizado: lotes de X segundos](imgs_streaming/img-016-002.png)

**Conceptos clave.**
- **DStream**: secuencia de RDD que representa un flujo de datos. Fuentes: **Twitter, HDFS, Kafka, Flume, ZeroMQ, Akka Actor, sockets TCP**.
- **Transformaciones**: modifican datos de un DStream a otro. Operaciones RDD estándar: `map`, `countByValue`, `reduce`, `join`; operaciones **con estado**: `window`, `countByValueAndWindow`.
- **Operaciones de salida**: envían datos a una entidad externa: `saveAsHadoopFiles` (guarda en HDFS), `foreach` (cualquier acción con cada lote de resultados).


**Ejemplo 1 — Hashtags de Twitter (transformación + salida).**

```scala
val tweets = ssc.twitterStream(<Twitter username>, <Twitter password>)

val hashTags = tweets.flatMap(status => getTags(status))

hashTags.saveAsHadoopFiles("hdfs://...")
```

**Ejemplo 2 — Contar los hashtags.**

```scala
val tweets = ssc.twitterStream(<Twitter username>, <Twitter password>)
val hashTags = tweets.flatMap(status => getTags(status))
val tagCounts = hashTags.countByValue()
```

**Ejemplo 3 — Contar los hashtags en los últimos 10 minutos (ventana).**

```scala
val tweets = ssc.twitterStream(<Twitter username>, <Twitter password>)
val hashTags = tweets.flatMap(status => getTags(status))
val tagCounts = hashTags.window(Minutes(10), Seconds(1)).countByValue()
```

- `window(Minutes(10), Seconds(1))`: **ventana deslizante (sliding window)** — longitud de ventana = 10 min, intervalo de deslizamiento = 1 s.

![Ventana deslizante (sliding window)](imgs_streaming/img-017-002.png)

**Smart window-based countByValue** (incremental, sin volver a contar todo).

```scala
val tagCounts = hashtags.countByValueAndWindow(Minutes(10), Seconds(1))
```
- Añade los recuentos del nuevo lote en la ventana y **resta** los recuentos del lote que sale de la ventana.

**Tolerancia a fallos.** Los RDD recuerdan la secuencia de operaciones que los crearon a partir de los datos de entrada (lineage). Los lotes de entrada se replican en memoria de varios nodos; las particiones perdidas se **recalculan** sobre otros workers. Semántica de **"exactamente una vez"** para todas las transformaciones → **sin doble conteo**; el estado no se pierde incluso si un nodo falla.


**Performance.** Puede procesar **6 GB/seg (60 millones de registros/seg)** en 100 nodos con latencia inferior a un segundo. Comparativa: **Spark Streaming: 670k records/segundo/nodo**, **Storm: 115k records/segundo/nodo**, **Apache S4: 7.5k records/segundo/nodo**. Se recupera de fallas/rezagos en **1 segundo**.

![Throughput: Spark Streaming vs Storm vs S4](imgs_streaming/img-010-002.png)

**Spark program vs Spark Streaming program.**

```scala
// Spark program (batch) — sobre archivo de logs
val tweets = sc.hadoopFile("hdfs://...")
val hashTags = tweets.flatMap(status => getTags(status))
hashTags.saveAsHadoopFile("hdfs://...")

// Spark Streaming program — sobre stream en vivo
val tweets = ssc.twitterStream(<Twitter username>, <Twitter password>)
val hashTags = tweets.flatMap(status => getTags(status))
hashTags.saveAsHadoopFiles("hdfs://...")
```

- En batch se usa `SparkContext` (`sc.hadoopFile`); en streaming se usa `StreamingContext` (`ssc.twitterStream` / `ssc.kafkaStream`). El código de las transformaciones (`flatMap`, `map`, `filter`) es **el mismo**.
- **Visión:** una sola pila (`Spark + Shark + Spark Streaming`) para batch, ad-hoc queries y stream.

---

## PARTE 2 — Balotario (preguntas tipo examen)

> Estilo del profesor: "Describir con un ejemplo de código el proceso X y cómo participan Y"
> y "Describir con un ejemplo la diferencia entre A y B". Aquí tienes preguntas similares
> con sus respuestas, basadas en el material de `macro-datos`.

---

## 1. Linaje (lineage) y RDDs

**Pregunta:** Describir con un ejemplo de un código básico el proceso de linaje (lineage) y cómo participan los RDDs.

**Respuesta:**
El **linaje (lineage)** es la cadena de transformaciones que produce un RDD a partir de los datos de entrada. Cada **transformación** (`map`, `filter`, `flatMap`, `reduceByKey`) genera un **RDD nuevo** (los RDD son **inmutables**), y ese RDD recuerda a sus "padres". Spark usa el linaje para la **tolerancia a fallos**: si una **partición** se pierde (falla un nodo), Spark la **recalcula** re-ejecutando solo esa rama del linaje, sin re-procesar todo.

```scala
val txtShake = sc.textFile("shake.txt")                    // RDD base (lectura)
val query = txtShake
  .flatMap(line => line.split(" "))                        // RDD: palabras
  .map(word => (word, 1))                                  // RDD: (palabra, 1)
  .reduceByKey(_ + _)                                      // RDD: (palabra, total)

query.toDebugString                                       // muestra el linaje
```

`toDebugString` imprime la cadena (se lee de abajo hacia arriba):

```text
(2) ShuffledRDD[8] at reduceByKey
 +-(2) MapPartitionsRDD[7] at map
     |  MapPartitionsRDD[6] at flatMap
     |  shake.txt MapPartitionsRDD[5] at textFile
     |  shake.txt HadoopRDD[4] at textFile
```

**Cómo participan los RDD:** `textFile` crea el RDD base; cada transformación crea un RDD nuevo que apunta al anterior; `reduceByKey` genera un `ShuffledRDD` (redistribuye por clave). Si se pierde una partición, Spark re-ejecuta la rama del linaje para reconstruirla.

---

## 2. Uso de memoria: Hadoop vs Spark

**Pregunta:** Describir con un ejemplo la diferencia de uso de memoria entre Hadoop y Spark.

**Respuesta:**
- **Hadoop MapReduce**: cada etapa (map/reduce) escribe los resultados intermedios **a disco (HDFS)** y entre jobs. Es lento por la **E/S de disco** (replication, serialization, disk IO).
- **Spark**: mantiene los **RDD intermedios en memoria RAM** (con `cache()`/`persist()`), evitando re-leer y re-calcular. Por eso Spark es **hasta 100× más rápido** en memoria (2–10× en disco).

```scala
val query = txtShake
  .flatMap(line => line.split(" "))
  .map(word => (word, 1))
  .reduceByKey(_ + _)

query.cache()     // persiste el RDD en memoria (lazy: aún no ejecuta)

query.count()     // 1ª acción: calcula TODO el plan y GUARDA el resultado en memoria
query.count()     // 2ª acción: lee de MEMORIA, no recalcula
```

> En Hadoop, el resultado intermedio de cada job no queda en memoria para el siguiente: se materializa en disco. En Spark, `cache()` evita releer el dataset y recalcular las transformaciones en las acciones siguientes.

---

## 3. RDD vs DataFrame (Spark SQL)

**Pregunta:** Describir con un ejemplo de código la diferencia entre un RDD y un DataFrame.

**Respuesta:**
- **RDD**: colección distribuida de objetos; Spark **no conoce el esquema** (sufre de **borrado de tipos**).
- **DataFrame**: RDD con **esquema** (nombres y tipos de columnas), equivalente a una tabla relacional; el optimizador **Catalyst** puede optimizarlo.

```scala
// RDD: sin esquema, operaciones sobre objetos (map/filter)
val rdd = sc.textFile("people.txt")
val filtered = rdd.filter(_.contains("ERROR"))

// DataFrame: con esquema, operaciones relacionales (select/filter/groupBy)
val df = spark.read.json("people.json")
df.printSchema()                      // root |-- age: long |-- name: string
df.select("name").show()
df.filter($"age" > 21).show()
df.groupBy("age").count().show()
```

---

## 4. Consultas SQL sobre un DataFrame

**Pregunta:** Describir con un ejemplo de código cómo se ejecuta una consulta SQL sobre un DataFrame.

**Respuesta:** Se registra el DataFrame como **vista temporal** (`createOrReplaceTempView`) y se consulta con `spark.sql`, que devuelve otro DataFrame.

```scala
df.createOrReplaceTempView("people")

val sqlDF = spark.sql("SELECT * FROM people")
sqlDF.show()
```

---

## 5. Evaluación perezosa: transformaciones vs acciones

**Pregunta:** Describir con un ejemplo la diferencia entre transformación y acción en Spark.

**Respuesta:**
- **Transformaciones** (`map`, `filter`, `flatMap`, `reduceByKey`): **perezosas**, no ejecutan nada; solo arman el plan (linaje).
- **Acciones** (`count`, `collect`, `take`, `saveAsTextFile`): disparan la ejecución real del plan.

```scala
val rdd = sc.textFile("shake.txt")
val filtrado = rdd.filter(_.startsWith("ERROR"))   // transformación: NO ejecuta
val n = filtrado.count()                           // acción: AQUÍ se ejecuta todo
```

---

## 6. Pipeline de `spark.ml` (Transformer, Estimator, Pipeline)

**Pregunta:** Describir con un ejemplo de código el Pipeline de `spark.ml` y el papel de Transformer y Estimator.

**Respuesta:**
- **Transformer**: transforma un DataFrame en otro (añade columnas); implementa `transform()`. Ej.: `Tokenizer`, `HashingTF`, `StringIndexer`.
- **Estimator**: se ajusta (`fit`) sobre un DataFrame y produce un Transformer (el modelo); implementa `fit()`. **Un Pipeline es un Estimator.**
- **Pipeline**: cadena de Transformers + Estimators; `pipeline.fit(dataset)` entrena y produce un `PipelineModel`.

```scala
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.classification.LogisticRegression
import org.apache.spark.ml.feature.{Tokenizer, HashingTF}

val training = data.toDF("id", "texto", "label")

val tokenizer = new Tokenizer().setInputCol("texto").setOutputCol("palabras")     // Transformer
val hashingTF = new HashingTF().setInputCol("palabras").setOutputCol("features").setNumFeatures(1000) // Transformer
val lr = new LogisticRegression().setMaxIter(10).setRegParam(0.01)                // Estimator

val pipeline = new Pipeline().setStages(Array(tokenizer, hashingTF, lr))          // Pipeline
val model = pipeline.fit(training)                                                // entrena → PipelineModel

val test = Seq((4L, "Gratis ahora"), (5L, "Nos reunimos luego")).toDF("id", "texto")
val predictions = model.transform(test)                                           // predice
predictions.select("id", "texto", "probability", "prediction").show()
```

---

## 7. Grid Search y Cross Validation

**Pregunta:** Describir con un ejemplo la diferencia entre Grid Search y Cross Validation.

**Respuesta:**
- **Grid Search** (`ParamGridBuilder`): enumera **todas las combinaciones** de hiperparámetros (producto cartesiano).
- **Cross Validation** (`CrossValidator`): para cada combinación parte el entrenamiento en **K pliegues (folds)**, entrena K veces y **promedia la métrica**; elige el mejor `bestModel`.

```scala
val grid = new ParamGridBuilder()
  .addGrid(lr.regParam, Array(0.01, 0.1))      // 2 valores
  .addGrid(lr.maxIter, Array(25, 50))          // 2 valores  → 4 combinaciones
  .build()

val cv = new CrossValidator()
  .setEstimator(pipeline)
  .setEvaluator(evaluator)
  .setEstimatorParamMaps(grid)
  .setNumFolds(2)                              // 2 pliegues
  .fit(trainData)
```

---

## 8. `spark.mllib` vs `spark.ml`

**Pregunta:** Describir la diferencia entre `spark.mllib` y `spark.ml`.

**Respuesta:**

| | `spark.mllib` | `spark.ml` |
|---|---|---|
| Base | API original sobre **RDD** | API de alto nivel sobre **DataFrames** |
| Estado | En modo de mantenimiento desde 2.0 | API principal (recomendada) |
| Extra | — | Añade **Pipeline** (transformers, estimators) |

---

## 9. Spark Streaming: flujo discretizado y DStream

**Pregunta:** Describir con un ejemplo de código el proceso de flujo discretizado en Spark Streaming y el papel del DStream.

**Respuesta:**
Spark Streaming ejecuta el cálculo como una **serie de trabajos por lotes muy pequeños y deterministas**: divide el stream en vivo en **lotes de X segundos**, trata cada lote como un **RDD** y lo procesa con operaciones RDD. El **DStream** es una **secuencia de RDD** que representa el flujo de datos. Fuentes: **Twitter, HDFS, Kafka, Flume, ZeroMQ, Akka Actor, sockets TCP**.

```scala
val tweets = ssc.twitterStream(<Twitter username>, <Twitter password>)   // DStream

val hashTags = tweets.flatMap(status => getTags(status))                 // transformación → nuevo DStream

hashTags.saveAsHadoopFiles("hdfs://...")                                 // operación de salida
```

---

## 10. Ventana (window) en Spark Streaming

**Pregunta:** Describir con un ejemplo de código la operación de ventana (window) en Spark Streaming.

**Respuesta:** `window(longitudVentana, intervaloDeslizamiento)` define una **ventana deslizante (sliding window)**. `countByValueAndWindow` es la versión **incremental** (añade el lote nuevo y resta el lote que sale), sin volver a contar todo.

```scala
// Contar hashtags de los últimos 10 minutos, actualizando cada 1 segundo
val tagCounts = hashTags.window(Minutes(10), Seconds(1)).countByValue()

// Versión incremental (smart window-based)
val tagCounts = hashtags.countByValueAndWindow(Minutes(10), Seconds(1))
```

---

## 11. Tolerancia a fallos en Spark Streaming

**Pregunta:** Describir cómo Spark Streaming logra tolerancia a fallos con semántica "exactamente una vez".

**Respuesta:** Los RDD recuerdan la secuencia de operaciones que los crearon (**lineage**); los lotes de entrada se replican en memoria de varios nodos; las **particiones perdidas se recalculan** sobre otros workers. Semántica de **"exactamente una vez"** para todas las transformaciones → **sin doble conteo**; el estado no se pierde aunque un nodo falle.

---

## 12. Storm vs Trident vs Spark Streaming

**Pregunta:** Describir la diferencia entre Storm, Trident y Spark Streaming respecto a la semántica de procesamiento.

**Respuesta:**
- **Storm**: reproduce el registro si no es procesado; procesa cada registro **al menos una vez**; el **estado mutable** puede perderse ante un fallo (y puede actualizarse dos veces).
- **Trident**: usa transacciones para actualizar el estado; procesa cada registro **exactamente una vez**; las actualizaciones por transacción son **lentas**.
- **Spark Streaming**: procesamiento **discretizado** (lotes = RDD), semántica **exactamente una vez** mediante lineage; throughput mucho mayor (**670k records/s/nodo** vs Storm 115k vs S4 7.5k).

---

## 13. SparkContext vs StreamingContext

**Pregunta:** Describir con un ejemplo la diferencia entre `SparkContext` y `StreamingContext`.

**Respuesta:** `SparkContext` (`sc`) es el punto de entrada del procesamiento **batch**; `StreamingContext` (`ssc`) es el del procesamiento **en streaming**. El código de las transformaciones es **el mismo** en ambos.

```scala
// Batch — sobre archivo de logs
val tweets = sc.hadoopFile("hdfs://...")
val hashTags = tweets.flatMap(status => getTags(status))
hashTags.saveAsHadoopFile("hdfs://...")

// Streaming — sobre stream en vivo
val tweets = ssc.twitterStream(<Twitter username>, <Twitter password>)
val hashTags = tweets.flatMap(status => getTags(status))
hashTags.saveAsHadoopFiles("hdfs://...")
```

---

## 14. Catalyst (optimizador de Spark SQL)

**Pregunta:** Describir el papel del optimizador Catalyst en Spark SQL.

**Respuesta:** Las operaciones relacionales del DataFrame (`select`, `where`, `groupBy`) construyen un **árbol de sintaxis abstracta (AST)**; **Catalyst** lo optimiza (reglas componibles) para generar un plan de ejecución eficiente. Gracias al esquema del DataFrame, Catalyst identifica columnas y tipos y optimiza las consultas; el plan lógico se analiza y detecta errores de esquema sobre la marcha.

---

## 15. Casos de uso y familias de ML

**Pregunta:** Describir los casos de uso del aprendizaje automático (clasificación, regresión, agrupamiento) y las familias de algoritmos (supervisado/no supervisado).

**Respuesta:**
- **Clasificación** (supervisado): asignar una clase. Ej.: detección de spam, fraude, clasificación de clientes.
- **Regresión** (supervisado): salida **continua**. Ej.: precio de acciones, pronóstico del tiempo.
- **Agrupamiento** (no supervisado): grupos desconocidos de antemano. Ej.: segmentación de clientes, detección de anomalías.

Familias: **supervisado** (árboles de decisión, redes neuronales, vecino más cercano) y **no supervisado** (k-medias, agrupamiento jerárquico, PCA).

