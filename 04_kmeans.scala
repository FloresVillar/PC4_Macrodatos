// ============================================================================
// PC4 ADINELSA — Tarea 4: agrupamiento no supervisado (K-Means)
// Ejecutar: spark-shell --driver-memory 4g -i 04_kmeans.scala
// ============================================================================

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
import org.apache.spark.ml.clustering.{KMeans, KMeansModel}
import org.apache.spark.ml.evaluation.ClusteringEvaluator

val spark = SparkSession.builder().appName("CC531_PC4_04_kmeans").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
import spark.implicits._

// --- Preparación (misma de la tarea 1) ---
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
