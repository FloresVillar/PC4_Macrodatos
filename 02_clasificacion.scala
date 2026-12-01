// ============================================================================
// PC4 ADINELSA — Tarea 2: clasificación multiclase
// Modelos: Decision Tree, Random Forest, Regresión Logística multiclase
// Ejecutar: spark-shell --driver-memory 4g -i 02_clasificacion.scala
// ============================================================================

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
