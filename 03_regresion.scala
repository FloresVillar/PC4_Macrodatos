// ============================================================================
// PC4 ADINELSA — Tarea 3: regresión
// Modelos: Decision Tree Regressor, Linear Regression, Random Forest Regressor
// Ejecutar: spark-shell --driver-memory 4g -i 03_regresion.scala
// ============================================================================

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

// --- Preparación (misma de la tarea 1) ---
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
