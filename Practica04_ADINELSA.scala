import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.feature.{StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, RandomForestClassifier, LogisticRegression, LogisticRegressionModel}
import org.apache.spark.ml.regression.{DecisionTreeRegressor, LinearRegression, LinearRegressionModel, RandomForestRegressor}
import org.apache.spark.ml.clustering.{KMeans, KMeansModel}
import org.apache.spark.ml.evaluation.{MulticlassClassificationEvaluator, RegressionEvaluator, ClusteringEvaluator}
import org.apache.spark.ml.tuning.{ParamGridBuilder, CrossValidator, CrossValidatorModel}

object Practica04_ADINELSA {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("CC531_Practica04_ADINELSA")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    import spark.implicits._

    // 1. CARGA Y LIMPIEZA DE DATOS
    val rawDf = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("ConsumoEnergiaADINELSA202303.csv")

    println(s"Registros iniciales: ${rawDf.count()}")

    val cleanDf = rawDf
      .na.drop()
      .filter($"MONTO_SOLES" >= 0 && $"CONSUMO_KW" >= 0 && $"POTENCIA_CONTRATADA" > 0)
      .dropDuplicates("UUID")
      .filter($"CONSUMO_KW" <= 1500.0 && $"MONTO_SOLES" <= 5000.0)
      .drop("FECHA_CORTE", "PERIODO_FACTURACION", "UUID", "UBIGEO", "PROVINCIA", "DISTRITO", "LOCALIDAD")
      .withColumn("TARIFA_CLEAN",
        when($"TARIFA".isin("BT5B", "BT8", "BT6"), $"TARIFA").otherwise("OTRAS")
      )

    println(s"Registros despues de limpieza: ${cleanDf.count()}")

    // 2. ETIQUETA CLASIFICACION Y DIVISION TRAIN/TEST
    val dfModels = cleanDf.withColumn("label_class",
      when($"CONSUMO_KW" <= 5.0, 0.0)
        .when($"CONSUMO_KW" <= 30.0, 1.0)
        .otherwise(2.0)
    )

    val Array(trainData, testData) = dfModels.randomSplit(Array(0.8, 0.2), seed = 42L)
    trainData.cache()
    testData.cache()

    // 3. PIPELINE BASE (StringIndexer + OneHotEncoder)
    val depIndexer = new StringIndexer().setInputCol("DEPARTAMENTO").setOutputCol("DEP_IDX").setHandleInvalid("keep")
    val tarifaIndexer = new StringIndexer().setInputCol("TARIFA_CLEAN").setOutputCol("TARIFA_IDX").setHandleInvalid("keep")
    val ohe = new OneHotEncoder().setInputCols(Array("DEP_IDX", "TARIFA_IDX")).setOutputCols(Array("DEP_OHE", "TARIFA_OHE"))

    // =========================================================================
    // BLOQUE A: CLASIFICACION MULTICLASE
    // =========================================================================
    println("\n==================== MODELOS DE CLASIFICACION ====================")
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

    val dtClass = new DecisionTreeClassifier().setLabelCol("label_class").setFeaturesCol("features")
    val pipeDTClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, dtClass))
    val gridDTClass = new ParamGridBuilder().addGrid(dtClass.maxDepth, Array(3, 6)).addGrid(dtClass.impurity, Array("gini", "entropy")).build()
    val modelDTClass = new CrossValidator().setEstimator(pipeDTClass).setEvaluator(evalF1).setEstimatorParamMaps(gridDTClass).setNumFolds(2).fit(trainData)
    evaluarClasificacion("Decision Tree Classifier", modelDTClass)

    val rfClass = new RandomForestClassifier().setLabelCol("label_class").setFeaturesCol("features").setSeed(42L)
    val pipeRFClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, rfClass))
    val gridRFClass = new ParamGridBuilder().addGrid(rfClass.numTrees, Array(10, 20)).addGrid(rfClass.maxDepth, Array(4, 6)).build()
    val modelRFClass = new CrossValidator().setEstimator(pipeRFClass).setEvaluator(evalF1).setEstimatorParamMaps(gridRFClass).setNumFolds(2).fit(trainData)
    evaluarClasificacion("Random Forest Classifier", modelRFClass)

    val lrClass = new LogisticRegression().setLabelCol("label_class").setFeaturesCol("features").setFamily("multinomial")
    val pipeLRClass = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerClass, scalerClass, lrClass))
    val gridLRClass = new ParamGridBuilder().addGrid(lrClass.regParam, Array(0.01, 0.1)).addGrid(lrClass.maxIter, Array(25, 50)).build()
    val modelLRClass = new CrossValidator().setEstimator(pipeLRClass).setEvaluator(evalF1).setEstimatorParamMaps(gridLRClass).setNumFolds(2).fit(trainData)
    evaluarClasificacion("Multiclass Logistic Reg.", modelLRClass)

    val bestLRClassStage = modelLRClass.bestModel.asInstanceOf[PipelineModel].stages.last.asInstanceOf[LogisticRegressionModel]
    println(s"  -> ObjectiveHistory LR Multiclase: ${bestLRClassStage.summary.objectiveHistory.map(v => f"$v%.5f").mkString(", ")}")

    // =========================================================================
    // BLOQUE B: REGRESION (Prediccion de MONTO_SOLES)
    // =========================================================================
    println("\n==================== MODELOS DE REGRESION ====================")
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

    val dtReg = new DecisionTreeRegressor().setLabelCol("MONTO_SOLES").setFeaturesCol("features")
    val pipeDTReg = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerReg, scalerReg, dtReg))
    val gridDTReg = new ParamGridBuilder().addGrid(dtReg.maxDepth, Array(4, 7)).build()
    val modelDTReg = new CrossValidator().setEstimator(pipeDTReg).setEvaluator(evalRMSE).setEstimatorParamMaps(gridDTReg).setNumFolds(2).fit(trainData)
    evaluarRegresion("Decision Tree Regressor", modelDTReg)

    val linReg = new LinearRegression().setLabelCol("MONTO_SOLES").setFeaturesCol("features").setSolver("l-bfgs")
    val pipeLinReg = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerReg, scalerReg, linReg))
    val gridLinReg = new ParamGridBuilder().addGrid(linReg.regParam, Array(0.01, 0.1)).addGrid(linReg.elasticNetParam, Array(0.0, 0.5)).build()
    val modelLinReg = new CrossValidator().setEstimator(pipeLinReg).setEvaluator(evalRMSE).setEstimatorParamMaps(gridLinReg).setNumFolds(2).fit(trainData)
    evaluarRegresion("Linear Regression", modelLinReg)

    val bestLinRegStage = modelLinReg.bestModel.asInstanceOf[PipelineModel].stages.last.asInstanceOf[LinearRegressionModel]
    println(s"  -> ObjectiveHistory Linear Reg.: ${bestLinRegStage.summary.objectiveHistory.map(v => f"$v%.5f").mkString(", ")}")

    val rfReg = new RandomForestRegressor().setLabelCol("MONTO_SOLES").setFeaturesCol("features").setSeed(42L)
    val pipeRFReg = new Pipeline().setStages(Array(depIndexer, tarifaIndexer, ohe, assemblerReg, scalerReg, rfReg))
    val gridRFReg = new ParamGridBuilder().addGrid(rfReg.numTrees, Array(10, 20)).addGrid(rfReg.maxDepth, Array(4, 6)).build()
    val modelRFReg = new CrossValidator().setEstimator(pipeRFReg).setEvaluator(evalRMSE).setEstimatorParamMaps(gridRFReg).setNumFolds(2).fit(trainData)
    evaluarRegresion("Random Forest Regressor", modelRFReg)

    // =========================================================================
    // BLOQUE C: AGRUPAMIENTO (K-MEANS)
    // =========================================================================
    println("\n==================== MODELO DE AGRUPAMIENTO (K-MEANS) ====================")
    val assemblerClust = new VectorAssembler().setInputCols(Array("CONSUMO_KW", "POTENCIA_CONTRATADA", "MONTO_SOLES")).setOutputCol("rawFeaturesClust")
    val scalerClust = new StandardScaler().setInputCol("rawFeaturesClust").setOutputCol("features").setWithStd(true).setWithMean(true)

    val prepClustPipe = new Pipeline().setStages(Array(assemblerClust, scalerClust)).fit(cleanDf)
    val dataClust = prepClustPipe.transform(cleanDf).cache()
    val clustEval = new ClusteringEvaluator().setFeaturesCol("features").setMetricName("silhouette")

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

    // =========================================================================
    // BLOQUE D: EJEMPLOS DE PRUEBA POST-ENTRENAMIENTO
    // =========================================================================
    println("\n==================== EJEMPLOS DE PRUEBA (TEST) ====================")
    val sampleTest = testData.limit(8)

    println("--- Prueba Clasificacion (Random Forest) ---")
    modelRFClass.transform(sampleTest).select("DEPARTAMENTO", "TARIFA_CLEAN", "POTENCIA_CONTRATADA", "CONSUMO_KW", "label_class", "prediction").show(false)

    println("--- Prueba Regresion (Random Forest Regressor) ---")
    modelRFReg.transform(sampleTest).select("DEPARTAMENTO", "TARIFA_CLEAN", "CONSUMO_KW", "POTENCIA_CONTRATADA", "MONTO_SOLES", "prediction").show(false)

    println("--- Prueba Agrupamiento (K-Means) ---")
    bestKMeansModel.transform(prepClustPipe.transform(sampleTest)).select("DEPARTAMENTO", "TARIFA_CLEAN", "CONSUMO_KW", "POTENCIA_CONTRATADA", "MONTO_SOLES", "prediction").show(false)

    spark.stop()
  }
}

Practica04_ADINELSA.main(Array())
System.exit(0)