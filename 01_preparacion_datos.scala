// ============================================================================
// PC4 ADINELSA — Tarea 1: carga y limpieza de datos
// Ejecutar: spark-shell --driver-memory 4g -i 01_preparacion_datos.scala
// ============================================================================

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
