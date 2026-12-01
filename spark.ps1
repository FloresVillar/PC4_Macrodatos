# spark.ps1 - recetas para correr las tareas de la PC4 ADINELSA (Spark 3.3.2).
# Uso: .\spark.ps1 <tarea>
# Ejecutar en PowerShell nativa de Windows, con C:\spark\bin en el Path.
#
# Cada tarea corre su .scala con spark-shell -i y guarda la salida en un .txt.
#   .\spark.ps1 help
#   .\spark.ps1 preparacion      -> 01_preparacion_datos.scala
#   .\spark.ps1 clasificacion    -> 02_clasificacion.scala
#   .\spark.ps1 regresion        -> 03_regresion.scala
#   .\spark.ps1 kmeans           -> 04_kmeans.scala

param(
    [Parameter(Position = 0)]
    [string]$Target = "help"
)

$DriverMemory = "4g"

# tarea -> { Script = archivo .scala; Salida = archivo .txt; Desc = texto para help }
$Recetas = [ordered]@{
    "preparacion"   = @{ Script = "01_preparacion_datos.scala"; Salida = "salida_01_preparacion.txt";   Desc = "Carga + limpieza + etiqueta + split (conteos inicial y final)" }
    "clasificacion" = @{ Script = "02_clasificacion.scala";     Salida = "salida_02_clasificacion.txt"; Desc = "Clasificacion: Decision Tree, Random Forest y Logistica multiclase + GridSearch" }
    "regresion"     = @{ Script = "03_regresion.scala";         Salida = "salida_03_regresion.txt";     Desc = "Regresion: Decision Tree, Lineal y Random Forest + GridSearch" }
    "kmeans"        = @{ Script = "04_kmeans.scala";            Salida = "salida_04_kmeans.txt";        Desc = "Agrupamiento K-Means (K=2..5) con Silhouette y WSSSE" }
}

function Show-Help {
    Write-Host "Tareas disponibles:" -ForegroundColor Cyan
    Write-Host "  help"
    Write-Host "      Muestra esta ayuda (default)"
    foreach ($nombre in $Recetas.Keys) {
        Write-Host "  $nombre"
        Write-Host "      $($Recetas[$nombre].Desc)"
    }
    Write-Host ""
    Write-Host "Ejemplo: .\spark.ps1 clasificacion" -ForegroundColor DarkGray
}

function Invoke-Tarea([string]$Nombre) {
    if (-not (Get-Command spark-shell -ErrorAction SilentlyContinue)) {
        Write-Host "No se encontro spark-shell - agrega C:\spark\bin al Path y abre una PowerShell nueva." -ForegroundColor Red
        return
    }
    $script = Join-Path $PSScriptRoot $Recetas[$Nombre].Script
    if (-not (Test-Path $script)) {
        Write-Host "No se encontro $script" -ForegroundColor Red
        return
    }
    $salida = Join-Path $PSScriptRoot $Recetas[$Nombre].Salida

    # Los .scala leen ConsumoEnergiaADINELSA202303.csv con ruta relativa: hay que estar en la carpeta
    Push-Location $PSScriptRoot

    Write-Host "Ejecutando $($Recetas[$Nombre].Script) en spark-shell ..." -ForegroundColor Cyan
    # 2>&1 junta stderr con stdout para que el .txt guarde todo (banner + resultados + logs)
    spark-shell --driver-memory $DriverMemory -i $script 2>&1 | Out-File -FilePath $salida -Encoding utf8

    Write-Host ""
    Write-Host "--- Salida guardada en $($Recetas[$Nombre].Salida) ---" -ForegroundColor Cyan
    Get-Content $salida -Encoding UTF8

    Pop-Location
}

$tarea = $Target.ToLower()
if ($tarea -eq "help") {
    Show-Help
} elseif ($Recetas.Keys | Where-Object { $_.ToLower() -eq $tarea }) {
    # Se acepta escribirlo en mayusculas o minusculas
    Invoke-Tarea ($Recetas.Keys | Where-Object { $_.ToLower() -eq $tarea })
} else {
    Write-Host "Tarea desconocida: $Target" -ForegroundColor Red
    Show-Help
}
