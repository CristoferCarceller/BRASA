# Reconstrucción de Captura B (Batch)

Estos scripts reconstruyen los dos artefactos de Captura B usando los datos fuente ya descargados. No modifican `build_grid.py`, `config.py` ni escriben por defecto en `data/processed`: la ruta de salida debe indicarse explícitamente.

## Requisitos

Instalar las dependencias del proyecto en el entorno Python. Los scripts usan GeoPandas, Shapely, PyProj, NumPy, Pandas, netCDF4 y PyArrow.

## 1. Rejilla maestra

Entradas:
- NetCDF Copernicus DEM GLO-30 (variable `DEM`, píxel 30 m).
- NetCDF Sentinel-2 filtrado (variable `ndmi`).
- BBOX, tamaño de celda y contrato definidos en `config.py`.

Ejemplo PowerShell (ajusta las rutas a donde tengas los NetCDF):

```powershell
python .\scripts\build_grid_real.py --dem "RUTA\dem\openEO.nc" --ndmi "RUTA\ndmi\openEO.nc" --output "$env:TEMP\brasa_repro_test\grid_base.parquet"
```

La pendiente se deriva con gradiente sobre el DEM y se agrega como media por celda. El NDMI se agrega como media por celda. Los centros de píxel se transforman de EPSG:32630 a EPSG:25830.

## 2. Histórico horario

Entradas:
- CSV originales NASA FIRMS VIIRS NOAA-20 y Suomi-NPP.
- JSON de Open-Meteo Archive con 25 ubicaciones y series horarias.
- Rejilla maestra reconstruida.

Ejemplo PowerShell:

```powershell
python .\scripts\build_historico.py --grid "$env:TEMP\brasa_repro_test\grid_base.parquet" --firms-dir "RUTA\CSV_VIIRS" --weather-json "RUTA\open_meteo_20220815_20220820_25puntos.json" --output "$env:TEMP\brasa_repro_test\historico_incendio.parquet"
```

Las detecciones se asignan espacialmente a celdas, se agregan por hora y celda (FRP máxima), y se combinan con la serie meteorológica del punto Open-Meteo más cercano al centroide. Las componentes de viento se convierten de km/h y dirección meteorológica a m/s (`wind_u`, `wind_v`). Se excluyen las últimas tres horas para disponer de la ventana futura T+3.

## Limitaciones metodológicas

- `target_burn_3h` representa una detección VIIRS en las tres horas siguientes, no una ignición confirmada. La ausencia de detección no demuestra ausencia de fuego.
- Open-Meteo aporta puntos de modelo de escala aproximada kilométrica; asignarlos a celdas de 375 m no crea observaciones meteorológicas independientes a esa resolución.
- Copernicus GLO-30 es un DSM, por lo que la pendiente puede verse influida por vegetación y edificios.
- Los scripts necesitan los ficheros fuente originales; no descargan datos ni usan credenciales.

## Validación realizada

La ejecución de prueba se realizó en una carpeta temporal, sin sobrescribir los Parquet oficiales. La rejilla reconstruida tuvo 5.396 celdas y coincidió exactamente en `cell_id`, `slope_deg` y `ndmi_base`. El histórico tuvo 760.836 filas y coincidencia exacta de valores en las diez columnas, incluida la etiqueta objetivo. Las diferencias de tipo entero entre algunas columnas (`int64` frente a `int8`) no afectan a sus valores.
