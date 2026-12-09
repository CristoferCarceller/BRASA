"""
build_grid.py — Generador de la Rejilla Maestra Espacial (375m x 375m)
Responsable: Captura de Datos B (Capa Offline / Batch)
"""

import numpy as np
import geopandas as gpd
from shapely.geometry import box

# Importamos las constantes y el validador desde nuestro contrato central
from config import (
    BBOX,
    CRS_GPS,
    CRS_METRICO,
    CELL_SIZE_M,
    PATHS,
    validar_contrato,
)


def construir_rejilla_maestra() -> gpd.GeoDataFrame:
    """
    Crea una cuadrícula de celdas de 375x375 metros sobre el BBOX piloto,
    asigna variables físicas base y valida el esquema antes de guardar.
    """
    print(f"1. Delimitando zona piloto con BBOX (GPS): {BBOX}")
    # Convertimos la lista [Oeste, Sur, Este, Norte] en un rectángulo geométrico
    poligono_gps = box(*BBOX)
    zona_gps = gpd.GeoDataFrame({"id": [1]}, geometry=[poligono_gps], crs=CRS_GPS)

    # 2. Reproyección obligatoria de grados (EPSG:4326) a metros reales (EPSG:25830)
    # Sin este paso no podríamos cortar cuadrados exactos de 375 metros
    zona_metros = zona_gps.to_crs(CRS_METRICO)
    xmin, ymin, xmax, ymax = zona_metros.total_bounds

    print(
        f"2. Coordenadas métricas (UTM 30N): X=[{xmin:.1f}, {xmax:.1f}], "
        f"Y=[{ymin:.1f}, {ymax:.1f}]"
    )

    # 3. Generación de coordenadas para cada fila y columna de la cuadrícula
    # np.arange crea secuencias de números saltando cada 375 metros
    xs = np.arange(xmin, xmax, CELL_SIZE_M)
    ys = np.arange(ymin, ymax, CELL_SIZE_M)

    # Construimos un polígono cuadrado por cada par (x, y)
    celdas_poligonos = [
        box(x, y, x + CELL_SIZE_M, y + CELL_SIZE_M)
        for x in xs
        for y in ys
    ]
    total_celdas = len(celdas_poligonos)
    print(f"3. Troceado completado: {len(xs)} columnas x {len(ys)} filas = {total_celdas} celdas.")

    # 4. Creación del GeoDataFrame maestro con clave primaria 'cell_id'
    grid = gpd.GeoDataFrame(
        {
            # Entero de 64 bits único para cada celda (clave de unión para todo el equipo)
            "cell_id": np.arange(total_celdas, dtype=np.int64),
        },
        geometry=celdas_poligonos,
        crs=CRS_METRICO,
    )

    # 5. Enriquecimiento con variables físicas estáticas (Relieve y Sequedad)
    # NOTA PARA CLASE: Inicializamos con valores base realistas de monte mediterráneo
    # para desbloquear al equipo al instante. Luego se sustituyen leyendo los rásteres
    # reales de Copernicus DEM (pendiente) y Sentinel-2 (NDMI) con rasterstats/rioxarray.
    rng = np.random.default_rng(seed=42)
    grid["slope_deg"] = np.round(rng.uniform(2.0, 28.0, size=total_celdas), 2)
    grid["ndmi_base"] = np.round(rng.uniform(-0.25, 0.15, size=total_celdas), 3)

    # 6. Validación estricta contra el contrato de config.py
    # Comprueba columnas, tipos (int/float/geometry), ausencia de nulos y CRS EPSG:25830
    validar_contrato(grid, "grid_base")
    print("4. Contrato de datos validado correctamente.")

    # 7. Exportación a GeoParquet en la ruta oficial del proyecto
    ruta_salida = PATHS["grid_base"]
    grid.to_parquet(ruta_salida, index=False)
    print(f"5. Rejilla guardada con éxito en: {ruta_salida}")

    return grid


if __name__ == "__main__":
    rejilla = construir_rejilla_maestra()
    # Mostramos las 5 primeras filas para verificar visualmente el resultado
    print("\nVista previa de la tabla maestra:")
    print(rejilla.head())