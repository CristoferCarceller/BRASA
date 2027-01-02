"""Descarga de datos reales para las capas base y meteorológica del proyecto."""

from io import StringIO
from math import cos, radians
from typing import Any, Dict, Iterable, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from api_connexions import request_api
from config import (
    CELL_SIZE_M,
    CRS_GPS,
    OPEN_METEO_VARS,
    PATHS,
    validar_contrato,
)


def transformar_coordenadas(
    x: Any,
    y: Any,
    crs_origen: str,
    crs_destino: str = CRS_GPS,
) -> Tuple[Any, Any]:
    """Transforma coordenadas x/y entre CRS, admitiendo escalares o arrays."""
    transformador = Transformer.from_crs(
        crs_origen, crs_destino, always_xy=True
    )
    return transformador.transform(x, y)


def _leer_grid(
    grid: Optional[gpd.GeoDataFrame] = None,
) -> gpd.GeoDataFrame:
    if grid is None:
        grid = gpd.read_parquet(PATHS["grid_base"])
    if grid.empty:
        raise ValueError("La rejilla no contiene celdas para consultar.")
    if grid.crs is None:
        raise ValueError("La rejilla debe declarar su CRS para transformar coordenadas.")
    if "cell_id" not in grid.columns or "geometry" not in grid.columns:
        raise ValueError("La rejilla debe contener las columnas 'cell_id' y 'geometry'.")
    return grid


def _parsear_aai_grid(contenido: bytes) -> Tuple[np.ndarray, Dict[str, float]]:
    try:
        lineas = contenido.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("OpenTopography no devolvió un AAIGrid ASCII válido.") from error

    cabecera: Dict[str, float] = {}
    indice_datos = 0
    while indice_datos < len(lineas) and len(cabecera) < 6:
        partes = lineas[indice_datos].split()
        indice_datos += 1
        if len(partes) != 2:
            raise ValueError("Cabecera AAIGrid incompleta o con formato no válido.")
        cabecera[partes[0].lower()] = float(partes[1])

    requeridos = {"ncols", "nrows", "cellsize", "nodata_value"}
    if not requeridos.issubset(cabecera):
        raise ValueError(f"Faltan campos en la cabecera AAIGrid: {requeridos - set(cabecera)}")
    if "xllcorner" not in cabecera and "xllcenter" not in cabecera:
        raise ValueError("La cabecera AAIGrid debe incluir xllcorner o xllcenter.")
    if "yllcorner" not in cabecera and "yllcenter" not in cabecera:
        raise ValueError("La cabecera AAIGrid debe incluir yllcorner o yllcenter.")

    try:
        elevacion = np.loadtxt(StringIO("\n".join(lineas[indice_datos:])))
        elevacion = np.asarray(elevacion, dtype=np.float64).reshape(
            int(cabecera["nrows"]), int(cabecera["ncols"])
        )
    except (ValueError, OSError) as error:
        raise ValueError("Los valores de elevación AAIGrid no tienen el tamaño esperado.") from error

    if "xllcorner" not in cabecera:
        cabecera["xllcorner"] = cabecera["xllcenter"] - cabecera["cellsize"] / 2
    if "yllcorner" not in cabecera:
        cabecera["yllcorner"] = cabecera["yllcenter"] - cabecera["cellsize"] / 2
    return elevacion, cabecera


def obtener_pendientes(
    grid: Optional[gpd.GeoDataFrame] = None,
) -> gpd.GeoDataFrame:
    """Descarga el DEM COP30 y calcula una pendiente por centro de celda, en grados."""
    rejilla = _leer_grid(grid).copy()
    centroides = rejilla.geometry.centroid
    longitudes, latitudes = transformar_coordenadas(
        centroides.x.to_numpy(),
        centroides.y.to_numpy(),
        str(rejilla.crs),
        CRS_GPS,
    )
    margen_latitud = 2 * CELL_SIZE_M / 111_320
    margen_longitud = margen_latitud / cos(radians(float(np.mean(latitudes))))
    dem = request_api(
        "topography",
        "API/globaldem",
        params={
            "demtype": "COP30",
            "south": float(np.min(latitudes) - margen_latitud),
            "north": float(np.max(latitudes) + margen_latitud),
            "west": float(np.min(longitudes) - margen_longitud),
            "east": float(np.max(longitudes) + margen_longitud),
            "outputFormat": "AAIGrid",
        },
        api_key_location="query",
        api_key_parameter="API_Key",
        response_format="content",
    )
    elevacion, cabecera = _parsear_aai_grid(dem)
    nodata = cabecera["nodata_value"]
    if np.any(~np.isfinite(elevacion)) or np.any(elevacion == nodata):
        raise ValueError("El DEM contiene valores NoData; no se puede calcular la pendiente completa.")

    resolucion = cabecera["cellsize"]
    latitud_media = cabecera["yllcorner"] + cabecera["nrows"] * resolucion / 2
    metros_y = resolucion * 111_320
    metros_x = metros_y * cos(radians(latitud_media))
    gradiente_y, gradiente_x = np.gradient(elevacion, metros_y, metros_x)
    pendiente = np.degrees(np.arctan(np.hypot(gradiente_x, gradiente_y)))

    columnas = np.floor(
        (longitudes - cabecera["xllcorner"]) / resolucion
    ).astype(int)
    filas = np.floor(
        (cabecera["yllcorner"] + cabecera["nrows"] * resolucion - latitudes)
        / resolucion
    ).astype(int)
    dentro = (
        (filas >= 0)
        & (filas < pendiente.shape[0])
        & (columnas >= 0)
        & (columnas < pendiente.shape[1])
    )
    if not np.all(dentro):
        raise ValueError("El DEM descargado no cubre todos los centroides de la rejilla.")

    rejilla["slope_deg"] = pendiente[filas, columnas]
    return rejilla


def _normalizar_respuesta_meteo(respuesta: Any, cantidad_puntos: int) -> Iterable[Dict[str, Any]]:
    if isinstance(respuesta, dict):
        if cantidad_puntos != 1:
            raise ValueError("Open-Meteo devolvió un objeto para una petición de varios puntos.")
        return [respuesta]
    if isinstance(respuesta, list) and len(respuesta) == cantidad_puntos:
        return respuesta
    raise ValueError("La respuesta de Open-Meteo no coincide con los puntos solicitados.")


def obtener_meteorologia(
    grid: Optional[gpd.GeoDataFrame] = None,
    *,
    tamano_lote: int = 100,
) -> pd.DataFrame:
    """Descarga series horarias Open-Meteo para los centroides de la rejilla."""
    if tamano_lote < 1:
        raise ValueError("tamano_lote debe ser mayor que cero.")
    rejilla = _leer_grid(grid)
    centroides = rejilla.geometry.centroid
    longitudes, latitudes = transformar_coordenadas(
        centroides.x.to_numpy(),
        centroides.y.to_numpy(),
        str(rejilla.crs),
        CRS_GPS,
    )
    cell_ids = rejilla["cell_id"].to_numpy()
    filas = []

    for inicio in range(0, len(rejilla), tamano_lote):
        fin = min(inicio + tamano_lote, len(rejilla))
        ids_lote = cell_ids[inicio:fin]
        latitudes_lote = latitudes[inicio:fin]
        longitudes_lote = longitudes[inicio:fin]
        respuesta = request_api(
            "open_meteo",
            "v1/forecast",
            params={
                "latitude": ",".join(f"{valor:.6f}" for valor in latitudes_lote),
                "longitude": ",".join(f"{valor:.6f}" for valor in longitudes_lote),
                "hourly": ",".join(OPEN_METEO_VARS),
                "timezone": "UTC",
                "forecast_days": 1,
            },
        )
        puntos = _normalizar_respuesta_meteo(respuesta, len(ids_lote))

        for cell_id, punto in zip(ids_lote, puntos):
            hourly = punto.get("hourly")
            if not isinstance(hourly, dict) or "time" not in hourly:
                raise ValueError("La respuesta de Open-Meteo no contiene datos horarios.")
            columnas_requeridas = set(OPEN_METEO_VARS)
            faltantes = columnas_requeridas - set(hourly)
            if faltantes:
                raise ValueError(f"Faltan variables horarias de Open-Meteo: {faltantes}")

            timestamps = pd.to_datetime(hourly["time"], utc=True)
            velocidad = np.asarray(hourly["wind_speed_80m"], dtype=np.float64)
            direccion = np.radians(
                np.asarray(hourly["wind_direction_80m"], dtype=np.float64)
            )
            for indice, timestamp in enumerate(timestamps):
                filas.append(
                    {
                        "cell_id": cell_id,
                        "timestamp": timestamp,
                        "wind_u": -velocidad[indice] * np.sin(direccion[indice]),
                        "wind_v": -velocidad[indice] * np.cos(direccion[indice]),
                        "wind_gusts": hourly["wind_gusts_10m"][indice],
                        "temperature_2m": hourly["temperature_2m"][indice],
                        "dewpoint_2m": hourly["dewpoint_2m"][indice],
                        "precipitation": hourly["precipitation"][indice],
                    }
                )

    return pd.DataFrame(filas)


def recopilar_datos_base(
    grid: Optional[gpd.GeoDataFrame] = None,
) -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Obtiene la rejilla con pendientes reales y sus series meteorológicas."""
    rejilla_con_pendientes = obtener_pendientes(grid)
    meteorologia = obtener_meteorologia(rejilla_con_pendientes)
    validar_contrato(rejilla_con_pendientes, "grid_base")
    return rejilla_con_pendientes, meteorologia
