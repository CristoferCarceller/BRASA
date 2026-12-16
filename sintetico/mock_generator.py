"""
mock_generator.py — Desbloqueo inmediato para ML, Routing y Frontend
Genera grid_base, historico_incendio y stream_snapshot cumpliendo config.py
con propagación física simulada (no ruido aleatorio).
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

from config import (
    BBOX,
    CRS_GPS,
    CRS_METRICO,
    CELL_SIZE_M,
    PATHS,
    validar_contrato,
)


def generar_datos_desbloqueo():
    print("Generando entorno sintético coherente bajo contrato config.py...")

    # 1. Crear grid_base en EPSG:25830
    zona_gps = gpd.GeoDataFrame(geometry=[box(*BBOX)], crs=CRS_GPS)
    xmin, ymin, xmax, ymax = zona_gps.to_crs(CRS_METRICO).total_bounds

    xs = np.arange(xmin, xmax, CELL_SIZE_M)
    ys = np.arange(ymin, ymax, CELL_SIZE_M)
    celdas = [box(x, y, x + CELL_SIZE_M, y + CELL_SIZE_M) for x in xs for y in ys]

    rng = np.random.default_rng(seed=42)
    n_celdas = len(celdas)

    grid = gpd.GeoDataFrame(
        {
            "cell_id": np.arange(n_celdas, dtype=np.int64),
            "slope_deg": np.round(rng.uniform(3.0, 25.0, size=n_celdas), 2),
            "ndmi_base": np.round(rng.uniform(-0.25, 0.10, size=n_celdas), 3),
        },
        geometry=celdas,
        crs=CRS_METRICO,
    )
    validar_contrato(grid, "grid_base")
    grid.to_parquet(PATHS["grid_base"], index=False)

    # Extraer centroides en metros para simular propagación física real
    cx = grid.geometry.centroid.x.to_numpy()
    cy = grid.geometry.centroid.y.to_numpy()

    # 2. Simular 24 horas de incendio avanzando de SO a NE (viento constante)
    horas = pd.date_range("2022-08-15 00:00:00", periods=24, freq="1h", tz="UTC")
    registros = []
    fuego_por_hora = {}

    for h, ts in enumerate(horas):
        # El centro del incendio se desplaza hacia el noreste cada hora
        foco_x = xmin + (xmax - xmin) * (0.25 + 0.02 * h)
        foco_y = ymin + (ymax - ymin) * (0.25 + 0.02 * h)
        radio_fuego = 1100.0 + 75.0 * h

        dist = np.hypot(cx - foco_x, cy - foco_y)
        activo = (dist <= radio_fuego).astype(np.int64)
        fuego_por_hora[h] = activo

        frp = np.where(activo == 1, rng.uniform(20.0, 110.0, size=n_celdas), 0.0)

        df_h = pd.DataFrame(
            {
                "cell_id": grid["cell_id"].to_numpy(),
                "timestamp": ts,
                "active_fire": activo,
                "frp": np.round(frp, 2),
                "wind_u": np.full(n_celdas, 6.5, dtype=np.float64),  # Viento hacia el Este
                "wind_v": np.full(n_celdas, 5.2, dtype=np.float64),  # Viento hacia el Norte
                "slope_deg": grid["slope_deg"].to_numpy(),
                "ndmi_base": grid["ndmi_base"].to_numpy(),
            }
        )
        registros.append(df_h)

    # Asignar etiqueta real target_burn_3h mirando 3 horas hacia adelante
    for h in range(21):
        registros[h]["target_burn_3h"] = fuego_por_hora[h + 3]

    historico = pd.concat(registros[:21], ignore_index=True)
    validar_contrato(historico, "historico_train")
    historico.to_parquet(PATHS["historico_train"], index=False)

    # 3. Exportar la hora 12 como snapshot actual para Streaming / Routing
    snap = registros[12].copy()
    snap["wind_gusts"] = 12.4
    # Simular humo desplazado al noreste del fuego
    snap["pm25_surface"] = np.where(
        snap["active_fire"] == 1,
        240.0,
        np.clip(300.0 - 0.04 * np.hypot(cx - (xmin + (xmax - xmin) * 0.55), cy - (ymin + (ymax - ymin) * 0.55)), 12.0, 220.0),
    )
    snap = snap[
        ["cell_id", "timestamp", "active_fire", "frp", "wind_u", "wind_v", "wind_gusts", "pm25_surface"]
    ]
    validar_contrato(snap, "stream_snapshot")
    snap.to_parquet(PATHS["stream_latest"], index=False)

    print("Archivos listos y validados:")
    print(f" - {PATHS['grid_base']}")
    print(f" - {PATHS['historico_train']}")
    print(f" - {PATHS['stream_latest']}")


if __name__ == "__main__":
    generar_datos_desbloqueo()