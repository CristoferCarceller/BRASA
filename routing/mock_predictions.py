"""
mock_predictions.py — Predicciones FALSAS que cumplen el contrato "ml_predictions".
SOLO para desarrollar el routing mientras el equipo de ML no entrega las reales.
Salida: data/outputs/predicciones_ml_mock.parquet (NO toca PATHS["ml_predictions"]).
Requiere antes: python build_grid.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd

from config import FORECAST_HORIZONS_H, OUTPUT_DIR, PATHS, validar_contrato

MOCK_PATH = OUTPUT_DIR / "predicciones_ml_mock.parquet"


def main() -> None:
    grid = gpd.read_parquet(PATHS["grid_base"])
    c = grid.geometry.centroid
    x, y = c.x.to_numpy(), c.y.to_numpy()
    x0, y0 = np.median(x), np.median(y)  # foco sintético en el centro del bbox

    rng = np.random.default_rng(0)
    frames = []
    for h in FORECAST_HORIZONS_H:
        # El frente avanza hacia el este (viento de poniente) y crece con el horizonte
        cx, cy = x0 + 1200 * h, y0 + 300 * h
        d = np.hypot(x - cx, (y - cy) * 1.6)
        r_fuego = 1500 + 1000 * h
        r_humo = 2.5 * r_fuego

        prob = np.exp(-((d / r_fuego) ** 2)) + rng.normal(0, 0.01, len(d))
        pm25 = 450 * np.exp(-((d / r_humo) ** 2)) + rng.normal(0, 3, len(d))

        frames.append(
            pd.DataFrame(
                {
                    "cell_id": grid["cell_id"].to_numpy(dtype="int64"),
                    "horizon_h": np.int64(h),
                    "prob_fuego": np.clip(prob, 0.0, 1.0),
                    "pm25_pred": np.clip(pm25, 0.0, None),
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    validar_contrato(df, "ml_predictions")
    df.to_parquet(MOCK_PATH, index=False)
    print(f"Guardado {len(df):,} filas en {MOCK_PATH}")
    print(df.groupby("horizon_h")[["prob_fuego", "pm25_pred"]].max())


if __name__ == "__main__":
    main()
