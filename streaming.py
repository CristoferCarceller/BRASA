"""Grid-aware entry point for the streaming pipeline."""

import geopandas as gpd

from config import PATHS, validar_contrato


def cargar_rejilla() -> gpd.GeoDataFrame:
    """Load and validate the master grid before starting the stream."""
    grid_path = PATHS["grid_base"]
    if not grid_path.is_file():
        raise FileNotFoundError(
            f"No existe la rejilla maestra en {grid_path}. Ejecuta build_grid.py primero."
        )

    grid = gpd.read_parquet(grid_path)
    validar_contrato(grid, "grid_base")
    return grid


def procesar_streaming(grid: gpd.GeoDataFrame) -> None:
    """Streaming stages to implement once the upstream ingestion contract is defined."""
    if grid.empty:
        raise ValueError("La rejilla maestra no contiene celdas.")

    raise NotImplementedError(
        "TODO: definir el consumidor de la ingesta, asignar observaciones a cell_id "
        "usando la rejilla y publicar el stream_snapshot en Redpanda."
    )


def main() -> None:
    grid = cargar_rejilla()
    procesar_streaming(grid)


if __name__ == "__main__":
    main()
