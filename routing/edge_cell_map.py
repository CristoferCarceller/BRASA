"""
edge_cell_map.py — Cruce tramos de carretera x celdas de 375 m (contrato "edge_cell_map").
Rol: Grafos y Routing. Salida: PATHS["edge_cell_map"]
Columnas: u, v, key, cell_id, length_m

Necesita antes:
  - PATHS["road_graph"]  (python routing/build_graph.py)
  - PATHS["grid_base"]   (lo genera Captura B / Datos Geoespaciales)

Ejecutar desde la raíz del repo:  python routing/edge_cell_map.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import osmnx as ox

from config import CRS_METRICO, PATHS, validar_contrato


def main() -> None:
    if not PATHS["grid_base"].exists():
        raise SystemExit(f"Falta {PATHS['grid_base']}: lo genera el responsable de datos (Captura B).")

    grid = gpd.read_parquet(PATHS["grid_base"])[["cell_id", "geometry"]]
    # Al leer un parquet el CRS vuelve como objeto PROJJSON: se compara con pyproj, no con str()
    if grid.crs is None or not grid.crs.equals(CRS_METRICO):
        raise SystemExit(f"grid_base debe estar en {CRS_METRICO}, está en EPSG:{grid.crs.to_epsg() if grid.crs else None}")

    G = ox.load_graphml(PATHS["road_graph"])
    edges = ox.graph_to_gdfs(G, nodes=False).to_crs(CRS_METRICO).reset_index()
    edges = edges[["u", "v", "key", "geometry"]]

    # Trocea cada tramo por celda y mide la longitud dentro de cada una
    pieces = gpd.overlay(edges, grid, how="intersection", keep_geom_type=True)
    pieces["length_m"] = pieces.geometry.length

    # Un tramo puede entrar varias veces en la misma celda: sumamos para respetar la clave primaria
    out = pieces.groupby(["u", "v", "key", "cell_id"], as_index=False)["length_m"].sum()
    out = out[out["length_m"] > 0].astype(
        {"u": "int64", "v": "int64", "key": "int64", "cell_id": "int64", "length_m": "float64"}
    )

    validar_contrato(out, "edge_cell_map")
    out.to_parquet(PATHS["edge_cell_map"], index=False)
    print(f"Guardado {len(out):,} filas en {PATHS['edge_cell_map']}")


if __name__ == "__main__":
    main()
