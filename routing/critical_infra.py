"""
critical_infra.py — Hospitales, colegios y residencias del bbox piloto (OSM).

Ejecutar desde la raíz del repo:  python routing/critical_infra.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import osmnx as ox

from config import BBOX_TUPLE, CRS_GPS, CRS_METRICO, OSM_FACILITY_TAGS, PATHS


def main() -> None:
    gdf = ox.features_from_bbox(BBOX_TUPLE, tags=OSM_FACILITY_TAGS).reset_index()
    print(f"Elementos encontrados: {len(gdf)}")

    # Algunos vienen como polígonos: los pasamos a punto (centroide calculado en métrico)
    gdf = gdf.to_crs(CRS_METRICO)
    gdf["geometry"] = gdf.geometry.centroid
    gdf = gdf.to_crs(CRS_GPS)

    cols = [c for c in ["element", "id", "amenity", "social_facility", "name"] if c in gdf.columns]
    out = gpd.GeoDataFrame(gdf[cols + ["geometry"]], geometry="geometry", crs=CRS_GPS)

    out.to_file(PATHS["facilities"], driver="GeoJSON")
    print(f"Guardado en {PATHS['facilities']}")
    if "amenity" in out.columns:
        print(out["amenity"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
