"""
build_graph.py — Descarga el grafo  del bbox piloto con OSMnx.

Ejecutar desde la raíz del repo:  python routing/build_graph.py
Requiere osmnx >= 2.0 (bbox en orden oeste, sur, este, norte).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # para importar config.py

import osmnx as ox

from config import BBOX_TUPLE, PATHS


def main() -> None:
    if int(ox.__version__.split(".")[0]) < 2:
        raise SystemExit(f"Se necesita osmnx>=2.0 (tienes {ox.__version__}): cambia el orden del bbox.")

    print(f"OSMnx {ox.__version__} | bbox (W,S,E,N) = {BBOX_TUPLE}")
    G = ox.graph_from_bbox(BBOX_TUPLE, network_type="drive")
    G = ox.add_edge_speeds(G)        # speed_kph
    G = ox.add_edge_travel_times(G)  # travel_time (s)

    ox.save_graphml(G, PATHS["road_graph"])
    print(f"Grafo guardado en {PATHS['road_graph']}")
    print(f"Nodos: {len(G.nodes):,} | Tramos: {len(G.edges):,}")


if __name__ == "__main__":
    main()
