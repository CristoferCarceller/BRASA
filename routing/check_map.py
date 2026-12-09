"""
check_map.py — Mapa de comprobación (PyDeck -> HTML): carreteras, infraestructuras y fuego/humo previstos.
Rol: Grafos y Routing. Usa predicciones reales si existen; si no, las simuladas (mock_predictions.py).
Requiere antes: build_grid.py, build_graph.py, critical_infra.py, edge_cell_map.py, mock_predictions.py
"""
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import osmnx as ox
import pandas as pd
import pydeck as pdk

from config import (
    BBOX,
    CRS_GPS,
    FORECAST_HORIZONS_H,
    OUTPUT_DIR,
    PATHS,
    UMBRAL_CORTE_FUEGO,
    UMBRAL_HUMO_PM25,
)

MOCK_PATH = OUTPUT_DIR / "predicciones_ml_mock.parquet"

COLOR_CORTE = [220, 40, 40]
COLOR_HUMO = [240, 150, 30]
COLOR_LIBRE = [90, 90, 90]


def main() -> None:
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if h not in FORECAST_HORIZONS_H:
        raise SystemExit(f"Horizonte {h} no válido: usa uno de {FORECAST_HORIZONS_H}")

    pred_path = PATHS["ml_predictions"] if PATHS["ml_predictions"].exists() else MOCK_PATH
    if not pred_path.exists():
        raise SystemExit("No hay predicciones: ejecuta antes python routing/mock_predictions.py")
    print(f"Predicciones: {pred_path.name} | horizonte T+{h}h")
    pred = pd.read_parquet(pred_path)
    pred = pred[pred["horizon_h"] == h][["cell_id", "prob_fuego", "pm25_pred"]]

    # --- Carreteras con el riesgo máximo de las celdas que atraviesan ---
    G = ox.load_graphml(PATHS["road_graph"])
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index()[["u", "v", "key", "geometry"]]
    ecm = pd.read_parquet(PATHS["edge_cell_map"]).merge(pred, on="cell_id", how="left")
    ecm = ecm.fillna({"prob_fuego": 0.0, "pm25_pred": 0.0})
    riesgo = ecm.groupby(["u", "v", "key"], as_index=False).agg(
        prob=("prob_fuego", "max"), pm25=("pm25_pred", "max")
    )
    edges = edges.merge(riesgo, on=["u", "v", "key"], how="left").fillna({"prob": 0.0, "pm25": 0.0})

    def color(fila) -> list:
        if fila["prob"] > UMBRAL_CORTE_FUEGO:
            return COLOR_CORTE
        if fila["pm25"] > UMBRAL_HUMO_PM25:
            return COLOR_HUMO
        return COLOR_LIBRE

    edges["color"] = edges.apply(color, axis=1)
    edges["path"] = edges.geometry.apply(lambda g: [list(p) for p in g.coords])
    n_corte = int((edges["prob"] > UMBRAL_CORTE_FUEGO).sum())
    n_humo = int(((edges["prob"] <= UMBRAL_CORTE_FUEGO) & (edges["pm25"] > UMBRAL_HUMO_PM25)).sum())
    print(f"Tramos: {len(edges):,} | bloqueados por fuego: {n_corte:,} | penalizados por humo: {n_humo:,}")

    # --- Celdas con fuego previsto ---
    grid = gpd.read_parquet(PATHS["grid_base"])[["cell_id", "geometry"]]
    quemadas = grid.merge(pred[["cell_id", "prob_fuego"]], on="cell_id")
    quemadas = quemadas[quemadas["prob_fuego"] > UMBRAL_CORTE_FUEGO].to_crs(CRS_GPS)
    quemadas["polygon"] = quemadas.geometry.apply(lambda g: [list(p) for p in g.exterior.coords])

    # --- Infraestructuras críticas ---
    fac = gpd.read_file(PATHS["facilities"])
    fac["lon"], fac["lat"] = fac.geometry.x, fac.geometry.y
    fac["nombre"] = fac["name"].fillna("(sin nombre)") if "name" in fac.columns else "(sin nombre)"
    fac["tipo"] = fac["amenity"] if "amenity" in fac.columns else ""

    capas = [
        pdk.Layer(
            "PolygonLayer",
            pd.DataFrame(quemadas.drop(columns="geometry")),
            get_polygon="polygon",
            get_fill_color=[255, 90, 0, 70],
            stroked=False,
        ),
        pdk.Layer(
            "PathLayer",
            pd.DataFrame(edges.drop(columns="geometry")),
            get_path="path",
            get_color="color",
            width_min_pixels=2,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            pd.DataFrame(fac.drop(columns="geometry")),
            get_position=["lon", "lat"],
            get_fill_color=[0, 90, 255],
            radius_min_pixels=7,
            pickable=True,
        )
    ]
    vista = pdk.ViewState(
        latitude=(BBOX[1] + BBOX[3]) / 2, longitude=(BBOX[0] + BBOX[2]) / 2, zoom=9.5
    )
    deck = pdk.Deck(
        layers=capas,
        initial_view_state=vista,
        map_style="light",
        tooltip={"text": "{nombre} ({tipo})"},
    )

    salida = OUTPUT_DIR / f"mapa_comprobacion_T{h}h.html"
    deck.to_html(str(salida), open_browser=False)
    print(f"Mapa guardado en {salida}")
    webbrowser.open(salida.as_uri())


if __name__ == "__main__":
    main()
