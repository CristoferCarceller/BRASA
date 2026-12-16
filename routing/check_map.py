"""
check_map.py — Mapa de comprobación (PyDeck -> HTML): carreteras, infraestructuras y fuego/humo previstos.
Rol: Grafos y Routing. Usa predicciones reales si existen; si no, las simuladas (mock_predictions.py).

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
COLOR_RUTA_NORMAL = [170, 0, 170]
COLOR_RUTA_SEGURA = [0, 170, 70]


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
        ),
    ]
    # --- Rutas de evacuación (las genera evacuation_router.py) ---
    if PATHS["evacuation_routes"].exists():
        rutas = gpd.read_file(PATHS["evacuation_routes"]).to_crs(CRS_GPS)
        capas_rutas = []
        for tipo, color, ancho in (
            ("normal", COLOR_RUTA_NORMAL, 4),
            ("segura", COLOR_RUTA_SEGURA, 6),  # la segura se dibuja encima de la normal
        ):
            sub = rutas[rutas["tipo"] == tipo].copy()
            if sub.empty:
                continue
            sub["path"] = sub.geometry.apply(lambda g: [list(p) for p in g.coords])
            # El tooltip es común a todas las capas ("{nombre} ({tipo})"): se rellenan esos dos campos
            sub["nombre"] = f"Ruta {tipo}: " + sub["origen"]
            sub["tipo"] = sub.apply(
                lambda f: f"{f['tiempo_min']:.1f} min, {f['km_humo']:.1f} km con humo, "
                f"{int(f['tramos_en_fuego'])} tramos en fuego",
                axis=1,
            )
            capas_rutas.append(
                pdk.Layer(
                    "PathLayer",
                    pd.DataFrame(sub.drop(columns="geometry")),
                    get_path="path",
                    get_color=color,
                    width_min_pixels=ancho,
                    pickable=True,
                )
            )
        # Puntos seguros de destino (los escribe el router en el GeoJSON)
        if "destino_lon" in rutas.columns:
            dest = rutas.loc[
                rutas["tipo"] == "segura", ["destino_lon", "destino_lat", "destino_seguro_hasta_h"]
            ].drop_duplicates().copy()
            dest["nombre"] = "Punto seguro"
            dest["tipo"] = "libre de fuego y humo hasta T+" + dest["destino_seguro_hasta_h"].astype(int).astype(str) + "h"
            capas_rutas.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    pd.DataFrame(dest),
                    get_position=["destino_lon", "destino_lat"],
                    get_fill_color=[0, 170, 70],
                    get_line_color=[255, 255, 255],
                    stroked=True,
                    line_width_min_pixels=2,
                    radius_min_pixels=9,
                    pickable=True,
                )
            )
        capas[2:2] = capas_rutas  # entre las carreteras y los centros vulnerables
        print(
            f"Rutas: {rutas['origen'].nunique()} centros | salida a T+{rutas['t0_h'].iloc[0]:g}h "
            f"(el mapa muestra el riesgo a T+{h}h)"
        )
    else:
        print("No hay rutas: ejecuta antes python routing/evacuation_router.py")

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

    # Leyenda fija sobre el mapa (PyDeck no trae una)
    leyenda = (
        '<div style="position:fixed;top:12px;left:12px;z-index:9999;background:rgba(255,255,255,.92);'
        "padding:10px 14px;border-radius:6px;font:13px sans-serif;line-height:1.6;"
        'box-shadow:0 1px 4px rgba(0,0,0,.3)">'
        f"<b>Riesgo a T+{h}h</b><br>"
        '<span style="color:#dc2828">&#9632;</span> Carretera cortada (fuego)<br>'
        '<span style="color:#f0961e">&#9632;</span> Carretera con humo denso<br>'
        '<span style="color:#aa00aa">&#9632;</span> Ruta normal<br>'
        '<span style="color:#00aa46">&#9632;</span> Ruta segura<br>'
        '<span style="color:#00aa46">&#9679;</span> Punto seguro (destino)<br>'
        '<span style="color:#005aff">&#9679;</span> Centro vulnerable</div>'
    )
    html = salida.read_text(encoding="utf-8").replace("<body>", "<body>" + leyenda, 1)
    salida.write_text(html, encoding="utf-8")
    print(f"Mapa guardado en {salida}")
    webbrowser.open(salida.as_uri())


if __name__ == "__main__":
    main()
