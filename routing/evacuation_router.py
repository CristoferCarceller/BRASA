"""
Coste de cada tramo según el instante en que el vehículo entra en él:
  - prob_fuego > UMBRAL_CORTE_FUEGO -> tramo BLOQUEADO (coste infinito: nunca se usa)
  - PM2.5 > UMBRAL_HUMO_PM25        -> tiempo * (1 + FACTOR_PENALIZACION_HUMO * exceso_pm25)
                                       (se puede cruzar, pero se evita si hay alternativa)
  - en otro caso                    -> travel_time de OSMnx (segundos)

Mirar al futuro (--hasta, por defecto 6):
  El riesgo de un tramo es el PEOR caso entre el horizonte del instante de paso y T+hasta h.
  Una carretera que arderá a las 3 h o a las 6 h ya se evita hoy. Si no existe una ruta tan prudente,
  se relaja a 3 h y luego a 1 h, y el GeoJSON dice hasta cuándo es robusta cada ruta.

Punto seguro:
  Los destinos son nodos del borde del bbox. Solo valen los que, junto con las celdas a menos de
  --colchon metros, siguen libres de fuego y de humo denso en TODOS los horizontes hasta --hasta.
  Si ninguno lo cumple hasta 6 h se exige hasta 3 h, y después hasta 1 h.

"""
import argparse
import heapq
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString

from config import (
    BBOX,
    CRS_GPS,
    CRS_METRICO,
    FACTOR_PENALIZACION_HUMO,
    FORECAST_HORIZONS_H,
    OUTPUT_DIR,
    PATHS,
    UMBRAL_CORTE_FUEGO,
    UMBRAL_HUMO_PM25,
)

MOCK_PATH = OUTPUT_DIR / "predicciones_ml_mock.parquet"


# ------------------------------------------------------------------------------
# Riesgo por tramo, por celda y horizonte
# ------------------------------------------------------------------------------
def horizonte(t_h: float) -> int:
    """Horizonte de predicción (1, 3 o 6 h) que se usa al estar en un punto a las t_h horas desde T.
    Se toma el siguiente horizonte disponible (>= t_h); pasadas 6 h se sigue usando el de 6 h."""
    for h in FORECAST_HORIZONS_H:
        if t_h <= h:
            return h
    return FORECAST_HORIZONS_H[-1]


def riesgo_por_tramo(pred: pd.DataFrame) -> dict:
    """{horizonte: {(u, v, key): (prob_fuego_max, pm25_medio)}}
    - prob_fuego: máximo de las celdas que atraviesa el tramo (si arde una, el tramo se corta).
    - pm25: media ponderada por la longitud del tramo dentro de cada celda."""
    ecm = pd.read_parquet(PATHS["edge_cell_map"])
    riesgo = {}
    for h in FORECAST_HORIZONS_H:
        p = pred.loc[pred["horizon_h"] == h, ["cell_id", "prob_fuego", "pm25_pred"]]
        m = ecm.merge(p, on="cell_id", how="left").fillna({"prob_fuego": 0.0, "pm25_pred": 0.0})
        m["pm_x_len"] = m["pm25_pred"] * m["length_m"]
        g = m.groupby(["u", "v", "key"]).agg(
            prob=("prob_fuego", "max"), pm_x_len=("pm_x_len", "sum"), longitud=("length_m", "sum")
        )
        g["pm25"] = g["pm_x_len"] / g["longitud"]
        riesgo[h] = dict(zip(g.index.tolist(), zip(g["prob"].tolist(), g["pm25"].tolist())))
    return riesgo


def riesgo_por_celda(pred: pd.DataFrame) -> dict:
    """{horizonte: {cell_id: (prob_fuego, pm25)}}"""
    riesgo = {}
    for h in FORECAST_HORIZONS_H:
        p = pred.loc[pred["horizon_h"] == h]
        riesgo[h] = dict(zip(p["cell_id"].tolist(), zip(p["prob_fuego"].tolist(), p["pm25_pred"].tolist())))
    return riesgo


def riesgo_tramo(riesgo: dict, clave: tuple, t_h: float, hasta_h: int = 0) -> tuple:
    """(prob, pm25) de un tramo al que se entra a las t_h horas desde T.
    Con hasta_h > 0 se toma el PEOR caso de todos los horizontes entre el de t_h y hasta_h."""
    h0 = horizonte(t_h)
    h1 = max(h0, hasta_h)
    prob = pm25 = 0.0
    for h in FORECAST_HORIZONS_H:
        if h0 <= h <= h1:
            p, m = riesgo[h].get(clave, (0.0, 0.0))
            prob, pm25 = max(prob, p), max(pm25, m)
    return prob, pm25


# ------------------------------------------------------------------------------
# Dijkstra dependiente del tiempo
# ------------------------------------------------------------------------------
def dijkstra_tiempo(G, origen, destinos: set, riesgo: dict | None, t0_h: float = 0.0, hasta_h: int = 0):
    """Ruta de menor coste desde `origen` hasta cualquiera de `destinos`.
    riesgo=None -> ruta normal (solo tiempo de viaje, ignora fuego y humo).
    hasta_h > 0 -> además se evitan tramos que arderán en los próximos horizontes (hasta T+hasta_h).
    Devuelve (lista_de_nodos, lista_de_claves) o None si no hay ruta posible."""
    mejor = {origen: 0.0}
    previo = {}  # nodo -> (nodo_anterior, clave_del_tramo)
    hecho = set()
    cola = [(0.0, 0.0, origen)]  # (coste penalizado, segundos reales, nodo)

    while cola:
        coste, seg, u = heapq.heappop(cola)
        if u in hecho:
            continue
        hecho.add(u)

        if u in destinos:
            nodos, claves = [u], []
            while u != origen:
                u, k = previo[u]
                nodos.append(u)
                claves.append(k)
            return nodos[::-1], claves[::-1]

        t_h = t0_h + seg / 3600.0
        for v, tramos in G[u].items():
            if v in hecho:
                continue
            for k, datos in tramos.items():
                t = float(datos["travel_time"])
                c = t
                if riesgo is not None:
                    prob, pm25 = riesgo_tramo(riesgo, (u, v, k), t_h, hasta_h)
                    if prob > UMBRAL_CORTE_FUEGO:
                        continue  # coste infinito: ese tramo no existe para este vehículo
                    if pm25 > UMBRAL_HUMO_PM25:
                        c = t * (1.0 + FACTOR_PENALIZACION_HUMO * (pm25 - UMBRAL_HUMO_PM25))
                nuevo = coste + c
                if nuevo < mejor.get(v, float("inf")):
                    mejor[v] = nuevo
                    previo[v] = (u, k)
                    heapq.heappush(cola, (nuevo, seg + t, v))
    return None


def evaluar(G, nodos, claves, riesgo: dict, t0_h: float, hasta_h: int = 0) -> dict:
    """Mide una ruta con el riesgo previsto en el instante real de paso por cada tramo
    (y, si hasta_h > 0, con el peor caso hasta ese horizonte)."""
    seg = metros = humo_m = 0.0
    en_fuego = 0
    for u, v, k in zip(nodos[:-1], nodos[1:], claves):
        d = G[u][v][k]
        prob, pm25 = riesgo_tramo(riesgo, (u, v, k), t0_h + seg / 3600.0, hasta_h)
        if prob > UMBRAL_CORTE_FUEGO:
            en_fuego += 1
        if pm25 > UMBRAL_HUMO_PM25:
            humo_m += float(d["length"])
        seg += float(d["travel_time"])
        metros += float(d["length"])
    return {
        "tiempo_min": seg / 60.0,
        "longitud_km": metros / 1000.0,
        "tramos_en_fuego": en_fuego,
        "km_humo": humo_m / 1000.0,
    }


# ------------------------------------------------------------------------------
# Salidas y puntos seguros
# ------------------------------------------------------------------------------
def nodos_salida(G, margen: float) -> set:
    oeste, sur, este, norte = BBOX
    return {
        n
        for n, d in G.nodes(data=True)
        if d["x"] <= oeste + margen or d["x"] >= este - margen or d["y"] <= sur + margen or d["y"] >= norte - margen
    }


def celdas_cercanas(G, nodos: set, radio_m: float) -> dict:
    """{nodo: [cell_id, ...]} con las celdas de la rejilla a menos de radio_m metros de cada nodo."""
    nodos = list(nodos)
    pts = gpd.GeoDataFrame(
        {"nodo": nodos},
        geometry=gpd.points_from_xy([G.nodes[n]["x"] for n in nodos], [G.nodes[n]["y"] for n in nodos]),
        crs=CRS_GPS,
    ).to_crs(CRS_METRICO)
    pts["geometry"] = pts.geometry.buffer(radio_m)
    grid = gpd.read_parquet(PATHS["grid_base"])[["cell_id", "geometry"]]
    cruce = gpd.sjoin(pts, grid, how="left", predicate="intersects")
    return cruce.groupby("nodo")["cell_id"].apply(lambda s: s.dropna().astype(int).tolist()).to_dict()


def es_seguro(celdas: list, riesgo_celda: dict, hasta_h: int) -> bool:
    """True si ninguna de las celdas tiene fuego ni humo denso en ningún horizonte hasta hasta_h."""
    for h in FORECAST_HORIZONS_H:
        if h > hasta_h:
            break
        for c in celdas:
            prob, pm25 = riesgo_celda[h].get(c, (0.0, 0.0))
            if prob > UMBRAL_CORTE_FUEGO or pm25 > UMBRAL_HUMO_PM25:
                return False
    return True


def salidas_seguras(salidas: set, celdas: dict, riesgo_celda: dict, hasta_max: int = 6):
    """(nodos_seguros, hasta_h): las salidas libres de riesgo hasta el horizonte más lejano posible
    (se prueba hasta_max, luego los horizontes menores). Si no hay ninguna devuelve (set(), 0)."""
    for hasta in sorted((h for h in FORECAST_HORIZONS_H if h <= hasta_max), reverse=True):
        ok = {n for n in salidas if es_seguro(celdas.get(n, []), riesgo_celda, hasta)}
        if ok:
            return ok, hasta
    return set(), 0


# ------------------------------------------------------------------------------
# Geometría
# ------------------------------------------------------------------------------
def coords_tramo(G, u, v, k) -> list:
    """Coordenadas (lon, lat) del tramo, orientadas de u a v."""
    xu, yu = G.nodes[u]["x"], G.nodes[u]["y"]
    geom = G[u][v][k].get("geometry")
    if geom is None:
        return [(xu, yu), (G.nodes[v]["x"], G.nodes[v]["y"])]
    pts = list(geom.coords)
    if (pts[0][0] - xu) ** 2 + (pts[0][1] - yu) ** 2 > (pts[-1][0] - xu) ** 2 + (pts[-1][1] - yu) ** 2:
        pts.reverse()
    return pts


def linea_ruta(G, nodos, claves) -> LineString:
    pts = []
    for u, v, k in zip(nodos[:-1], nodos[1:], claves):
        tramo = coords_tramo(G, u, v, k)
        pts.extend(tramo if not pts else tramo[1:])
    return LineString(pts)


def texto(valor, defecto: str) -> str:
    return valor if isinstance(valor, str) and valor else defecto


# ------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=0.0, help="salida en horas desde T")
    ap.add_argument("--hasta", type=int, default=6, choices=FORECAST_HORIZONS_H, help="horizonte máximo vigilado")
    ap.add_argument("--colchon", type=float, default=1000.0, help="radio (m) del destino que debe estar libre")
    ap.add_argument("--margen", type=float, default=0.01, help="margen al borde del bbox (grados)")
    args = ap.parse_args()

    pred_path = PATHS["ml_predictions"] if PATHS["ml_predictions"].exists() else MOCK_PATH
    if not pred_path.exists():
        raise SystemExit("No hay predicciones: faltan las de ML (o ejecuta routing/mock_predictions.py para pruebas).")
    print(f"Predicciones: {pred_path.name} | salida a T+{args.t0:g}h | vigilando hasta T+{args.hasta}h")

    G = ox.load_graphml(PATHS["road_graph"])
    pred = pd.read_parquet(pred_path)
    riesgo = riesgo_por_tramo(pred)
    riesgo_celda = riesgo_por_celda(pred)

    salidas = nodos_salida(G, args.margen)
    if not salidas:
        raise SystemExit("Ningún nodo cerca del borde: sube --margen")
    celdas = celdas_cercanas(G, salidas, args.colchon)
    seguras, seguro_hasta = salidas_seguras(salidas, celdas, riesgo_celda, args.hasta)
    print(
        f"Grafo: {len(G.nodes):,} nodos | salidas: {len(salidas)} | "
        f"seguras hasta T+{seguro_hasta}h: {len(seguras)} (colchón {args.colchon:g} m)"
    )
    if not seguras:
        raise SystemExit("Ninguna salida está libre de fuego y humo ni siquiera a T+1h: no hay punto seguro.")
    if seguro_hasta < args.hasta:
        print(f"AVISO: ninguna salida es segura hasta T+{args.hasta}h; se usan las seguras hasta T+{seguro_hasta}h.")

    fac = gpd.read_file(PATHS["facilities"])
    origenes = ox.nearest_nodes(G, X=fac.geometry.x.to_numpy(), Y=fac.geometry.y.to_numpy())
    niveles = [h for h in sorted(FORECAST_HORIZONS_H, reverse=True) if h <= args.hasta]

    filas = []
    for (_, f), nodo in zip(fac.iterrows(), origenes):
        etiqueta = f"{texto(f.get('amenity'), texto(f.get('social_facility'), 'centro'))}: {texto(f.get('name'), 'sin nombre')}"

        # Ruta segura: la más prudente posible (6 h -> 3 h -> 1 h) hacia un punto seguro
        ruta_seg, nivel = None, 0
        for nivel in niveles:
            ruta_seg = dijkstra_tiempo(G, nodo, seguras, riesgo, args.t0, nivel)
            if ruta_seg is not None:
                break
        if ruta_seg is None:
            print(f"  [{etiqueta}] SIN RUTA SEGURA (origen aislado por el fuego o sin acceso a un punto seguro)")
        elif nivel < args.hasta:
            print(f"  [{etiqueta}] aviso: la ruta segura solo es robusta hasta T+{nivel}h")

        # Ruta normal: salida más cercana ignorando fuego y humo (lo que haría un navegador tradicional)
        ruta_nor = dijkstra_tiempo(G, nodo, salidas, None, args.t0)
        nivel_eval = nivel if ruta_seg is not None else args.hasta

        for tipo, ruta in (("normal", ruta_nor), ("segura", ruta_seg)):
            if ruta is None:
                continue
            nodos, claves = ruta
            if len(nodos) < 2:
                print(f"  [{etiqueta}] ya está en una salida: se omite la ruta {tipo}")
                continue
            segura = tipo == "segura"
            fila = {
                "origen": etiqueta,
                "tipo": tipo,
                "t0_h": args.t0,
                "ruta_robusta_hasta_h": nivel if segura else 0,
                "destino_seguro_hasta_h": seguro_hasta if segura else 0,
                "destino_lon": G.nodes[nodos[-1]]["x"],
                "destino_lat": G.nodes[nodos[-1]]["y"],
            }
            fila.update(evaluar(G, nodos, claves, riesgo, args.t0, nivel_eval))
            fila["geometry"] = linea_ruta(G, nodos, claves)
            filas.append(fila)

    if not filas:
        raise SystemExit("No se ha generado ninguna ruta.")

    rutas = gpd.GeoDataFrame(filas, geometry="geometry", crs=CRS_GPS)
    rutas.to_file(PATHS["evacuation_routes"], driver="GeoJSON")
    print(f"\nRutas guardadas en {PATHS['evacuation_routes']}\n")
    cols = [
        "origen", "tipo", "tiempo_min", "longitud_km", "tramos_en_fuego", "km_humo",
        "ruta_robusta_hasta_h", "destino_seguro_hasta_h",
    ]
    print(rutas[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
