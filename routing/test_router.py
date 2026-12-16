"""
test_router.py — Comprueba que el router bloquea el fuego, penaliza el humo y detecta orígenes aislados.
Usa riesgo INVENTADO sobre el grafo real: no lee predicciones ni escribe ningún archivo del proyecto.

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import osmnx as ox

from config import FORECAST_HORIZONS_H, PATHS
from evacuation_router import dijkstra_tiempo, es_seguro, evaluar, nodos_salida, salidas_seguras


def riesgo_vacio() -> dict:
    return {h: {} for h in FORECAST_HORIZONS_H}


def marcar(riesgo: dict, G, u, v, prob: float, pm25: float, horizontes=None) -> None:
    """Marca un tramo (en ambos sentidos y todas sus claves) con fuego y/o humo.
    horizontes=None -> en todos los horizontes; si no, solo en los indicados."""
    for a, b in ((u, v), (v, u)):
        if G.has_edge(a, b):
            for k in G[a][b]:
                for h in riesgo:
                    if horizontes is None or h in horizontes:
                        riesgo[h][(a, b, k)] = (prob, pm25)


def main() -> None:
    G = ox.load_graphml(PATHS["road_graph"])
    salidas = nodos_salida(G, 0.01)
    fac = gpd.read_file(PATHS["facilities"])
    origenes = ox.nearest_nodes(G, X=fac.geometry.x.to_numpy(), Y=fac.geometry.y.to_numpy())

    # Origen de prueba: el primer centro cuya ruta normal tenga al menos 3 tramos
    origen = ruta = None
    for n in origenes:
        r = dijkstra_tiempo(G, n, salidas, None)
        if r is not None and len(r[1]) >= 3:
            origen, ruta = n, r
            break
    assert origen is not None, "Ningún centro tiene una ruta de al menos 3 tramos: no se puede probar"
    nodos, claves = ruta
    i = len(claves) // 2
    u, v = nodos[i], nodos[i + 1]
    print(f"Origen de prueba: nodo {origen} | ruta normal de {len(claves)} tramos | tramo a quemar: {u} -> {v}")

    sin_riesgo = riesgo_vacio()

    # ---- Prueba 1: un tramo de la ruta normal arde -> la ruta segura no puede pasar por él ----
    fuego = riesgo_vacio()
    marcar(fuego, G, u, v, prob=1.0, pm25=0.0)
    normal = evaluar(G, nodos, claves, fuego, 0.0)
    assert normal["tramos_en_fuego"] >= 1, "La ruta normal debería atravesar el tramo en llamas"
    segura = dijkstra_tiempo(G, origen, salidas, fuego, 0.0)
    if segura is None:
        print("[1] OK: no hay alternativa y el router lo detecta (sin ruta segura)")
    else:
        ev = evaluar(G, segura[0], segura[1], fuego, 0.0)
        assert ev["tramos_en_fuego"] == 0, "La ruta segura NO debe cruzar tramos en llamas"
        base = evaluar(G, nodos, claves, sin_riesgo, 0.0)
        print(
            f"[1] OK: la normal cruza {normal['tramos_en_fuego']} tramo(s) en llamas; la segura, 0 "
            f"({base['tiempo_min']:.1f} min -> {ev['tiempo_min']:.1f} min)"
        )

    # ---- Prueba 2: el mismo tramo con humo denso -> se penaliza, pero se puede cruzar si no hay alternativa ----
    humo = riesgo_vacio()
    marcar(humo, G, u, v, prob=0.0, pm25=500.0)
    segura = dijkstra_tiempo(G, origen, salidas, humo, 0.0)
    assert segura is not None, "El humo nunca debe impedir la ruta, solo penalizarla"
    ev = evaluar(G, segura[0], segura[1], humo, 0.0)
    pasa = any(a == u and b == v for a, b in zip(segura[0][:-1], segura[0][1:]))
    print(
        f"[2] OK: con humo denso la ruta segura {'SIGUE pasando' if pasa else 'rodea'} por el tramo "
        f"({ev['tiempo_min']:.1f} min, {ev['km_humo']:.2f} km con humo)"
    )

    # ---- Prueba 3: todos los tramos que salen del origen arden -> origen aislado ----
    aislado = riesgo_vacio()
    for vecino in G[origen]:
        marcar(aislado, G, origen, vecino, prob=1.0, pm25=0.0)
    assert dijkstra_tiempo(G, origen, salidas, aislado, 0.0) is None, "Debería devolver None"
    print("[3] OK: origen rodeado de fuego -> sin ruta posible")

    # ---- Prueba 4: el tramo solo arderá a las 6 h -> con hasta=1 se usa; con hasta=6 se evita ----
    futuro = riesgo_vacio()
    marcar(futuro, G, u, v, prob=1.0, pm25=0.0, horizontes=[6])

    def usa_tramo(r) -> bool:
        return r is not None and any(a == u and b == v for a, b in zip(r[0][:-1], r[0][1:]))

    assert usa_tramo(dijkstra_tiempo(G, origen, salidas, futuro, 0.0, 1)), "Sin mirar al futuro debería pasar por el tramo"
    assert not usa_tramo(dijkstra_tiempo(G, origen, salidas, futuro, 0.0, 6)), "Mirando hasta T+6h debe evitar el tramo"
    print("[4] OK: un tramo que arde a las 6 h se usa si solo se mira el presente y se evita con --hasta 6")

    # ---- Prueba 5: un punto seguro debe estarlo en TODOS los horizontes hasta el pedido ----
    celdas = {10: [1], 11: [2]}
    rc = {h: {} for h in FORECAST_HORIZONS_H}
    rc[6][2] = (0.9, 0.0)  # la celda 2 arderá a las 6 h
    assert es_seguro([1, 2], rc, 3) and not es_seguro([1, 2], rc, 6)
    assert salidas_seguras({10, 11}, celdas, rc, 6) == ({10}, 6)
    assert salidas_seguras({11}, celdas, rc, 6) == ({11}, 3)  # si solo queda esa, se relaja hasta 3 h
    print("[5] OK: los puntos seguros se filtran por fuego futuro y se relaja el horizonte si hace falta")

    print("\nTodas las pruebas pasan.")


if __name__ == "__main__":
    main()
