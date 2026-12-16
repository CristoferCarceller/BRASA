""" Cuenta qué infraestructuras candidatas hay en el bbox piloto (OSM).
No escribe ningún archivo del proyecto ni modifica config.py: sirve para decidir con datos
qué etiquetas añadir a OSM_FACILITY_TAGS (guarderías, universidades, centros de día...). """
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import osmnx as ox
import pandas as pd

from config import BBOX_TUPLE, CRS_METRICO

# Incluidos hoy en config.py + candidatos nuevos + etiquetas cercanas que conviene revisar
AMENITIES = [
    "school", "hospital", "clinic", "nursing_home",         
    "kindergarten", "childcare",                             
    "university", "college",                                 
    "social_facility", "doctors", "community_centre",       
]
# social_facility=True -> cualquier valor de esa clave (nursing_home, day_care, group_home...)
TAGS = {"amenity": AMENITIES, "social_facility": True}

DISTANCIA_DUPLICADO_M = 50


def main() -> None:
    print(f"Consultando OSM en el bbox {BBOX_TUPLE} (solo lectura)...")
    try:
        gdf = ox.features_from_bbox(BBOX_TUPLE, tags=TAGS).reset_index()
    except Exception as e:  # OSMnx lanza un error si no hay ningún elemento
        raise SystemExit(f"OSM no devolvió elementos ({type(e).__name__}): {e}")

    for col in ["element", "id", "amenity", "social_facility", "social_facility:for", "name"]:
        if col not in gdf.columns:
            gdf[col] = pd.NA

    print(f"\nElementos encontrados: {len(gdf)}")

    print("\n--- Por amenity ---")
    print(gdf["amenity"].value_counts().to_string())

    print("\n--- Valores de social_facility (centros de día, residencias, etc.) ---")
    sf = gdf["social_facility"].dropna()
    print(sf.value_counts().to_string() if len(sf) else "(ninguno)")

    print("\n--- Detalle (máx. 60 filas) ---")
    cols = ["element", "amenity", "social_facility", "social_facility:for", "name"]
    detalle = gdf[cols].fillna("-").sort_values(["amenity", "name"])
    print(detalle.head(60).to_string(index=False))

    # Posibles duplicados: mismo tipo a menos de 50 m (p. ej. un colegio dibujado como punto y como polígono)
    m = gdf.to_crs(CRS_METRICO).copy()
    m["geometry"] = m.geometry.centroid
    duplicados = []
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            mismo_tipo = m["amenity"].iloc[i] == m["amenity"].iloc[j]
            if mismo_tipo and m.geometry.iloc[i].distance(m.geometry.iloc[j]) < DISTANCIA_DUPLICADO_M:
                duplicados.append((m["name"].iloc[i], m["name"].iloc[j], m["amenity"].iloc[i]))

    print(f"\n--- Posibles duplicados (mismo tipo a menos de {DISTANCIA_DUPLICADO_M} m) ---")
    if duplicados:
        for a, b, t in duplicados:
            print(f"  {t}: {a if pd.notna(a) else '(sin nombre)'}  <->  {b if pd.notna(b) else '(sin nombre)'}")
    else:
        print("(ninguno)")


if __name__ == "__main__":
    main()
