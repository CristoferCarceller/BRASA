"""
config.py — Contrato de Datos y Configuración Central del Proyecto
Sistema Predictivo de Incendios Forestales y Evacuación Segura (ODS 3, 11, 13, 15)
"""

from pathlib import Path
import pandas as pd

# ==============================================================================
# 1. TERRITORIO PILOTO Y SISTEMAS DE COORDENADAS
# ==============================================================================
REGION_NAME = "bejis_alto_palancia"

# Coordenadas extremas en grados decimales (EPSG:4326) — Zona Bejís / Alto Palancia
WEST = -0.85   # min_lon (Oeste)
SOUTH = 39.80  # min_lat (Sur)
EAST = -0.55   # max_lon (Este)
NORTH = 40.05  # max_lat (Norte)

# Orden estándar [Oeste, Sur, Este, Norte] -> NASA FIRMS, OpenAQ, GeoJSON, OSMnx v2+
BBOX = [WEST, SOUTH, EAST, NORTH]
BBOX_TUPLE = (WEST, SOUTH, EAST, NORTH)

# Sistemas de Referencia Espacial (CRS)
CRS_GPS = "EPSG:4326"       # Entrada de APIs (lat/lon) y salida visual (PyDeck/GeoJSON)
CRS_METRICO = "EPSG:25830"  # ETRS89 / UTM zona 30N (metros reales en España)

# Resolución espacial unificada (píxel nativo de satélites VIIRS)
CELL_SIZE_M = 375

# ==============================================================================
# 2. VENTANA TEMPORAL (MODO REPLAY HISTÓRICO Y ENTRENAMIENTO)
# ==============================================================================
REPLAY_START_DATE = "2022-08-15"
REPLAY_END_DATE = "2022-08-20"
STEP_MINUTES = 15
FORECAST_HORIZONS_H = [1, 3, 6]  # Horizontes de predicción: T+1h, T+3h, T+6h

# ==============================================================================
# 3. CONFIGURACIÓN DE FUENTES DE DATOS (APIs)
# ==============================================================================
# NASA FIRMS: Solo sensores VIIRS activos (375m) tras retirada de Terra MODIS en dic 2026
FIRMS_SOURCES_LIVE = ["VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]
FIRMS_SOURCES_HIST = ["VIIRS_NOAA20_SP", "VIIRS_SNPP_SP"]
FIRMS_VALID_CONFIDENCE = ["nominal", "high"]  # Descarta detecciones de baja confianza

OPEN_METEO_VARS = [
    "wind_speed_80m",
    "wind_direction_80m",
    "wind_gusts_10m",
    "temperature_2m",
    "dewpoint_2m",
    "precipitation",
]

# ==============================================================================
# 4. UMBRALES OPERATIVOS (ROUTING Y ALERTAS)
# ==============================================================================
UMBRAL_CORTE_FUEGO = 0.35       # Probabilidad > 0.35 -> carretera cortada (peso = inf)
UMBRAL_HUMO_PM25 = 150.0        # PM2.5 > 150 µg/m³ -> penalización por toxicidad/visibilidad
FACTOR_PENALIZACION_HUMO = 0.02 # Incremento de coste por cada µg/m³ sobre el umbral

OSM_FACILITY_TAGS = {
    "amenity": ["school", "hospital", "clinic", "nursing_home"],
    "social_facility": ["nursing_home", "assisted_living"],
}

# ==============================================================================
# 5. RUTAS DE ARCHIVOS COMPARTIDOS (DATA LAKEHOUSE LOCAL)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"

for folder in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

PATHS = {
    # Captura B (Offline)
    "grid_base": PROCESSED_DIR / "grid_base.parquet",
    "historico_train": PROCESSED_DIR / "historico_incendio.parquet",
    # Captura A (Streaming / Replay)
    "stream_latest": PROCESSED_DIR / "stream_snapshot.parquet",
    # Grafos y Routing
    "road_graph": PROCESSED_DIR / "road_network.graphml",
    "edge_cell_map": PROCESSED_DIR / "edge_cell_mapping.parquet",
    "facilities": PROCESSED_DIR / "vulnerable_facilities.geojson",
    # Machine Learning -> Routing -> Frontend
    "ml_predictions": OUTPUT_DIR / "predicciones_ml.parquet",
    "evacuation_routes": OUTPUT_DIR / "rutas_evacuacion.geojson",
}

# ==============================================================================
# 6. CONTRATO DE DATOS ESTRICTO (COLUMNAS, TIPOS, CLAVES Y CRS)
# ==============================================================================
# Tipos abstractos soportados: "int", "float", "datetime", "geometry"

DATA_CONTRACT = {
    "grid_base": {
        "owner": "Captura B",
        "primary_key": ["cell_id"],
        "crs": CRS_METRICO,
        "columns": {
            "cell_id": "int",       # Identificador único de celda (0..N)
            "slope_deg": "float",   # Pendiente media en grados (Copernicus DEM)
            "ndmi_base": "float",   # Índice humedad vegetal previa (-1.0 a 1.0)
            "geometry": "geometry", # Polígono cuadrado 375x375m en EPSG:25830
        },
    },
    "stream_snapshot": {
        "owner": "Captura A",
        "primary_key": ["cell_id", "timestamp"],
        "crs": None,
        "columns": {
            "cell_id": "int",         # Clave foránea hacia grid_base
            "timestamp": "datetime",  # Marca temporal UTC
            "active_fire": "int",     # 0 o 1
            "frp": "float",           # Fire Radiative Power en MW (0.0 si no hay fuego)
            "wind_u": "float",        # Componente zonal viento 80m (m/s)
            "wind_v": "float",        # Componente meridional viento 80m (m/s)
            "wind_gusts": "float",    # Rachas máximas 10m (m/s)
            "pm25_surface": "float",  # Concentración PM2.5 interpolada (µg/m³)
        },
    },
    "historico_train": {
        "owner": "Captura B",
        "primary_key": ["cell_id", "timestamp"],
        "crs": None,
        "columns": {
            "cell_id": "int",
            "timestamp": "datetime",
            "active_fire": "int",
            "frp": "float",
            "wind_u": "float",
            "wind_v": "float",
            "slope_deg": "float",
            "ndmi_base": "float",
            "target_burn_3h": "int",  # Etiqueta objetivo: 1 si arde en T+3h, 0 si no
        },
    },
    "ml_predictions": {
        "owner": "Machine Learning",
        "primary_key": ["cell_id", "horizon_h"],
        "crs": None,
        "columns": {
            "cell_id": "int",
            "horizon_h": "int",       # Valores permitidos: 1, 3 o 6
            "prob_fuego": "float",    # Probabilidad entre 0.0 y 1.0
            "pm25_pred": "float",     # PM2.5 predicho (µg/m³)
        },
    },
    "edge_cell_map": {
        "owner": "Grafos y Routing",
        "primary_key": ["u", "v", "key", "cell_id"],
        "crs": None,
        "columns": {
            "u": "int",               # Nodo origen OSM
            "v": "int",               # Nodo destino OSM
            "key": "int",             # Clave de arista MultiDiGraph
            "cell_id": "int",         # Celda de 375m intersectada por el tramo
            "length_m": "float",      # Longitud del tramo en metros
        },
    },
}


def validar_contrato(df: pd.DataFrame, nombre_tabla: str) -> None:
    """
    Valida que un DataFrame/GeoDataFrame cumple el contrato del equipo antes de guardarlo:
    1. Columnas obligatorias presentes.
    2. Tipos de datos compatibles (evita cruces rotos int vs str).
    3. Sin valores nulos en columnas críticas ni duplicados en clave primaria.
    4. Proyección espacial (CRS) exacta si es una tabla geográfica.
    """
    if nombre_tabla not in DATA_CONTRACT:
        raise KeyError(f"Tabla '{nombre_tabla}' no definida en DATA_CONTRACT.")

    spec = DATA_CONTRACT[nombre_tabla]
    columnas_req = spec["columns"]

    # 1. Comprobar columnas faltantes
    faltantes = set(columnas_req.keys()) - set(df.columns)
    if faltantes:
        raise ValueError(
            f"[Contrato Roto - {nombre_tabla} ({spec['owner']})]: Faltan columnas {faltantes}"
        )

    # 2. Comprobar valores nulos en columnas del contrato
    nulos = [col for col in columnas_req if df[col].isna().any()]
    if nulos:
        raise ValueError(
            f"[Contrato Roto - {nombre_tabla}]: Hay valores nulos (NaN/None) en {nulos}"
        )

    # 3. Comprobar tipos de datos
    for col, tipo_esperado in columnas_req.items():
        serie = df[col]
        if tipo_esperado == "int" and not pd.api.types.is_integer_dtype(serie):
            raise TypeError(f"[Contrato Roto - {nombre_tabla}]: '{col}' debe ser entero (int), es {serie.dtype}")
        elif tipo_esperado == "float" and not pd.api.types.is_numeric_dtype(serie):
            raise TypeError(f"[Contrato Roto - {nombre_tabla}]: '{col}' debe ser numérico (float), es {serie.dtype}")
        elif tipo_esperado == "datetime" and not pd.api.types.is_datetime64_any_dtype(serie):
            raise TypeError(f"[Contrato Roto - {nombre_tabla}]: '{col}' debe ser datetime64, es {serie.dtype}")
        elif tipo_esperado == "geometry" and getattr(df, "geometry", None) is None:
            raise TypeError(f"[Contrato Roto - {nombre_tabla}]: Debe ser un GeoDataFrame con columna 'geometry'")

    # 4. Comprobar unicidad de clave primaria
    pk = spec["primary_key"]
    duplicados = df.duplicated(subset=pk).sum()
    if duplicados > 0:
        raise ValueError(
            f"[Contrato Roto - {nombre_tabla}]: {duplicados} filas duplicadas en clave primaria {pk}"
        )

    # 5. Comprobar sistema de coordenadas (CRS)
    if spec["crs"] is not None:
        crs_actual = str(getattr(df, "crs", None))
        if crs_actual != spec["crs"]:
            raise ValueError(
                f"[Contrato Roto - {nombre_tabla}]: CRS incorrecto '{crs_actual}', se esperaba '{spec['crs']}'"
            )