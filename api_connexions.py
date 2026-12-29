import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urljoin, urlparse

import requests
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)


API_CONFIGS = {
    "nasa_firms": ("NASA_FIRMS_URL", "NASA_API_KEY", True),
    "openaq": ("OPENAQ_URL", "OPENAQ_API_KEY", True),
    "topography": ("TOPOGRAPHY_URL", "TOPOGRAPHY_API_KEY", True),
    "geofabrik": ("GEOFABRIK_URL", "GEOFABRIK_ROOT_API_KEY", True),
    "open_meteo": ("OPEN_METEO_URL", None, False),
    "api_6": ("COPERNICUS_URL", None, False),
}


def request_api(
    api_name: str,
    endpoint: str = "",
    *,
    method: str = "GET",
    params: Optional[Mapping[str, Any]] = None,
    json: Optional[Any] = None,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 30,
    response_format: str = "json",
    api_key_location: str = "header",
    api_key_header: str = "X-API-Key",
    api_key_parameter: str = "api_key",
) -> Any:
    """Realiza una petición HTTP y devuelve la respuesta JSON de una API configurada.

    `api_key_location` puede ser `header`, `query` o `path`. Para `path`, el
    endpoint debe incluir `{api_key}` donde la API espera la clave.
    """
    if api_name not in API_CONFIGS:
        raise ValueError(
            f"API desconocida: {api_name!r}. Opciones: {', '.join(API_CONFIGS)}"
        )
    if api_key_location not in {"header", "query", "path"}:
        raise ValueError("api_key_location debe ser 'header', 'query' o 'path'.")
    if response_format not in {"json", "content"}:
        raise ValueError("response_format debe ser 'json' o 'content'.")

    url_variable, key_variable, key_required = API_CONFIGS[api_name]
    base_url = os.getenv(url_variable, "").strip()
    if not base_url:
        raise ValueError(
            f"Configura {url_variable} en el archivo .env antes de llamar a {api_name}."
        )
    parsed_url = urlparse(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"{url_variable} debe contener una URL HTTP o HTTPS válida.")
    endpoint_url = urlparse(endpoint)
    if endpoint_url.scheme or endpoint_url.netloc:
        raise ValueError("endpoint debe ser una ruta relativa a la URL configurada.")

    api_key = os.getenv(key_variable, "").strip() if key_variable else ""
    if key_required and not api_key:
        raise ValueError(f"Falta configurar {key_variable} en el archivo .env.")

    request_headers: Dict[str, str] = dict(headers or {})
    request_params: Dict[str, Any] = dict(params or {})
    request_endpoint = endpoint.lstrip("/")
    if api_key:
        if api_key_location == "header":
            request_headers.setdefault(api_key_header, api_key)
        elif api_key_location == "query":
            request_params.setdefault(api_key_parameter, api_key)
        else:
            if "{api_key}" not in request_endpoint:
                raise ValueError(
                    "Con api_key_location='path', endpoint debe contener '{api_key}'."
                )
            request_endpoint = request_endpoint.replace("{api_key}", api_key)

    url = urljoin(base_url.rstrip("/") + "/", request_endpoint)
    response = requests.request(
        method=method.upper(),
        url=url,
        params=request_params,
        json=json,
        headers=request_headers,
        timeout=timeout,
    )
    response.raise_for_status()
    if response_format == "content":
        return response.content
    return response.json()