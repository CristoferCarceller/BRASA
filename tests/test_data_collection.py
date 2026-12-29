import os
import unittest
from unittest.mock import Mock, patch

import geopandas as gpd
import numpy as np
from shapely.geometry import box

import data_collection
from api_connexions import request_api
from config import CRS_GPS, CRS_METRICO


class CoordinateTransformerTests(unittest.TestCase):
    def test_transformer_round_trips_scalar_and_array_coordinates(self):
        x = np.array([500000.0, 501000.0])
        y = np.array([4410000.0, 4411000.0])

        longitude, latitude = data_collection.transformar_coordenadas(
            x, y, CRS_METRICO, CRS_GPS
        )
        restored_x, restored_y = data_collection.transformar_coordenadas(
            longitude, latitude, CRS_GPS, CRS_METRICO
        )

        np.testing.assert_allclose(restored_x, x, atol=1e-6)
        np.testing.assert_allclose(restored_y, y, atol=1e-6)


class ApiCollectionTests(unittest.TestCase):
    @staticmethod
    def _grid():
        transform = data_collection.transformar_coordenadas
        x, y = transform(-0.85, 39.15, CRS_GPS, CRS_METRICO)
        return gpd.GeoDataFrame(
            {"cell_id": [7]},
            geometry=[box(x - 100, y - 100, x + 100, y + 100)],
            crs=CRS_METRICO,
        )

    def test_open_meteo_converts_wind_and_keeps_hourly_records(self):
        response = {
            "hourly": {
                "time": ["2026-12-16T10:00", "2026-12-16T11:00"],
                "wind_speed_80m": [10.0, 10.0],
                "wind_direction_80m": [0.0, 90.0],
                "wind_gusts_10m": [12.0, 13.0],
                "temperature_2m": [20.0, 21.0],
                "dewpoint_2m": [10.0, 11.0],
                "precipitation": [0.0, 0.1],
            }
        }
        with patch("data_collection.request_api", return_value=response):
            weather = data_collection.obtener_meteorologia(self._grid())

        self.assertEqual(len(weather), 2)
        self.assertEqual(weather["cell_id"].tolist(), [7, 7])
        self.assertAlmostEqual(weather["wind_v"].iloc[0], -10.0)
        self.assertAlmostEqual(weather["wind_u"].iloc[1], -10.0)
        self.assertEqual(str(weather["timestamp"].dt.tz), "UTC")

    def test_topography_dem_is_converted_to_cell_slope(self):
        dem = (
            "ncols 3\n"
            "nrows 3\n"
            "xllcorner -1\n"
            "yllcorner 39\n"
            "cellsize 0.1\n"
            "NODATA_value -9999\n"
            "0 100 200\n"
            "0 100 200\n"
            "0 100 200\n"
        ).encode("ascii")
        with patch("data_collection.request_api", return_value=dem):
            grid = data_collection.obtener_pendientes(self._grid())

        self.assertGreater(grid["slope_deg"].iloc[0], 0)
        self.assertLess(grid["slope_deg"].iloc[0], 1)

    def test_api_client_can_return_binary_responses(self):
        response = Mock()
        response.content = b"dem bytes"
        with patch.dict(os.environ, {"OPEN_METEO_URL": "https://api.open-meteo.com"}):
            with patch("api_connexions.requests.request", return_value=response):
                result = request_api(
                    "open_meteo", "v1/forecast", response_format="content"
                )

        self.assertEqual(result, b"dem bytes")


if __name__ == "__main__":
    unittest.main()
