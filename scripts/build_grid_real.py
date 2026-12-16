

"""Reconstruye grid_base desde los NetCDF de Copernicus y Sentinel-2.

No sobrescribe datos oficiales: requiere --output explÃ­cito.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import netCDF4
from pyproj import Transformer
from shapely.geometry import box
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BBOX, CRS_GPS, CRS_METRICO, CELL_SIZE_M, validar_contrato

def make_grid():
    zone = gpd.GeoDataFrame({"id":[1]}, geometry=[box(*BBOX)], crs=CRS_GPS).to_crs(CRS_METRICO)
    xmin, ymin, xmax, ymax = zone.total_bounds
    xs = np.arange(xmin, xmax, CELL_SIZE_M)
    ys = np.arange(ymin, ymax, CELL_SIZE_M)
    polygons = [box(x,y,x+CELL_SIZE_M,y+CELL_SIZE_M) for x in xs for y in ys]
    grid = gpd.GeoDataFrame({"cell_id":np.arange(len(polygons),dtype=np.int64)}, geometry=polygons, crs=CRS_METRICO)
    return grid, xmin, ymin, len(xs), len(ys)

def aggregate_raster(nc_path: Path, variable: str, grid, xmin, ymin, nx, ny, source_crs="EPSG:32630"):
    with netCDF4.Dataset(nc_path) as ds:
        arr = np.asarray(ds.variables[variable][0,:,:], dtype="float64")
        xx = np.asarray(ds.variables["x"][:], dtype="float64")
        yy = np.asarray(ds.variables["y"][:], dtype="float64")
    valid = np.isfinite(arr)
    X,Y = np.meshgrid(xx,yy)
    transformer = Transformer.from_crs(source_crs, CRS_METRICO, always_xy=True)
    X2,Y2 = transformer.transform(X[valid],Y[valid])
    ix = np.floor((X2-xmin)/CELL_SIZE_M).astype("int64")
    iy = np.floor((Y2-ymin)/CELL_SIZE_M).astype("int64")
    inside = (ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
    ids = ix[inside]*ny + iy[inside]
    values = arr[valid][inside]
    return pd.DataFrame({"cell_id":ids,"value":values}).groupby("cell_id").value.mean()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dem",type=Path,required=True,help="Copernicus GLO-30 NetCDF")
    parser.add_argument("--ndmi",type=Path,required=True,help="Sentinel-2 NDMI NetCDF filtrado")
    parser.add_argument("--output",type=Path,required=True,help="Salida GeoParquet (usar primero una ruta temporal)")
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"La salida ya existe y no se sobrescribira: {args.output}")
    if not args.dem.is_file() or not args.ndmi.is_file():
        raise FileNotFoundError("No se encuentra el NetCDF DEM o NDMI indicado")
    grid,xmin,ymin,nx,ny=make_grid()
    with netCDF4.Dataset(args.dem) as ds:
        dem=np.asarray(ds.variables["DEM"][0,:,:],dtype="float64")
        xx=np.asarray(ds.variables["x"][:],dtype="float64")
        yy=np.asarray(ds.variables["y"][:],dtype="float64")
    dem[~np.isfinite(dem)]=np.nan
    dy,dx=np.gradient(dem,30.0,30.0)
    slope=np.degrees(np.arctan(np.hypot(dx,dy)))
    valid=np.isfinite(slope)
    X,Y=np.meshgrid(xx,yy)
    transformer=Transformer.from_crs("EPSG:32630",CRS_METRICO,always_xy=True)
    X2,Y2=transformer.transform(X[valid],Y[valid])
    ix=np.floor((X2-xmin)/CELL_SIZE_M).astype("int64")
    iy=np.floor((Y2-ymin)/CELL_SIZE_M).astype("int64")
    inside=(ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
    slope_stats=pd.DataFrame({"cell_id":ix[inside]*ny+iy[inside],"slope":slope[valid][inside]}).groupby("cell_id").slope.mean()
    ndmi_stats=aggregate_raster(args.ndmi,"ndmi",grid,xmin,ymin,nx,ny)
    result=grid.merge(slope_stats.rename("slope_deg"),on="cell_id").merge(ndmi_stats.rename("ndmi_base"),on="cell_id")
    result=result[["cell_id","slope_deg","ndmi_base","geometry"]]
    validar_contrato(result,"grid_base")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_parquet(args.output,index=False)
    print(f"OK: {len(result):,} celdas; salida={args.output}; bytes={args.output.stat().st_size}")
if __name__=="__main__": main()
