"""Reconstruye el histórico horario desde CSV VIIRS y JSON Open-Meteo."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CRS_GPS, CRS_METRICO, validar_contrato

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--grid",type=Path,required=True)
    ap.add_argument("--firms-dir",type=Path,required=True)
    ap.add_argument("--weather-json",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError(f"La salida ya existe y no se sobrescribira: {a.output}")
    for source in (a.grid, a.firms_dir, a.weather_json):
        if not source.exists(): raise FileNotFoundError(f"No existe la entrada: {source}")
    grid=gpd.read_parquet(a.grid)
    if grid.crs is None or grid.crs.to_epsg()!=25830: raise ValueError("La rejilla debe estar en EPSG:25830")
    # Cargar y asignar cada detección FIRMS a su celda mediante intersección espacial.
    parts=[]
    for f in sorted(a.firms_dir.glob("VIIRS_*_SP_202208*.csv")):
        d=pd.read_csv(f)
        if not d.empty: parts.append(d)
    if not parts: raise ValueError("No hay detecciones FIRMS en los CSV indicados")
    fires=pd.concat(parts,ignore_index=True)
    pts=gpd.GeoDataFrame(fires,geometry=gpd.points_from_xy(fires.longitude,fires.latitude),crs=CRS_GPS).to_crs(CRS_METRICO)
    joined=gpd.sjoin(pts,grid[["cell_id","geometry"]],how="inner",predicate="within")
    hh=(joined.acq_time.astype(int)//100).astype(str).str.zfill(2)
    mm=(joined.acq_time.astype(int)%100).astype(str).str.zfill(2)
    joined["timestamp"]=pd.to_datetime(joined.acq_date.astype(str)+" "+hh+":"+mm,format="%Y-%m-%d %H:%M").dt.floor("h")
    fires_h=joined.groupby(["cell_id","timestamp"],as_index=False).agg(frp=("frp","max"))
    # Asignar a cada celda la serie Open-Meteo del punto más cercano en EPSG:25830.
    records=json.loads(a.weather_json.read_text(encoding="utf-8"))
    if not isinstance(records,list) or not records: raise ValueError("El JSON meteorologico debe contener una lista de ubicaciones")
    required_weather={"time","wind_speed_80m","wind_direction_80m","wind_gusts_10m"}
    for item in records:
        if not required_weather.issubset(item.get("hourly",{})): raise ValueError("Faltan variables horarias requeridas en Open-Meteo")
        if len({len(item["hourly"][k]) for k in required_weather}) != 1: raise ValueError("Longitudes incompatibles en serie Open-Meteo")
    centers=gpd.GeoSeries(grid.geometry.centroid,crs=CRS_METRICO)
    meteo_pts=gpd.GeoSeries([Point(r["longitude"],r["latitude"]) for r in records],crs=CRS_GPS).to_crs(CRS_METRICO)
    xy=np.column_stack([centers.x,centers.y]); mxy=np.column_stack([meteo_pts.x,meteo_pts.y])
    nearest=np.square(xy[:,None,:]-mxy[None,:,:]).sum(axis=2).argmin(axis=1)
    times=pd.to_datetime(records[0]["hourly"]["time"])
    weather=[]
    for i,j in enumerate(nearest):
        h=records[int(j)]["hourly"]
        speed=np.asarray(h["wind_speed_80m"],float)/3.6
        direction=np.deg2rad(np.asarray(h["wind_direction_80m"],float))
        weather.append(pd.DataFrame({"cell_id":int(grid.iloc[i].cell_id),"timestamp":times,
          "wind_u":-speed*np.sin(direction),"wind_v":-speed*np.cos(direction),
          "wind_gusts":np.asarray(h["wind_gusts_10m"],float)/3.6}))
    weather=pd.concat(weather,ignore_index=True)
    # Se excluyen las tres últimas horas: no existe ventana futura completa T+3.
    hours=pd.date_range("2022-08-15 00:00","2022-08-20 23:00",freq="h")[:-3]
    base=pd.MultiIndex.from_product([grid.cell_id,hours],names=["cell_id","timestamp"]).to_frame(index=False)
    out=base.merge(fires_h,on=["cell_id","timestamp"],how="left").merge(weather,on=["cell_id","timestamp"],how="left")
    out["active_fire"]=out.frp.notna().astype("int8"); out["frp"]=out.frp.fillna(0.0)
    out=out.merge(grid[["cell_id","slope_deg","ndmi_base"]],on="cell_id",how="left").sort_values(["timestamp","cell_id"]).reset_index(drop=True)
    wide=out.pivot(index="timestamp",columns="cell_id",values="active_fire").sort_index()
    future=np.maximum.reduce([wide.shift(-i).to_numpy() for i in (1,2,3)])
    target=((wide.to_numpy()==0)&(future==1)).astype("int8")
    target=pd.DataFrame(target,index=wide.index,columns=wide.columns).stack().rename("target_burn_3h").reset_index()
    out=out.merge(target,on=["timestamp","cell_id"],how="left")
    out["target_burn_3h"]=out.target_burn_3h.astype("int8")
    out=out[["cell_id","timestamp","active_fire","frp","wind_u","wind_v","wind_gusts","slope_deg","ndmi_base","target_burn_3h"]]
    validar_contrato(out,"historico_train")
    a.output.parent.mkdir(parents=True,exist_ok=True); out.to_parquet(a.output,index=False)
    print(f"OK {len(out):,} filas | activas {int(out.active_fire.sum()):,} | positivos {int(out.target_burn_3h.sum()):,} | {a.output}")
if __name__=="__main__": main()
