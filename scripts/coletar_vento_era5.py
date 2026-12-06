"""Coleta vento horário a 10 m para Baniyas, Síria."""
import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import requests

SAIDA_CSV = Path(__file__).resolve().parent.parent / "dados" / "aws_baniyas" / "vento_era5.csv"
URL_API = "https://archive-api.open-meteo.com/v1/archive"


def main(lat: float = 35.35, lon: float = 35.75, inicio: str = "2021-08-21", fim: str = "2021-09-08"):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": inicio,
        "end_date": fim,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    resp = requests.get(URL_API, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    linhas = []
    for t_str, vel, dir_met in zip(hourly["time"], hourly["wind_speed_10m"], hourly["wind_direction_10m"]):
        if vel is None or dir_met is None:
            continue
        # Convenção: direção meteorológica é DE ONDE sopra; vetor (u, v) é PARA ONDE sopra
        rad_para = math.radians((dir_met + 180.0) % 360.0)
        dt = datetime.strptime(t_str, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        linhas.append({
            "datetime_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timestamp_s": int(dt.timestamp()),
            "vel_ms": round(vel, 3),
            "dir_met_de_graus": round(dir_met, 1),
            "u10_ms": round(vel * math.sin(rad_para), 4),
            "v10_ms": round(vel * math.cos(rad_para), 4),
        })

    SAIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SAIDA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print(f"Vento ERA5 salvo em: {SAIDA_CSV} ({len(linhas)} horas)")


if __name__ == "__main__":
    main()
