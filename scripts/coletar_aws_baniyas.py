"""Busca e recorta cenas Sentinel-2 L2A (AWS Earth Search) do derramamento
de Baniyas, Síria (agosto/setembro de 2021).

Baixa apenas a janela geográfica de interesse via COG (Cloud-Optimized GeoTIFF)
para as bandas B02 (blue), B04 (red), B11 (swir16) e SCL, reamostrando B11 e
SCL para 10 m, e registra os metadados em dados/aws_baniyas/catalogo_cenas.csv.
"""
import csv
import os
from pathlib import Path

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLECAO = "sentinel-2-l2a"

# Região costeira e mar aberto entre Baniyas (35.18N, 35.94E) e Latakia, Síria
BBOX_WGS84 = (35.25, 35.05, 36.05, 35.70)  # (lon_min, lat_min, lon_max, lat_max)
INTERVALO_DATAS = "2021-08-20/2021-09-15"
MAX_NUVEM_CENA = 40.0

DEST = Path(__file__).resolve().parent.parent / "dados" / "aws_baniyas"


def ler_recorte(href, bbox_wgs84, shape_alvo=None, resampling=Resampling.bilinear):
    """Lê apenas a janela do bbox_wgs84 de um COG remoto."""
    with rasterio.open(href) as src:
        left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox_wgs84)
        janela = from_bounds(left, bottom, right, top, transform=src.transform)
        janela = janela.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if janela.width <= 0 or janela.height <= 0:
            return None, None

        if shape_alvo is None:
            dados = src.read(1, window=janela)
            transform = src.window_transform(janela)
        else:
            dados = src.read(
                1,
                window=janela,
                out_shape=shape_alvo,
                resampling=resampling,
            )
            transform = rasterio.transform.from_bounds(
                left, bottom, right, top, shape_alvo[1], shape_alvo[0]
            )

        perfil = src.profile.copy()
        perfil.update(
            driver="GTiff",
            height=dados.shape[0],
            width=dados.shape[1],
            transform=transform,
            compress="deflate",
        )
        return dados, perfil


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    catalogo = Client.open(STAC_URL)

    busca = catalogo.search(
        collections=[COLECAO],
        bbox=BBOX_WGS84,
        datetime=INTERVALO_DATAS,
        query={"eo:cloud_cover": {"lt": MAX_NUVEM_CENA}},
    )
    itens = sorted(busca.items(), key=lambda it: it.datetime)
    print(f"Cenas encontradas no catálogo: {len(itens)}")

    registros = []
    for item in itens:
        data_str = item.datetime.strftime("%Y-%m-%d")
        hora_utc = item.datetime.strftime("%Y-%m-%dT%H:%M:%SZ")
        tile = item.properties.get("grid:code", item.id.split("_")[1])
        satelite = item.properties.get("platform", "")
        nuvem_cena = float(item.properties.get("eo:cloud_cover", -1))

        b04, perfil_10m = ler_recorte(item.assets["red"].href, BBOX_WGS84)
        if b04 is None:
            continue

        shape_10m = b04.shape
        b02, _ = ler_recorte(
            item.assets["blue"].href, BBOX_WGS84, shape_alvo=shape_10m, resampling=Resampling.bilinear
        )
        b11, _ = ler_recorte(
            item.assets["swir16"].href, BBOX_WGS84, shape_alvo=shape_10m, resampling=Resampling.bilinear
        )
        scl, _ = ler_recorte(
            item.assets["scl"].href, BBOX_WGS84, shape_alvo=shape_10m, resampling=Resampling.nearest
        )

        # Classes SCL: 3=sombra nuvem, 4=vegetação, 5=solo, 8/9/10=nuvem, 0=sem dado
        validos = scl > 0
        if validos.sum() == 0:
            continue
        pct_nuvem_sombra = 100.0 * np.isin(scl[validos], [3, 8, 9, 10]).mean()
        pct_agua = 100.0 * (scl[validos] == 6).mean()

        pasta_cena = DEST / f"{data_str}_{item.id}"
        pasta_cena.mkdir(parents=True, exist_ok=True)

        perfil_comp = perfil_10m.copy()
        perfil_comp.update(count=3, dtype=b04.dtype)
        with rasterio.open(pasta_cena / "composicao_B4_B2_B11.tif", "w", **perfil_comp) as dst:
            dst.write(b04, 1)
            dst.write(b02, 2)
            dst.write(b11, 3)

        perfil_scl = perfil_10m.copy()
        perfil_scl.update(count=1, dtype=scl.dtype)
        with rasterio.open(pasta_cena / "scl.tif", "w", **perfil_scl) as dst:
            dst.write(scl, 1)

        registros.append({
            "id": item.id,
            "data": data_str,
            "datetime_utc": hora_utc,
            "satelite": satelite,
            "tile": tile,
            "crs": str(perfil_10m["crs"]),
            "largura_px": shape_10m[1],
            "altura_px": shape_10m[0],
            "nuvem_tile_pct": round(nuvem_cena, 2),
            "nuvem_sombra_recorte_pct": round(pct_nuvem_sombra, 2),
            "agua_recorte_pct": round(pct_agua, 2),
            "pasta": pasta_cena.name,
        })
        print(
            f"[OK] {data_str} | {item.id} | nuvem recorte: {pct_nuvem_sombra:.1f}% | água: {pct_agua:.1f}%"
        )

    if registros:
        csv_path = DEST / "catalogo_cenas.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(registros[0].keys()))
            writer.writeheader()
            writer.writerows(registros)
        print(f"\nCatálogo salvo em: {csv_path} ({len(registros)} cenas)")


if __name__ == "__main__":
    main()
