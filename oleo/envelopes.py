"""Envelopes manuais: polígonos desenhados à mão em volta da região onde o óleo é visível numa imagem.

Um envelope é uma **interpretação visual**: marca até onde a mancha se estende (abrangência), incluindo a água
entre os filamentos. Por isso a área de um envelope é um **limite superior** da área de óleo, e a área detectada
pela U-Net (recall de 0,56) é um **limite inferior**. Os dois juntos dão uma faixa.

Os envelopes ficam num GeoJSON (RFC 7946: longitude/latitude WGS84), um polígono por feição, com as propriedades:

- `data` (AAAA-MM-DD): passagem do Sentinel-2 em que foi desenhado;
- `autor`: quem desenhou;
- `usar` (bool): se entra na análise; `false` quando a feição foi descartada;
- `nota`: o motivo do descarte ou qualquer observação.

O arquivo é pequeno, independe da grade da imagem e abre em qualquer SIG (QGIS, geojson.io).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .geo import latlon_para_utm, utm_para_latlon


def carregar(caminho, zona=36, norte=True):
    """Lê o GeoJSON e devolve {data: {"poligonos": [array (n, 2) em UTM (leste, norte)], "usar", "autor", "nota"}}."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    envelopes = {}
    for feicao in dados["features"]:
        p = feicao["properties"]
        anel = np.array(feicao["geometry"]["coordinates"][0], dtype=float)       # (lon, lat), anel externo
        leste, nort = latlon_para_utm(anel[:, 1], anel[:, 0], zona, norte)
        item = envelopes.setdefault(p["data"], {"poligonos": [], "usar": p.get("usar", True),
                                                "autor": p.get("autor", ""), "nota": p.get("nota", "")})
        item["poligonos"].append(np.c_[leste, nort])
    return envelopes


def salvar(caminho, envelopes, zona=36, norte=True, descricao=""):
    """Grava o dicionário de `carregar` (vértices em UTM) como GeoJSON em longitude/latitude."""
    feicoes = []
    for data in sorted(envelopes):
        item = envelopes[data]
        for poligono in item["poligonos"]:
            poligono = np.asarray(poligono, dtype=float)
            lat, lon = utm_para_latlon(poligono[:, 0], poligono[:, 1], zona, norte)
            anel = [[round(float(a), 6), round(float(b), 6)] for a, b in zip(lon, lat)]
            if anel[0] != anel[-1]:
                anel.append(anel[0])                                              # GeoJSON: anel fechado
            feicoes.append({"type": "Feature",
                            "properties": {"data": data, "autor": item.get("autor", ""),
                                           "usar": bool(item.get("usar", True)), "nota": item.get("nota", "")},
                            "geometry": {"type": "Polygon", "coordinates": [anel]}})
    colecao = {"type": "FeatureCollection", "descricao": descricao, "features": feicoes}
    Path(caminho).write_text(json.dumps(colecao, ensure_ascii=False, indent=1), encoding="utf-8")


def rasterizar(poligonos, leste0, norte1, largura, altura, resolucao):
    """Máscara booleana (altura, largura) dos polígonos (UTM) numa grade com canto superior esquerdo (leste0, norte1)."""
    mascara = np.zeros((altura, largura), np.uint8)
    for poligono in poligonos:
        poligono = np.asarray(poligono, dtype=float)
        # coordenada -> índice do pixel (o centro do pixel j fica em leste0 + (j + 0,5)·resolução)
        col = (poligono[:, 0] - leste0) / resolucao - 0.5
        lin = (norte1 - poligono[:, 1]) / resolucao - 0.5
        cv2.fillPoly(mascara, [np.round(np.c_[col, lin]).astype(np.int32)], 1)
    return mascara.astype(bool)


def vetorizar(mascara, leste0, norte1, resolucao, area_minima_px=2000, tolerancia_px=2.0):
    """Contornos externos de uma máscara (polígonos em UTM). Usado para converter máscaras desenhadas em raster.

    `area_minima_px` descarta pedaços pequenos; `tolerancia_px` simplifica o contorno (Douglas-Peucker).
    Os buracos (por exemplo, nuvens dentro do polígono) não são guardados: a área válida de cada passagem já os
    exclui quando o envelope é cruzado com a máscara de água.
    """
    contornos, _ = cv2.findContours(np.asarray(mascara).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    poligonos = []
    for contorno in contornos:
        if cv2.contourArea(contorno) < area_minima_px:
            continue
        xy = cv2.approxPolyDP(contorno, tolerancia_px, True)[:, 0, :].astype(float)
        poligonos.append(np.c_[leste0 + (xy[:, 0] + 0.5) * resolucao, norte1 - (xy[:, 1] + 0.5) * resolucao])
    return poligonos
