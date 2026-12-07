"""Busca de imagens Sentinel-2 L2A na AWS (Earth Search) e leitura de bandas numa janela UTM."""
import cv2
import numpy as np
from pystac_client import Client

from . import cog

CATALOGO = "https://earth-search.aws.element84.com/v1"

# nome do asset no Earth Search -> banda Sentinel-2
ASSETS = {"B2": "blue", "B4": "red", "B11": "swir16", "SCL": "scl"}

# Classes da SCL (Scene Classification Layer do Sen2Cor)
SCL_NOMES = {0: "sem dado", 1: "saturado/defeituoso", 2: "área escura", 3: "sombra de nuvem", 4: "vegetação",
             5: "solo exposto", 6: "água", 7: "não classificado", 8: "nuvem (prob. média)",
             9: "nuvem (prob. alta)", 10: "cirrus", 11: "neve/gelo"}
# O que NÃO pode ser óleo: sem dado, terra, nuvem, sombra de nuvem, cirrus, neve
SCL_EXCLUIR = (0, 1, 3, 4, 5, 8, 9, 10, 11)


def buscar(bbox, periodo, tiles=None):
    """Itens L2A no período; um por (data, tile), preferindo a versão reprocessada mais recente."""
    itens = Client.open(CATALOGO).search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=periodo,
                                         max_items=500).items()
    escolhidos = {}
    for item in itens:
        tile = item.id.split("_")[1]
        if tiles and tile not in tiles:
            continue
        chave = (item.datetime.date().isoformat(), tile)
        if chave not in escolhidos or item.id.split("_")[3] > escolhidos[chave].id.split("_")[3]:
            escolhidos[chave] = item
    return escolhidos


def _ler_asset(item, nome_asset, leste0, norte1, largura, altura, resolucao):
    """Lê um asset recortado na grade (leste0, norte1, resolucao) com largura x altura pixels."""
    asset = item.assets[nome_asset]
    t = asset.extra_fields["proj:transform"]          # [res, 0, E_sup_esq, 0, -res, N_sup_esq]
    res_nativa = int(t[0])
    fator = resolucao / res_nativa
    if fator >= 1:                                     # mesma resolução (ou mais grossa via overview)
        nivel = {1: 0, 2: 1, 4: 2, 8: 3}[int(fator)]
        col0 = int(round((leste0 - t[2]) / resolucao))
        lin0 = int(round((t[5] - norte1) / resolucao))
        return cog.ler_janela(asset.href, col0, lin0, largura, altura, nivel=nivel), asset
    # banda mais grossa que a grade pedida (ex.: B11 20 m -> 10 m): lê na nativa e amplia
    passo = int(round(1 / fator))
    col0 = int(np.floor((leste0 - t[2]) / res_nativa))
    lin0 = int(np.floor((t[5] - norte1) / res_nativa))
    bruto = cog.ler_janela(asset.href, col0, lin0, -(-largura // passo) + 2, -(-altura // passo) + 2)
    return bruto, asset


def ler_bandas(item, leste0, norte1, largura, altura, resolucao=10):
    """Reflectância de B4, B2, B11 (float32, NaN = sem dado) e a SCL, todas na grade de 10 m pedida."""
    saida = {}
    for banda, nome in ASSETS.items():
        bruto, asset = _ler_asset(item, nome, leste0, norte1, largura, altura, resolucao)
        res_nativa = int(asset.extra_fields["proj:transform"][0])
        if res_nativa > resolucao:
            passo = res_nativa // resolucao
            t = asset.extra_fields["proj:transform"]
            # posição da grade pedida dentro do bloco nativo (em pixels nativos)
            dx = (leste0 - (t[2] + np.floor((leste0 - t[2]) / res_nativa) * res_nativa)) / res_nativa
            dy = ((t[5] - np.floor((t[5] - norte1) / res_nativa) * res_nativa) - norte1) / res_nativa
            interp = cv2.INTER_NEAREST if banda == "SCL" else cv2.INTER_LINEAR
            # centro do pixel fino j -> coordenada nativa (j + 0.5)/passo + dx - 0.5
            mapa_x = ((np.arange(largura) + 0.5) / passo + dx - 0.5).astype(np.float32)
            mapa_y = ((np.arange(altura) + 0.5) / passo + dy - 0.5).astype(np.float32)
            mx, my = np.meshgrid(mapa_x, mapa_y)
            fonte = bruto.astype(np.float32)
            if banda != "SCL":
                fonte[bruto == 0] = np.nan
            bruto = cv2.remap(fonte, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)
        if banda == "SCL":
            saida[banda] = np.nan_to_num(bruto).astype(np.uint8)
            continue
        info = asset.extra_fields.get("raster:bands", [{}])[0]
        escala, deslocamento = info.get("scale", 1e-4), info.get("offset", 0.0)
        if item.properties.get("earthsearch:boa_offset_applied"):
            # nos itens reprocessados (baseline 05.00) o Earth Search já removeu o +1000 dos números digitais,
            # mas o metadado ainda traz offset = -0,1: aplicá-lo de novo daria reflectância negativa na água
            deslocamento = 0.0
        valores = np.asarray(bruto, dtype=np.float32)
        nodata = np.isnan(valores) | (valores == 0)
        refl = valores * escala + deslocamento
        refl[nodata] = np.nan
        saida[banda] = refl
    saida["composicao"] = np.dstack([saida["B4"], saida["B2"], saida["B11"]])
    return saida


def ler_mosaico(itens, leste0, norte1, largura, altura, resolucao=10):
    """Como `ler_bandas`, juntando vários tiles da mesma passagem (o primeiro da lista tem prioridade)."""
    mosaico = None
    for item in itens:
        b = ler_bandas(item, leste0, norte1, largura, altura, resolucao)
        if mosaico is None:
            mosaico = b
            continue
        falta = ~np.isfinite(mosaico["composicao"]).all(axis=2) & np.isfinite(b["composicao"]).all(axis=2)
        mosaico["composicao"][falta] = b["composicao"][falta]
        mosaico["SCL"][falta] = b["SCL"][falta]
    return mosaico
