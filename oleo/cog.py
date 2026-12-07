"""Leitura de uma janela de um Cloud-Optimized GeoTIFF remoto (HTTP Range), em Python puro.

Usa `tifffile` só para interpretar o cabeçalho e descomprimir os blocos (tiles); os bytes de cada tile são
baixados com requisições HTTP "Range". Assim lemos poucos MB de um arquivo de centenas de MB, sem GDAL
(o rasterio não pôde ser usado nesta máquina: a DLL é bloqueada pelo Controle de Aplicativo do Windows).
"""
import io
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import requests
import tifffile

_SESSAO = requests.Session()


class _ArquivoHTTP(io.RawIOBase):
    """Arquivo somente leitura sobre HTTP, que baixa só os bytes pedidos."""

    def __init__(self, url):
        self.url = url
        resposta = _SESSAO.head(url, timeout=30, allow_redirects=True)
        resposta.raise_for_status()
        self.tamanho = int(resposta.headers["Content-Length"])
        self.posicao = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.posicao

    def seek(self, deslocamento, origem=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.posicao, io.SEEK_END: self.tamanho}[origem]
        self.posicao = base + deslocamento
        return self.posicao

    def readinto(self, buffer):
        if self.posicao >= self.tamanho:
            return 0
        fim = min(self.posicao + len(buffer), self.tamanho) - 1
        for tentativa in range(4):
            try:
                resposta = _SESSAO.get(self.url, headers={"Range": f"bytes={self.posicao}-{fim}"}, timeout=60)
                resposta.raise_for_status()
                break
            except requests.RequestException:
                if tentativa == 3:
                    raise
        dados = resposta.content
        buffer[:len(dados)] = dados
        self.posicao += len(dados)
        return len(dados)


@lru_cache(maxsize=32)
def _abrir(url):
    bruto = _ArquivoHTTP(url)
    tif = tifffile.TiffFile(io.BufferedReader(bruto, buffer_size=1 << 16))
    return bruto, tif


def niveis(url):
    """Lista (largura, altura) de cada nível: 0 = resolução cheia, 1, 2... = visões reduzidas (overviews)."""
    _, tif = _abrir(url)
    return [(nivel.shape[1], nivel.shape[0]) for nivel in tif.series[0].levels]


def ler_janela(url, coluna0, linha0, largura, altura, nivel=0):
    """Lê a janela [linha0:linha0+altura, coluna0:coluna0+largura] do nível pedido.

    Pixels fora da imagem voltam como 0 (o nodata do Sentinel-2). Devolve (altura, largura) ou
    (altura, largura, bandas).
    """
    bruto, tif = _abrir(url)
    pagina = tif.series[0].levels[nivel].keyframe
    if not pagina.is_tiled:
        raise ValueError("só GeoTIFF em tiles (COG) é suportado")
    tw, th = pagina.tilewidth, pagina.tilelength
    img_l, img_a = pagina.imagewidth, pagina.imagelength
    tiles_por_linha = -(-img_l // tw)
    amostras = pagina.samplesperpixel

    saida = np.zeros((altura, largura, amostras), dtype=pagina.dtype)
    c_ini, c_fim = max(coluna0, 0), min(coluna0 + largura, img_l)
    l_ini, l_fim = max(linha0, 0), min(linha0 + altura, img_a)
    if c_ini >= c_fim or l_ini >= l_fim:
        return saida.squeeze(-1) if amostras == 1 else saida

    tiles = [(ty, tx) for ty in range(l_ini // th, (l_fim - 1) // th + 1)
             for tx in range(c_ini // tw, (c_fim - 1) // tw + 1)]

    def baixar(tile):
        # cada tile é baixado com a sua própria requisição Range (permite baixar vários em paralelo)
        indice = tile[0] * tiles_por_linha + tile[1]
        deslocamento, nbytes = pagina.dataoffsets[indice], pagina.databytecounts[indice]
        if nbytes == 0:
            return tile, None
        for tentativa in range(4):
            try:
                r = _SESSAO.get(bruto.url, headers={"Range": f"bytes={deslocamento}-{deslocamento + nbytes - 1}"}, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                if tentativa == 3:
                    raise
        return tile, pagina.decode(r.content, indice, jpegtables=pagina.jpegtables)[0].reshape(th, tw, amostras)

    with ThreadPoolExecutor(max_workers=16) as executor:
        for (ty, tx), bloco in executor.map(baixar, tiles):
            if bloco is None:
                continue
            # recorte da interseção entre o tile e a janela
            y0, x0 = ty * th, tx * tw
            ya, yb = max(l_ini, y0), min(l_fim, y0 + th)
            xa, xb = max(c_ini, x0), min(c_fim, x0 + tw)
            saida[ya - linha0:yb - linha0, xa - coluna0:xb - coluna0] = bloco[ya - y0:yb - y0, xa - x0:xb - x0]
    return saida.squeeze(-1) if amostras == 1 else saida
