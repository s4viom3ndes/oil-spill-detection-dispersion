"""Conversões geográficas em numpy puro: UTM <-> latitude/longitude (WGS84) e distâncias.

Fórmulas de Krüger (série em n), como em Karney (2011) / "Transverse Mercator with an accuracy of a few
nanometers"; erro < 1 mm dentro da zona UTM. Evita depender do pyproj/GDAL.
"""
import numpy as np

_A = 6378137.0
_F = 1 / 298.257223563
_K0 = 0.9996
_N = _F / (2 - _F)
_A_RET = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
_ALFA = [_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16, 13 * _N ** 2 / 48 - 3 * _N ** 3 / 5, 61 * _N ** 3 / 240]
_BETA = [_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96, _N ** 2 / 48 + _N ** 3 / 15, 17 * _N ** 3 / 480]
_DELTA = [2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3, 7 * _N ** 2 / 3 - 8 * _N ** 3 / 5, 56 * _N ** 3 / 15]
_E = np.sqrt(_F * (2 - _F))


def zona_utm(epsg):
    """EPSG 326ZZ (hemisfério norte) ou 327ZZ (sul) -> (zona, norte?)."""
    return epsg % 100, epsg // 100 == 326


def latlon_para_utm(lat, lon, zona, norte=True):
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    lon0 = np.radians(6 * zona - 183)
    t = np.sinh(np.arctanh(np.sin(lat)) - 2 * np.sqrt(_N) / (1 + _N) * np.arctanh(2 * np.sqrt(_N) / (1 + _N) * np.sin(lat)))
    xi = np.arctan2(t, np.cos(lon - lon0))
    eta = np.arctanh(np.sin(lon - lon0) / np.sqrt(1 + t ** 2))
    x = eta + sum(a * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j, a in enumerate(_ALFA, 1))
    y = xi + sum(a * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j, a in enumerate(_ALFA, 1))
    leste = 500000 + _K0 * _A_RET * x
    nort = _K0 * _A_RET * y + (0 if norte else 10000000)
    return leste, nort


def utm_para_latlon(leste, nort, zona, norte=True):
    xi = (np.asarray(nort, float) - (0 if norte else 10000000)) / (_K0 * _A_RET)
    eta = (np.asarray(leste, float) - 500000) / (_K0 * _A_RET)
    xi_l = xi - sum(b * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j, b in enumerate(_BETA, 1))
    eta_l = eta - sum(b * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j, b in enumerate(_BETA, 1))
    chi = np.arcsin(np.sin(xi_l) / np.cosh(eta_l))
    lat = chi + sum(d * np.sin(2 * j * chi) for j, d in enumerate(_DELTA, 1))
    lon = np.radians(6 * zona - 183) + np.arctan2(np.sinh(eta_l), np.cos(xi_l))
    return np.degrees(lat), np.degrees(lon)


def distancia_rumo(lat1, lon1, lat2, lon2):
    """Distância (m, esfera de raio médio) e rumo (graus, horário a partir do norte) de 1 para 2."""
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    distancia = 2 * 6371008.8 * np.arcsin(np.sqrt(a))
    rumo = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360
    return distancia, rumo


def deslocar(lat, lon, leste_m, norte_m):
    """Desloca um ponto por (leste, norte) em metros (aproximação local, boa para dezenas de km)."""
    raio = 6371008.8
    return lat + np.degrees(norte_m / raio), lon + np.degrees(leste_m / (raio * np.cos(np.radians(lat))))
