"""Grandezas da evolução entre duas passagens, máscara de terra e previsão da deriva por partículas.

Partiu do módulo de deriva do Paulo (PR #1, `oleo/deriva.py`). Mudanças em relação ao original:
- o espalhamento entre passagens chama-se **K aparente** (K_ap = Δσ² / 4Δt). Ele só é um coeficiente de difusão
  se a mancha for sempre a mesma e se espalhar livremente. Junto à costa, σ² cresce porque o óleo se estende ao
  longo dela (a costa limita o espalhamento) e cai quando o óleo encalha, evapora ou sai do campo de visão;
- a previsão usa partículas soltas na mancha e o vento ERA5 interpolado hora a hora (`oleo.vento`), e não um
  ponto só com o vento médio;
- a previsão pode respeitar a costa (`MascaraTerra`): a partícula que chega na terra encalha.
"""
import math

import cv2
import numpy as np
import pandas as pd

from .geo import latlon_para_utm, utm_para_latlon
from .vento import deriva


def azimute(dx, dy):
    """Rumo (graus, horário a partir do norte) do vetor (leste, norte)."""
    return math.degrees(math.atan2(dx, dy)) % 360.0


def angulo_entre(u1, v1, u2, v2):
    """Ângulo em graus [0, 180] entre dois vetores 2D (NaN se algum for nulo)."""
    n1, n2 = math.hypot(u1, v1), math.hypot(u2, v2)
    if n1 == 0.0 or n2 == 0.0:
        return float("nan")
    return math.degrees(math.acos(max(-1.0, min(1.0, (u1 * u2 + v1 * v2) / (n1 * n2)))))


def evolucao_par(atual, prox):
    """Grandezas observadas entre duas passagens.

    `atual` e `prox`: dicionários com `tempo` (Timestamp UTC), `leste`, `norte` (centroide em UTM, m),
    `area_km2` e `variancia_m2` (σ² = σ²_maior + σ²_menor).
    """
    dt = (pd.Timestamp(prox["tempo"]) - pd.Timestamp(atual["tempo"])).total_seconds()
    dx, dy = prox["leste"] - atual["leste"], prox["norte"] - atual["norte"]
    distancia = math.hypot(dx, dy)
    return {"dt_dias": dt / 86400, "deslocamento_km": distancia / 1e3, "rumo_graus": azimute(dx, dy),
            "vel_aparente_cms": 100 * distancia / dt,
            "taxa_area_km2_dia": (prox["area_km2"] - atual["area_km2"]) / (dt / 86400),
            "K_aparente_m2s": (prox["variancia_m2"] - atual["variancia_m2"]) / (4 * dt)}


def terra_de_validos(validos, fator=4):
    """Máscara de terra a partir das máscaras de água válida de várias passagens.

    Um pixel é água se foi água válida (sem nuvem, sem sombra) em pelo menos uma passagem. O mar é o maior
    conjunto conexo de água; todo o resto é terra (lagos e reservatórios no continente também viram terra, o que
    não importa para a deriva). A máscara sai reduzida por `fator` (ex.: 10 m -> 40 m).
    """
    uniao = None
    for valido in validos:
        h, w = valido.shape[0] // fator, valido.shape[1] // fator
        v = valido[:h * fator, :w * fator].reshape(h, fator, w, fator).mean(axis=(1, 3)) > 0.5
        uniao = v if uniao is None else (uniao | v)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(uniao.astype(np.uint8), connectivity=8)
    mar = rotulos == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ~mar


class MascaraTerra:
    """Consulta (lat, lon) -> está em terra? numa grade UTM.

    Fora da grade vale a célula da borda mais próxima: a leste da área de Baniyas a borda é terra (Síria), e ao
    norte, oeste e sul é mar, então a costa continua reta para fora da grade. Isso evita contar como "mar" uma
    partícula que o vento levou para dentro do continente além da borda.
    """

    def __init__(self, terra, leste0, norte1, resolucao, zona=36):
        self.terra, self.leste0, self.norte1, self.resolucao, self.zona = terra, leste0, norte1, resolucao, zona

    def __call__(self, lat, lon):
        leste, nort = latlon_para_utm(lat, lon, self.zona)
        col = int((float(leste) - self.leste0) // self.resolucao)
        lin = int((self.norte1 - float(nort)) // self.resolucao)
        lin = min(max(lin, 0), self.terra.shape[0] - 1)
        col = min(max(col, 0), self.terra.shape[1] - 1)
        return bool(self.terra[lin, col])


def sortear_particulas(mascara, leste0, norte1, resolucao, n=200, semente=0, zona=36):
    """`n` pontos (lat, lon) sorteados entre os pixels da máscara (sem reposição)."""
    lin, col = np.nonzero(mascara)
    rng = np.random.default_rng(semente)
    escolha = rng.choice(len(lin), min(n, len(lin)), replace=False)
    return utm_para_latlon(leste0 + (col[escolha] + 0.5) * resolucao, norte1 - (lin[escolha] + 0.5) * resolucao, zona)


def prever(campo, lats, lons, inicio, fim, fator_vento=0.03, deflexao_graus=0.0, terra=None, passo_s=1800, zona=36):
    """Posição final de cada partícula. Devolve (leste, norte, encalhada), arrays com uma entrada por partícula."""
    finais = [deriva(campo, la, lo, inicio, fim, fator_vento=fator_vento, deflexao_graus=deflexao_graus,
                     passo_s=passo_s, terra=terra).iloc[-1] for la, lo in zip(lats, lons)]
    lat = np.array([f["lat"] for f in finais], float)
    lon = np.array([f["lon"] for f in finais], float)
    leste, nort = latlon_para_utm(lat, lon, zona)
    return leste, nort, np.array([bool(f["encalhada"]) for f in finais])
