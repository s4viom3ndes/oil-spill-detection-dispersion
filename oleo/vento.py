"""Vento a 10 m do ERA5 (via API histórica do Open-Meteo, sem chave) e um modelo simples de deriva.

Convenções:
- direção meteorológica = de ONDE o vento sopra (graus, horário a partir do norte);
- u (leste) e v (norte) = componentes do vetor para ONDE o ar se move:
      u = -velocidade · sen(direção),   v = -velocidade · cos(direção)
"""
import numpy as np
import pandas as pd
import requests

from .geo import deslocar

URL = "https://archive-api.open-meteo.com/v1/archive"


def baixar_grade(lats, lons, inicio, fim):
    """Vento horário (UTC) do ERA5 numa grade de pontos. Devolve (tempos, U, V) com U, V: (tempo, lat, lon)."""
    pontos = [(la, lo) for la in lats for lo in lons]
    parametros = {"latitude": ",".join(f"{la:.2f}" for la, _ in pontos),
                  "longitude": ",".join(f"{lo:.2f}" for _, lo in pontos),
                  "start_date": inicio, "end_date": fim, "hourly": "wind_speed_10m,wind_direction_10m",
                  "models": "era5", "wind_speed_unit": "ms", "timezone": "GMT"}
    resposta = requests.get(URL, params=parametros, timeout=120)
    resposta.raise_for_status()
    dados = resposta.json()
    if isinstance(dados, dict):
        dados = [dados]
    tempos = pd.to_datetime(dados[0]["hourly"]["time"], utc=True)
    U = np.zeros((len(tempos), len(lats), len(lons)))
    V = np.zeros_like(U)
    for k, d in enumerate(dados):
        i, j = divmod(k, len(lons))
        vel = np.array(d["hourly"]["wind_speed_10m"], float)
        direcao = np.radians(np.array(d["hourly"]["wind_direction_10m"], float))
        U[:, i, j] = -vel * np.sin(direcao)
        V[:, i, j] = -vel * np.cos(direcao)
    return tempos, U, V


class CampoVento:
    """Interpolação bilinear no espaço e linear no tempo de uma grade regular do ERA5."""

    def __init__(self, lats, lons, inicio, fim):
        self.lats, self.lons = np.asarray(lats, float), np.asarray(lons, float)
        self.tempos, self.U, self.V = baixar_grade(self.lats, self.lons, inicio, fim)
        self._t = np.array([t.timestamp() for t in self.tempos])     # segundos desde 1970 (UTC)

    def __call__(self, quando, lat, lon):
        t = pd.Timestamp(quando).timestamp()
        k = np.clip(np.searchsorted(self._t, t) - 1, 0, len(self._t) - 2)
        a = np.clip((t - self._t[k]) / (self._t[k + 1] - self._t[k]), 0, 1)

        def espaco(campo):
            fi = np.clip(np.interp(lat, self.lats, np.arange(len(self.lats))), 0, len(self.lats) - 1.001)
            fj = np.clip(np.interp(lon, self.lons, np.arange(len(self.lons))), 0, len(self.lons) - 1.001)
            i, j = int(fi), int(fj)
            di, dj = fi - i, fj - j
            return ((1 - di) * (1 - dj) * campo[i, j] + di * (1 - dj) * campo[i + 1, j]
                    + (1 - di) * dj * campo[i, j + 1] + di * dj * campo[i + 1, j + 1])

        u = (1 - a) * espaco(self.U[k]) + a * espaco(self.U[k + 1])
        v = (1 - a) * espaco(self.V[k]) + a * espaco(self.V[k + 1])
        return float(u), float(v)

    def media(self, inicio, fim, lat, lon, passo_h=1):
        """Vento médio (u, v) no ponto entre dois instantes."""
        horas = pd.date_range(pd.Timestamp(inicio), pd.Timestamp(fim), freq=f"{passo_h}h")
        uv = np.array([self(h, lat, lon) for h in horas])
        return uv.mean(axis=0)


def deriva(campo, lat, lon, inicio, fim, fator_vento=0.03, deflexao_graus=0.0, corrente=(0.0, 0.0), passo_s=900,
           terra=None):
    """Integra (Euler, passo de 15 min) a posição de uma partícula de óleo:

        velocidade = corrente + fator_vento · R(deflexão) · vento10m

    `deflexao_graus` > 0 gira o vetor do vento no sentido horário (efeito de Coriolis no hemisfério norte).

    `terra`: função opcional (lat, lon) -> True se o ponto está em terra (ex.: `oleo.deriva.MascaraTerra`).
    Com ela, a partícula **encalha**: se o próximo passo a levaria para terra, ela fica na última posição na água
    e não se move mais. Sem ela (padrão), a partícula atravessa a costa como se não existisse.

    Devolve um DataFrame com a trajetória (tempo, lat, lon, encalhada).
    """
    t, t_fim = pd.Timestamp(inicio), pd.Timestamp(fim)
    teta = np.radians(deflexao_graus)
    encalhada = False
    trajetoria = [(t, lat, lon, encalhada)]
    while t < t_fim:
        dt = min(passo_s, (t_fim - t).total_seconds())
        if not encalhada:
            u, v = campo(t, lat, lon)
            ur = u * np.cos(teta) + v * np.sin(teta)          # rotação horária
            vr = -u * np.sin(teta) + v * np.cos(teta)
            lat_n, lon_n = deslocar(lat, lon, (corrente[0] + fator_vento * ur) * dt, (corrente[1] + fator_vento * vr) * dt)
            if terra is not None and terra(lat_n, lon_n):
                encalhada = True
            else:
                lat, lon = lat_n, lon_n
        t = t + pd.Timedelta(seconds=dt)
        trajetoria.append((t, lat, lon, encalhada))
    return pd.DataFrame(trajetoria, columns=["tempo", "lat", "lon", "encalhada"])
