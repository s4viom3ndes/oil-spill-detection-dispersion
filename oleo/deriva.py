"""Grandezas temporais e modelo físico de deriva pelo vento"""
import math


def angulo_entre_vetores(u1: float, v1: float, u2: float, v2: float) -> float:
    """Retorna o ângulo em graus [0, 180] entre dois vetores 2D."""
    n1, n2 = math.hypot(u1, v1), math.hypot(u2, v2)
    if n1 == 0.0 or n2 == 0.0:
        return float("nan")
    cos_theta = max(-1.0, min(1.0, (u1 * u2 + v1 * v2) / (n1 * n2)))
    return math.degrees(math.acos(cos_theta))


def simular_passo_temporal(atual: dict, prox: dict, u_vento: float, v_vento: float, alfa: float = 0.03) -> dict:
    """Compara o deslocamento observado entre duas passagens com o vento e o modelo de deriva."""
    dt_s = prox["timestamp_s"] - atual["timestamp_s"]
    dt_dias = dt_s / 86400.0

    dx_obs = prox["centroide_x_utm"] - atual["centroide_x_utm"]
    dy_obs = prox["centroide_y_utm"] - atual["centroide_y_utm"]
    dist_obs_m = math.hypot(dx_obs, dy_obs)

    x_prev = atual["centroide_x_utm"] + alfa * u_vento * dt_s
    y_prev = atual["centroide_y_utm"] + alfa * v_vento * dt_s
    erro_deriva_m = math.hypot(prox["centroide_x_utm"] - x_prev, prox["centroide_y_utm"] - y_prev)

    return {
        "data_t": atual["data"],
        "data_t1": prox["data"],
        "dt_dias": round(dt_dias, 2),
        "deslocamento_obs_km": round(dist_obs_m / 1000.0, 2),
        "azimute_obs_graus": round(math.degrees(math.atan2(dx_obs, dy_obs)) % 360.0, 1),
        "vel_aparente_ms": round(dist_obs_m / dt_s, 4),
        "taxa_area_ha_dia": round((prox["area_ha"] - atual["area_ha"]) / dt_dias, 2),
        "K_dispersao_m2s": round((prox["variancia_sigma2_m2"] - atual["variancia_sigma2_m2"]) / (4.0 * dt_s), 2),
        "u10_medio_ms": round(u_vento, 2),
        "v10_medio_ms": round(v_vento, 2),
        "azimute_vento_para_graus": round(math.degrees(math.atan2(u_vento, v_vento)) % 360.0, 1),
        "angulo_obs_vs_vento_graus": round(angulo_entre_vetores(dx_obs, dy_obs, u_vento, v_vento), 1),
        "erro_modelo_deriva_km": round(erro_deriva_m / 1000.0, 2),
        "erro_persistencia_km": round(dist_obs_m / 1000.0, 2),
    }
