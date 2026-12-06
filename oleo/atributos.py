"""Cálculo dos atributos morfológicos da pluma."""
import math
import numpy as np


def extrair_atributos(mascara: np.ndarray, origem_utm: tuple[float, float], pixel_m: float = 10.0) -> dict | None:
    """Extrai área, centroide métrico (UTM), eixos da elipse, orientação e variância espacial."""
    ys, xs = np.nonzero(mascara == 1)
    n_px = int(len(xs))
    if n_px < 10:
        return None

    u_px, v_px = float(xs.mean()), float(ys.mean())
    x0, y0 = origem_utm
    x_utm = x0 + (u_px + 0.5) * pixel_m
    y_utm = y0 - (v_px + 0.5) * pixel_m

    dx = (xs - u_px) * pixel_m
    dy = -(ys - v_px) * pixel_m
    autovalores, autovetores = np.linalg.eigh(np.cov(np.vstack([dx, dy])))

    idx_maior = int(np.argmax(autovalores))
    l_maior = max(float(autovalores[idx_maior]), 0.0)
    l_menor = max(float(autovalores[1 - idx_maior]), 0.0)

    comprimento_m = 4.0 * math.sqrt(l_maior)
    largura_m = 4.0 * math.sqrt(l_menor)
    vx, vy = autovetores[:, idx_maior]

    return {
        "n_pixels": n_px,
        "area_ha": round((n_px * pixel_m ** 2) / 10000.0, 2),
        "centroide_x_utm": round(x_utm, 1),
        "centroide_y_utm": round(y_utm, 1),
        "orientacao_graus": round(math.degrees(math.atan2(vx, vy)) % 180.0, 1),
        "comprimento_m": round(comprimento_m, 1),
        "largura_m": round(largura_m, 1),
        "razao_aspecto": round(comprimento_m / largura_m, 2) if largura_m > 0 else 0.0,
        "variancia_sigma2_m2": round(l_maior + l_menor, 1),
    }
