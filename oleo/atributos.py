"""Atributos geométricos de uma máscara de óleo (área, centroide, orientação, dimensões e espalhamento).

Convenções:
- linha/coluna em pixels, origem no canto superior esquerdo;
- a imagem é suposta com o **norte para cima** (vale para os tiles UTM do Sentinel-2);
- orientação = azimute do eixo maior, em graus no sentido horário a partir do norte, entre 0 e 180
  (um eixo não tem sentido: 30° e 210° são a mesma reta);
- comprimento e largura = eixos completos da elipse com os mesmos momentos de 2ª ordem (4·σ);
- variância espacial σ² = σ²_maior + σ²_menor (m²): mede o espalhamento da mancha. Em difusão de Fick,
  σ² cresce linearmente no tempo, com σ²(t) ≈ σ²(0) + 4·K·t  (2D), o que permite estimar um coeficiente
  de dispersão efetivo K a partir de imagens em datas diferentes.
"""
import cv2
import numpy as np


def _momentos(linhas, colunas, tamanho_pixel_m):
    cx, cy = colunas.mean(), linhas.mean()
    if len(colunas) < 2:
        return cx, cy, 0.0, 0.0, np.nan
    # x para a direita (leste) e y para cima (norte)
    x = (colunas - cx) * tamanho_pixel_m
    y = -(linhas - cy) * tamanho_pixel_m
    cov = np.cov(np.vstack([x, y]), bias=True)
    autovalores, autovetores = np.linalg.eigh(cov)               # ordem crescente
    menor, maior = np.clip(autovalores, 0, None)
    vx, vy = autovetores[:, 1]
    azimute = np.degrees(np.arctan2(vx, vy)) % 180               # horário a partir do norte
    return cx, cy, float(maior), float(menor), float(azimute)


def atributos(mascara, tamanho_pixel_m=10.0):
    """Atributos da máscara inteira (todas as manchas juntas). `mascara`: (H, W) 0/1."""
    mascara = np.asarray(mascara).astype(bool)
    linhas, colunas = np.nonzero(mascara)
    area_px = len(linhas)
    area_pixel_m2 = tamanho_pixel_m ** 2
    base = {"area_px": area_px, "area_ha": area_px * area_pixel_m2 / 1e4, "area_km2": area_px * area_pixel_m2 / 1e6,
            "fracao_imagem": area_px / mascara.size}
    if area_px == 0:
        return {**base, "n_manchas": 0, "centroide_col": np.nan, "centroide_lin": np.nan,
                "orientacao_graus": np.nan, "comprimento_m": np.nan, "largura_m": np.nan, "razao_aspecto": np.nan,
                "sigma_maior_m": np.nan, "sigma_menor_m": np.nan, "variancia_m2": np.nan,
                "caixa_largura_m": np.nan, "caixa_altura_m": np.nan}

    cx, cy, var_maior, var_menor, azimute = _momentos(linhas, colunas, tamanho_pixel_m)
    n_manchas = cv2.connectedComponents(mascara.astype(np.uint8), connectivity=8)[0] - 1
    comprimento, largura = 4 * np.sqrt(var_maior), 4 * np.sqrt(var_menor)
    return {**base, "n_manchas": int(n_manchas),
            "centroide_col": float(cx), "centroide_lin": float(cy),
            "orientacao_graus": azimute,
            "comprimento_m": float(comprimento), "largura_m": float(largura),
            "razao_aspecto": float(comprimento / largura) if largura > 0 else np.nan,
            "sigma_maior_m": float(np.sqrt(var_maior)), "sigma_menor_m": float(np.sqrt(var_menor)),
            "variancia_m2": float(var_maior + var_menor),
            "caixa_largura_m": float((colunas.max() - colunas.min() + 1) * tamanho_pixel_m),
            "caixa_altura_m": float((linhas.max() - linhas.min() + 1) * tamanho_pixel_m)}


def manchas(mascara, tamanho_pixel_m=10.0, area_minima_px=1):
    """Lista com os atributos de cada mancha (componente conexo, vizinhança 8), da maior para a menor."""
    n, rotulos = cv2.connectedComponents(np.asarray(mascara).astype(np.uint8), connectivity=8)
    resultado = []
    for k in range(1, n):
        componente = rotulos == k
        if componente.sum() >= area_minima_px:
            resultado.append({"mancha": k, **atributos(componente, tamanho_pixel_m)})
    return sorted(resultado, key=lambda d: -d["area_px"])
