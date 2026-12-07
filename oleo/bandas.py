"""Composição B4-B2-B11 e normalização com os percentis do treino do MADOS."""
import json
from pathlib import Path

import numpy as np

_NORMALIZACAO = json.loads((Path(__file__).parent / "normalizacao.json").read_text(encoding="utf-8"))
P1 = np.array(_NORMALIZACAO["p1"], dtype=np.float32)
P99 = np.array(_NORMALIZACAO["p99"], dtype=np.float32)


_AGUA_MADOS = json.loads((Path(__file__).parent / "agua_mados.json").read_text(encoding="utf-8"))["percentis"]


def ajustar_agua(composicao, agua, percentil_alvo=50):
    """Adaptação de domínio L2A (Sen2Cor) -> L2R (ACOLITE, como no MADOS) por deslocamento aditivo.

    Soma a cada banda a diferença entre o percentil `percentil_alvo` da água do MADOS (classe Marine Water,
    treino) e a mediana da água desta cena (`agua`: máscara booleana, ex.: SCL == 6). O deslocamento aditivo
    imita o sinal de aerossol que o Sen2Cor remove e o L2R mantém, e preserva o contraste óleo × água.
    Devolve (composição ajustada, deslocamentos por banda).
    """
    deslocamentos = []
    for i, banda in enumerate(["B4", "B2", "B11"]):
        mediana_cena = float(np.nanmedian(composicao[..., i][agua]))
        deslocamentos.append(_AGUA_MADOS[banda][str(percentil_alvo)] - mediana_cena)
    deslocamentos = np.array(deslocamentos, dtype=np.float32)
    return composicao + deslocamentos, deslocamentos


def normalizar(composicao):
    """(H, W, 3) reflectância float [B4, B2, B11] -> (H, W, 3) uint8.

    Mesmo esticamento do treino: percentil 1% -> 0, percentil 99% -> 255. NaN vira 0 (preto = inválido).
    """
    escalada = np.clip((composicao - P1) / (P99 - P1), 0, 1)
    return (np.nan_to_num(escalada, nan=0.0) * 255).astype(np.uint8)
