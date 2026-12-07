"""Etapa 3b: aplica o pipeline (classificador -> U-Net) às passagens do Sentinel-2 sobre o vazamento de
Baniyas (Síria, a partir de 23/08/2021), na área de estudo inteira, a 10 m.

Para cada data:
1. busca os tiles 36SYE e 36SXE da passagem no Earth Search (AWS);
2. lê B4, B2, B11 e SCL a 40 m na área inteira e calcula o deslocamento da água (adaptação L2A -> L2R);
3. percorre a área em blocos de 48 km, lê as bandas a 10 m, ajusta, normaliza e roda o pipeline,
   excluindo terra, nuvem e sombra pela SCL;
4. salva a máscara de óleo (10 m), uma prévia a 40 m e os metadados da passagem.

Uso: python scripts/processar_baniyas.py [datas...]   (sem argumento: todas as datas)
Saída: dados/baniyas/processado/
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from oleo import PipelineOleo, normalizar, sentinel  # noqa: E402
from oleo.bandas import ajustar_agua  # noqa: E402

# Área de estudo na grade UTM 36N (EPSG:32636), 10 m
E0, E1, N0, N1, RES = 620000, 780000, 3890000, 3985000, 10
LARGURA, ALTURA = (E1 - E0) // RES, (N1 - N0) // RES
BLOCO, MARGEM = 4800, 240
TILES = ["36SYE", "36SXE"]                     # o primeiro tem prioridade no mosaico
DATAS = ["2021-08-18", "2021-08-23", "2021-08-26", "2021-08-28", "2021-08-31",
         "2021-09-02", "2021-09-05", "2021-09-07"]
PERCENTIL_AGUA = 50

SAIDA = RAIZ / "dados" / "baniyas" / "processado"
SAIDA.mkdir(parents=True, exist_ok=True)


def processar(data, itens, pipeline):
    inicio = time.time()
    lista = [itens[(data, t)] for t in TILES if (data, t) in itens]

    # 1) deslocamento da água, medido a 40 m na área inteira
    grossa = sentinel.ler_mosaico(lista, E0, N1, LARGURA // 4, ALTURA // 4, resolucao=40)
    agua40 = grossa["SCL"] == 6
    _, deslocamentos = ajustar_agua(grossa["composicao"], agua40, PERCENTIL_AGUA)

    # 2) blocos a 10 m
    mascara = np.zeros((ALTURA, LARGURA), np.uint8)
    valido_total = np.zeros((ALTURA, LARGURA), bool)
    for lin in range(0, ALTURA, BLOCO):
        for col in range(0, LARGURA, BLOCO):
            # pula blocos sem água na leitura de 40 m
            if not agua40[lin // 4:(lin + BLOCO) // 4, col // 4:(col + BLOCO) // 4].any():
                continue
            l0, c0 = max(lin - MARGEM, 0), max(col - MARGEM, 0)
            l1, c1 = min(lin + BLOCO + MARGEM, ALTURA), min(col + BLOCO + MARGEM, LARGURA)
            b = sentinel.ler_mosaico(lista, E0 + c0 * RES, N1 - l0 * RES, c1 - c0, l1 - l0)
            valido = ~np.isin(b["SCL"], sentinel.SCL_EXCLUIR) & np.isfinite(b["composicao"]).all(axis=2)
            imagem = normalizar(b["composicao"] + deslocamentos)
            r = pipeline.prever_cena(imagem, valido=valido)
            li, ci = lin - l0, col - c0
            h, w = min(BLOCO, ALTURA - lin), min(BLOCO, LARGURA - col)
            mascara[lin:lin + h, col:col + w] = r["mascara"][li:li + h, ci:ci + w]
            valido_total[lin:lin + h, col:col + w] = valido[li:li + h, ci:ci + w]
            print(f"  {data} bloco ({lin}, {col}): {int(r['mascara'][li:li + h, ci:ci + w].sum())} px de óleo", flush=True)

    cv2.imwrite(str(SAIDA / f"mascara_{data}.png"), mascara * 255)
    cv2.imwrite(str(SAIDA / f"valido_{data}.png"), valido_total.astype(np.uint8) * 255)

    # prévia a 40 m: composição ajustada + óleo em amarelo
    previa = normalizar(grossa["composicao"] + deslocamentos)
    oleo40 = cv2.resize(mascara, (LARGURA // 4, ALTURA // 4), interpolation=cv2.INTER_AREA) > 0
    previa[oleo40] = (0.2 * previa[oleo40] + 0.8 * np.array([255, 230, 0])).astype(np.uint8)
    cv2.imwrite(str(SAIDA / f"previa_{data}.png"), cv2.cvtColor(previa, cv2.COLOR_RGB2BGR))

    meta = {"data": data, "itens": [i.id for i in lista],
            "horario_utc": min(i.datetime for i in lista).isoformat(),
            "nuvem_tile_pct": {i.id: i.properties.get("eo:cloud_cover") for i in lista},
            "deslocamento_agua": dict(zip(["B4", "B2", "B11"], map(float, deslocamentos))),
            "percentil_agua": PERCENTIL_AGUA,
            "area_valida_km2": float(valido_total.sum() * RES * RES / 1e6),
            "area_oleo_km2": float(mascara.sum() * RES * RES / 1e6),
            "grade": {"epsg": 32636, "leste0": E0, "norte1": N1, "resolucao": RES, "largura": LARGURA, "altura": ALTURA},
            "segundos": round(time.time() - inicio)}
    (SAIDA / f"meta_{data}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{data}: óleo = {meta['area_oleo_km2']:.2f} km² | área válida = {meta['area_valida_km2']:.0f} km² "
          f"| {meta['segundos']} s", flush=True)


if __name__ == "__main__":
    datas = sys.argv[1:] or DATAS
    itens = sentinel.buscar([34.5, 35.0, 36.2, 36.1], "2021-08-17/2021-09-08", tiles=TILES)
    pipeline = PipelineOleo()
    for data in datas:
        processar(data, itens, pipeline)
