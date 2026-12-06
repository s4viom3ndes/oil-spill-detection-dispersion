"""Orquestra a análise temporal em Baniyas: mosaico L2A, atributos e deriva pelo vento."""
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.merge import merge
from rasterio.warp import transform

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from oleo.atributos import extrair_atributos
from oleo.deriva import simular_passo_temporal

DADOS_AWS = RAIZ / "dados" / "aws_baniyas"
SAIDA = RAIZ / "runs" / "dispersao_baniyas"
PREVIEWS = SAIDA / "previews"

P1 = np.array([0.0041, 0.0192, 0.0009], dtype=np.float32)  # B4, B2, B11 (treino MADOS)
P99 = np.array([0.1405, 0.1291, 0.2128], dtype=np.float32)
DATAS_ALVO = ["2021-08-23", "2021-08-28", "2021-09-02", "2021-09-07"]
TILES_ALVO = ("36SYE", "36SXE")


def mosaicar_data(linhas_data: list[dict]):
    srcs_comp = [rasterio.open(DADOS_AWS / r["pasta"] / "composicao_B4_B2_B11.tif") for r in linhas_data]
    srcs_scl = [rasterio.open(DADOS_AWS / r["pasta"] / "scl.tif") for r in linhas_data]
    comp_dn, transf = merge(srcs_comp, nodata=0)
    scl_arr, _ = merge(srcs_scl, nodata=0)
    crs = srcs_comp[0].crs
    for s in srcs_comp + srcs_scl:
        s.close()

    ref = np.transpose(comp_dn, (1, 2, 0)).astype(np.float32) / 10000.0
    scl = scl_arr[0]
    ref[scl == 0] = np.nan
    return ref, scl, transf, crs


def propor_mascara_agua(ref: np.ndarray, scl: np.ndarray, min_pixels: int = 400) -> np.ndarray:
    """Isola filamentos escuros em mar aberto via convolução normalizada sobre água limpa."""
    agua_bruta = (scl == 6).astype(np.uint8)
    agua_mar = cv2.erode(agua_bruta, np.ones((25, 25), np.uint8), iterations=1)

    nuvem_sombra = np.isin(scl, [3, 8, 9, 10]).astype(np.uint8)
    zona_nuvem = cv2.dilate(nuvem_sombra, np.ones((41, 41), np.uint8), iterations=1)

    b4, b2, b11 = ref[:, :, 0], ref[:, :, 1], ref[:, :, 2]
    sinal = np.nan_to_num(b2 + 0.5 * b4, nan=0.0)

    # Exclui nuvens não marcadas pelo SCL e arrebentação antes de calcular o fundo local
    agua_pura = (agua_mar == 1) & (zona_nuvem == 0) & (b2 < 0.065) & (b11 < 0.025) & np.isfinite(b2)
    if agua_pura.sum() < min_pixels:
        return np.zeros(scl.shape, dtype=np.uint8)

    peso = agua_pura.astype(np.float32)
    num = cv2.GaussianBlur(np.where(agua_pura, sinal, 0.0), (0, 0), sigmaX=41)
    den = cv2.GaussianBlur(peso, (0, 0), sigmaX=41)
    fundo = np.divide(num, den, out=np.zeros_like(num), where=den > 0.15)
    anomalia = np.where(agua_pura & (den > 0.15), sinal - fundo, 0.0)

    limiar = np.percentile(anomalia[agua_pura], 1.5)
    cand = (agua_pura & (anomalia <= min(limiar, -0.0015))).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    mascara = np.zeros_like(cand)
    for idx in range(1, n_comp):
        if stats[idx, cv2.CC_STAT_AREA] >= min_pixels:
            mascara[labels == idx] = 1
    return mascara


def salvar_preview(ref: np.ndarray, mascara: np.ndarray, scl: np.ndarray, destino: Path):
    rgb = (np.nan_to_num(np.clip((ref - P1) / (P99 - P1), 0.0, 1.0)) * 255).astype(np.uint8)
    sobrep = rgb.copy()
    sobrep[scl != 6] = (0.35 * sobrep[scl != 6]).astype(np.uint8)
    sobrep[mascara == 1] = np.array([255, 220, 0], dtype=np.uint8)
    painel = np.concatenate([rgb, sobrep], axis=1)
    Image.fromarray(painel).resize((rgb.shape[1], rgb.shape[0] // 2), Image.Resampling.BILINEAR).save(destino)


def vento_medio_intervalo(vento: list[dict], t0: int, t1: int) -> tuple[float, float]:
    amostras = [v for v in vento if t0 <= int(v["timestamp_s"]) <= t1]
    return float(np.mean([float(v["u10_ms"]) for v in amostras])), float(np.mean([float(v["v10_ms"]) for v in amostras]))


def salvar_csv(caminho: Path, linhas: list[dict]):
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)

    with open(DADOS_AWS / "catalogo_cenas.csv", encoding="utf-8") as f:
        catalogo = [
            r for r in csv.DictReader(f)
            if r["data"] in DATAS_ALVO and r["id"].endswith("_0_L2A") and any(t in r["id"] for t in TILES_ALVO)
        ]
    with open(DADOS_AWS / "vento_era5.csv", encoding="utf-8") as f:
        vento = list(csv.DictReader(f))

    por_data = {}
    for r in catalogo:
        por_data.setdefault(r["data"], []).append(r)

    atributos_seq, hist_l2a = [], []
    for data in sorted(por_data):
        linhas = por_data[data]
        dt_utc = datetime.strptime(linhas[0]["datetime_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        ref, scl, transf, crs = mosaicar_data(linhas)

        vals_agua = ref[scl == 6]
        p1_a, p99_a = np.nanpercentile(vals_agua, 1, axis=0), np.nanpercentile(vals_agua, 99, axis=0)
        hist_l2a.append({
            "data": data,
            "b4_p1": round(float(p1_a[0]), 4), "b4_p99": round(float(p99_a[0]), 4),
            "b2_p1": round(float(p1_a[1]), 4), "b2_p99": round(float(p99_a[1]), 4),
            "b11_p1": round(float(p1_a[2]), 4), "b11_p99": round(float(p99_a[2]), 4),
        })

        arq_rev = PREVIEWS / f"{data}_mascara_revisada.png"
        if arq_rev.exists():
            mascara = ((np.array(Image.open(arq_rev).convert("L")) > 127) & (scl == 6)).astype(np.uint8)
            fonte = "revisada_manual"
        else:
            mascara = propor_mascara_agua(ref, scl)
            fonte = "proposta_espectral_l2a"

        salvar_preview(ref, mascara, scl, PREVIEWS / f"{data}_preview.png")
        Image.fromarray((mascara * 255).astype(np.uint8)).save(PREVIEWS / f"{data}_mascara_auto.png")

        atr = extrair_atributos(mascara, (transf.c, transf.f), abs(transf.a))
        if atr:
            lon, lat = transform(crs, "EPSG:4326", [atr["centroide_x_utm"]], [atr["centroide_y_utm"]])
            atr.update({
                "data": data, "datetime_utc": linhas[0]["datetime_utc"], "timestamp_s": int(dt_utc.timestamp()),
                "lat": round(float(lat[0]), 5), "lon": round(float(lon[0]), 5), "fonte_mascara": fonte,
            })
            atributos_seq.append(atr)
            print(f"[OK] {data} | área={atr['area_ha']} ha | ({atr['lat']}, {atr['lon']}) | orient={atr['orientacao_graus']}°")

    evolucao = []
    for atual, prox in zip(atributos_seq[:-1], atributos_seq[1:]):
        u_med, v_med = vento_medio_intervalo(vento, atual["timestamp_s"], prox["timestamp_s"])
        res = simular_passo_temporal(atual, prox, u_med, v_med)
        evolucao.append(res)
        print(
            f"  {res['data_t']} -> {res['data_t1']}: obs={res['deslocamento_obs_km']} km ({res['azimute_obs_graus']}°) | "
            f"vento={res['azimute_vento_para_graus']}° (Δang={res['angulo_obs_vs_vento_graus']}°) | "
            f"erro deriva={res['erro_modelo_deriva_km']} km vs persist={res['erro_persistencia_km']} km"
        )

    salvar_csv(SAIDA / "histogramas_l2a.csv", hist_l2a)
    salvar_csv(SAIDA / "atributos_por_data.csv", atributos_seq)
    salvar_csv(SAIDA / "evolucao_temporal_deriva.csv", evolucao)
    print(f"\nSaídas gravadas em: {SAIDA}")


if __name__ == "__main__":
    main()


