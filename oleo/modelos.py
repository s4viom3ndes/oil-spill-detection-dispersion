"""Modelos treinados (classificador e U-Net) e inferência em crops ou em cenas de qualquer tamanho."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

RAIZ = Path(__file__).resolve().parents[1]
PASTA_CLASSIFICADOR = RAIZ / "runs" / "classificador_oleo"
PASTA_SEGMENTADOR = RAIZ / "runs" / "segmentacao_oleo"
TAMANHO_CROP = 240

_MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_DESVIO = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- arquitetura (igual a segmentacao_oleo.ipynb)
def _conv_bn_relu(entrada, saida):
    return nn.Sequential(nn.Conv2d(entrada, saida, 3, padding=1, bias=False), nn.BatchNorm2d(saida), nn.ReLU(inplace=True))


class BlocoDecoder(nn.Module):
    def __init__(self, entrada, atalho, saida):
        super().__init__()
        self.convs = nn.Sequential(_conv_bn_relu(entrada + atalho, saida), _conv_bn_relu(saida, saida))

    def forward(self, x, atalho=None, tamanho=None):
        x = F.interpolate(x, size=atalho.shape[-2:] if atalho is not None else tamanho, mode="nearest")
        if atalho is not None:
            x = torch.cat([x, atalho], dim=1)
        return self.convs(x)


class UNetResNet34(nn.Module):
    def __init__(self, n_classes=2, pesos_imagenet=True):
        super().__init__()
        pesos = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pesos_imagenet else None
        r = torchvision.models.resnet34(weights=pesos)
        self.enc0 = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.dec4 = BlocoDecoder(512, 256, 256)
        self.dec3 = BlocoDecoder(256, 128, 128)
        self.dec2 = BlocoDecoder(128, 64, 64)
        self.dec1 = BlocoDecoder(64, 64, 32)
        self.dec0 = BlocoDecoder(32, 0, 16)
        self.saida = nn.Conv2d(16, n_classes, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.dec4(e4, e3)
        d = self.dec3(d, e2)
        d = self.dec2(d, e1)
        d = self.dec1(d, e0)
        d = self.dec0(d, tamanho=x.shape[-2:])
        return self.saida(d)


# ---------------------------------------------------------------- pipeline
class PipelineOleo:
    """Classificador "tem óleo?" seguido da U-Net, com os limiares escolhidos na validação."""

    def __init__(self, dispositivo=None):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")

        self.classificador = torchvision.models.resnet18()
        self.classificador.fc = nn.Linear(self.classificador.fc.in_features, 1)
        self.classificador.load_state_dict(torch.load(PASTA_CLASSIFICADOR / "best.pt", map_location="cpu"))
        self.classificador = self.classificador.to(self.dispositivo).eval()
        self.limiar_classificador = json.loads((PASTA_CLASSIFICADOR / "limiar.json").read_text())["limiar_f1"]

        self.segmentador = UNetResNet34(pesos_imagenet=False)
        self.segmentador.load_state_dict(torch.load(PASTA_SEGMENTADOR / "best.pt", map_location="cpu"))
        self.segmentador = self.segmentador.to(self.dispositivo).eval()
        self.limiar_pixel = json.loads((PASTA_SEGMENTADOR / "limiar.json").read_text())["limiar_pixel"]

    def _tensor(self, imagens):
        x = torch.from_numpy(np.ascontiguousarray(imagens)).to(self.dispositivo).permute(0, 3, 1, 2).float() / 255
        return (x - _MEDIA.to(self.dispositivo)) / _DESVIO.to(self.dispositivo)

    @torch.no_grad()
    def _em_lotes(self, funcao, imagens, lote):
        saida = []
        for i in range(0, len(imagens), lote):
            with torch.autocast(self.dispositivo, enabled=self.dispositivo == "cuda"):
                saida.append(funcao(self._tensor(imagens[i:i + lote])).float().cpu())
        return torch.cat(saida).numpy()

    def nota(self, imagens, lote=64):
        """(N, 240, 240, 3) uint8 -> probabilidade de o crop ter óleo, (N,)."""
        return self._em_lotes(lambda x: torch.sigmoid(self.classificador(x)).squeeze(1), imagens, lote)

    def prob_pixel(self, imagens, lote=32):
        """(N, H, W, 3) uint8 -> probabilidade de óleo por pixel, (N, H, W)."""
        return self._em_lotes(lambda x: torch.softmax(self.segmentador(x), dim=1)[:, 1], imagens, lote)

    def prever_crops(self, imagens):
        """Pipeline em crops 240x240: devolve (nota do classificador, máscara 0/1 já filtrada)."""
        notas = self.nota(imagens)
        mascaras = (self.prob_pixel(imagens) >= self.limiar_pixel) & (notas >= self.limiar_classificador)[:, None, None]
        return notas, mascaras.astype(np.uint8)

    def prever_cena(self, imagem, valido=None, passo=TAMANHO_CROP // 2):
        """Pipeline numa imagem de qualquer tamanho, em janelas de 240 px com sobreposição.

        - a probabilidade por pixel é a média das janelas que cobrem o pixel;
        - a nota do classificador de um pixel é a maior nota entre essas janelas;
        - o pixel é óleo se prob >= limiar_pixel, nota >= limiar_classificador e `valido` (ex.: água sem nuvem).
        """
        t = TAMANHO_CROP
        altura, largura = imagem.shape[:2]
        alt_pad = max(t, int(np.ceil((altura - t) / passo)) * passo + t)
        lar_pad = max(t, int(np.ceil((largura - t) / passo)) * passo + t)
        grande = np.zeros((alt_pad, lar_pad, 3), dtype=np.uint8)
        grande[:altura, :largura] = imagem

        posicoes = [(i, j) for i in range(0, alt_pad - t + 1, passo) for j in range(0, lar_pad - t + 1, passo)]
        janelas = np.stack([grande[i:i + t, j:j + t] for i, j in posicoes])
        notas = self.nota(janelas)
        probs = self.prob_pixel(janelas)

        soma = np.zeros((alt_pad, lar_pad), dtype=np.float32)
        contagem = np.zeros_like(soma)
        nota_max = np.zeros_like(soma)
        for (i, j), n, p in zip(posicoes, notas, probs):
            soma[i:i + t, j:j + t] += p
            contagem[i:i + t, j:j + t] += 1
            np.maximum(nota_max[i:i + t, j:j + t], n, out=nota_max[i:i + t, j:j + t])

        prob = (soma / np.maximum(contagem, 1))[:altura, :largura]
        nota_max = nota_max[:altura, :largura]
        mascara = (prob >= self.limiar_pixel) & (nota_max >= self.limiar_classificador)
        mascara &= imagem.max(axis=2) > 0                       # preto puro = sem dado
        if valido is not None:
            mascara &= valido
        return {"prob": prob, "nota": nota_max, "mascara": mascara.astype(np.uint8),
                "janelas": len(posicoes), "janelas_com_oleo": int((notas >= self.limiar_classificador).sum())}
