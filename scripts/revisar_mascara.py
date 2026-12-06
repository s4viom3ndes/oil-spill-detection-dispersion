"""Ferramenta interativa para demarcar a pluma nas 4 datas válidas (Passo 4 - Seção 9.4)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import PolygonSelector
from PIL import Image, ImageDraw

PREVIEWS = Path(__file__).resolve().parent.parent / "runs" / "dispersao_baniyas" / "previews"
DATAS = ["2021-08-23", "2021-08-28", "2021-09-02", "2021-09-07"]


def revisar_data(data: str):
    prev_path = PREVIEWS / f"{data}_preview.png"
    auto_path = PREVIEWS / f"{data}_mascara_auto.png"
    if not prev_path.exists() or not auto_path.exists():
        return

    w_full, h_full = Image.open(auto_path).size
    prev = np.array(Image.open(prev_path))
    rgb = prev[:, : prev.shape[1] // 2]
    rgb_vis = np.clip(rgb.astype(np.float32) * 1.8, 0, 255).astype(np.uint8)

    pontos = []
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(rgb_vis)
    ax.set_title(f"{data} — Contorne a mancha e clique no 1º ponto (Esc limpa)")
    ax.axis("off")

    def ao_fechar_poligono(verts):
        pontos.clear()
        pontos.extend(verts)
        plt.close(fig)

    selector = PolygonSelector(ax, ao_fechar_poligono, useblit=True)
    plt.tight_layout()
    plt.show()

    if len(pontos) < 3:
        print(f"[PULADO] {data}: nenhum polígono desenhado.")
        return

    sx, sy = w_full / rgb.shape[1], h_full / rgb.shape[0]
    verts_full = [(x * sx, y * sy) for x, y in pontos]

    mask_img = Image.new("L", (w_full, h_full), 0)
    ImageDraw.Draw(mask_img).polygon(verts_full, outline=1, fill=1)
    mask = np.array(mask_img, dtype=np.uint8)

    # Remove nuvens brancas e pixels claros de terra que ficarem dentro do polígono
    rgb_full = np.array(Image.fromarray(rgb).resize((w_full, h_full), Image.Resampling.BILINEAR))
    mask[rgb_full.mean(axis=2) > 110] = 0

    destino = PREVIEWS / f"{data}_mascara_revisada.png"
    Image.fromarray(mask * 255).save(destino)
    print(f"[SALVO] {destino.name} ({int(mask.sum())} pixels)")


if __name__ == "__main__":
    for d in DATAS:
        revisar_data(d)
