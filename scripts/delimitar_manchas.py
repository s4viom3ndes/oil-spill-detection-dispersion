"""Ferramenta interativa para desenhar o envelope da mancha (região com óleo visível) numa passagem.

Adaptada de `scripts/revisar_mascara.py` do Paulo (PR #1). Diferenças:
- desenha sobre a prévia a 40 m gerada por `scripts/processar_baniyas.py` (não precisa de rasterio nem de
  baixar as imagens de novo);
- grava o polígono em coordenadas geográficas em `runs/baniyas/envelopes_manuais.geojson` (alguns KB), e não
  uma máscara PNG do tamanho da cena;
- não tenta limpar nuvem e terra pelo brilho: na análise, o envelope é cruzado com a água válida da SCL.

Uso:
    python scripts/delimitar_manchas.py 2021-09-02 --autor "Nome"
Clique nos vértices em volta da região com óleo e feche o polígono clicando no primeiro ponto. Esc recomeça.
Para guardar mais de um polígono na mesma data, use --acrescentar. Fechar a janela sem polígono não muda nada.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import PolygonSelector

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from oleo import envelopes  # noqa: E402

PROCESSADO = RAIZ / "dados" / "baniyas" / "processado"
ARQUIVO = RAIZ / "runs" / "baniyas" / "envelopes_manuais.geojson"
FATOR_PREVIA = 4                                   # a prévia é a grade de 10 m reduzida 4 vezes (40 m)


def desenhar(data):
    """Abre a prévia da data e devolve o polígono desenhado (array (n, 2) em UTM) ou None."""
    meta = json.loads((PROCESSADO / f"meta_{data}.json").read_text(encoding="utf-8"))
    g = meta["grade"]
    res = g["resolucao"] * FATOR_PREVIA
    previa = cv2.cvtColor(cv2.imread(str(PROCESSADO / f"previa_{data}.png")), cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.imshow(previa)
    if ARQUIVO.exists():                            # envelopes já gravados para a data, em branco
        for p in envelopes.carregar(ARQUIVO).get(data, {}).get("poligonos", []):
            ax.plot((p[:, 0] - g["leste0"]) / res, (g["norte1"] - p[:, 1]) / res, "w-", lw=1)
    ax.set_title(f"{data}: contorne a região com óleo visível e clique no 1º ponto para fechar (Esc recomeça)")
    ax.axis("off")
    vertices = []

    def fechou(v):
        vertices[:] = v

    seletor = PolygonSelector(ax, fechou, useblit=True)  # noqa: F841 (a referência mantém o seletor vivo)
    plt.tight_layout()
    plt.show()
    if len(vertices) < 3:
        return None
    xy = np.array(vertices, dtype=float)               # pixels da prévia (x = coluna, y = linha)
    return np.c_[g["leste0"] + xy[:, 0] * res, g["norte1"] - xy[:, 1] * res]


def gravar(data, poligono, autor, acrescentar=False, nota=""):
    todos = envelopes.carregar(ARQUIVO) if ARQUIVO.exists() else {}
    descricao = json.loads(ARQUIVO.read_text(encoding="utf-8")).get("descricao", "") if ARQUIVO.exists() else ""
    item = todos.get(data) if acrescentar and data in todos else {"poligonos": [], "usar": True}
    item.update(autor=autor, nota=nota or item.get("nota", ""))
    item["poligonos"] = list(item["poligonos"]) + [poligono]
    todos[data] = item
    envelopes.salvar(ARQUIVO, todos, descricao=descricao)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datas", nargs="+", help="datas AAAA-MM-DD (precisam ter sido processadas)")
    parser.add_argument("--autor", required=True)
    parser.add_argument("--acrescentar", action="store_true", help="soma o polígono aos que já existem na data")
    parser.add_argument("--nota", default="")
    args = parser.parse_args()
    for data in args.datas:
        poligono = desenhar(data)
        if poligono is None:
            print(f"[pulado] {data}: nenhum polígono desenhado")
            continue
        gravar(data, poligono, args.autor, args.acrescentar, args.nota)
        print(f"[salvo] {data}: polígono com {len(poligono)} vértices em {ARQUIVO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
