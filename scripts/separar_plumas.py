"""Separa do MADOS os crops que contêm as classes 6 (Oil Spill),
8 (Sediment-Laden Water) e 12 (Waves & Wakes).

Copia todos os arquivos desses crops (pastas 10/, 20/, 60/) para
dados/MADOS_plumas/, mantendo a estrutura original, filtra os splits
e gera um índice com a contagem de pixels por classe.
Os dados originais não são alterados.
"""
import csv
import glob
import os
import re
import shutil
from collections import defaultdict

import numpy as np
from PIL import Image

RAIZ = os.path.join(os.path.dirname(__file__), "..", "dados")
ORIG = os.path.abspath(os.path.join(RAIZ, "MADOS", "MADOS"))
DEST = os.path.abspath(os.path.join(RAIZ, "MADOS_plumas"))
CLASSES = {6: "oil_spill", 8: "sediment_laden_water", 12: "waves_wakes"}

# split de cada crop
split_de = {}
for nome in ("train", "val", "test"):
    with open(os.path.join(ORIG, "splits", f"{nome}_X.txt")) as f:
        for linha in f:
            if linha.strip():
                split_de[linha.strip()] = nome

# arquivos de cada crop: Scene_X_..._<n>.ext  -> crop "Scene_X_<n>"
padrao = re.compile(r"^(Scene_\d+)_.*_(\d+)\.(tif|png)$")
arquivos = defaultdict(list)
for caminho in glob.glob(os.path.join(ORIG, "Scene_*", "*", "*")):
    m = padrao.match(os.path.basename(caminho))
    if m:
        arquivos[f"{m.group(1)}_{m.group(2)}"].append(caminho)

linhas = []
selecionados = set()
for crop in sorted(arquivos, key=lambda c: tuple(map(int, c.split("_")[1:]))):
    cena, n = crop.rsplit("_", 1)
    mascara = os.path.join(ORIG, cena, "10", f"{cena}_L2R_cl_{n}.tif")
    cl = np.array(Image.open(mascara))
    contagem = {c: int((cl == c).sum()) for c in CLASSES}
    if not any(contagem.values()):
        continue
    selecionados.add(crop)
    for origem in arquivos[crop]:
        destino = os.path.join(DEST, os.path.relpath(origem, ORIG))
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        shutil.copy2(origem, destino)
    linhas.append({
        "crop": crop, "cena": cena, "split": split_de.get(crop, ""),
        **{f"px_{c}_{nome}": contagem[c] for c, nome in CLASSES.items()},
        "px_rotulados": int((cl > 0).sum()),
        "px_outras_classes": int(((cl > 0) & ~np.isin(cl, list(CLASSES))).sum()),
    })

# splits filtrados
os.makedirs(os.path.join(DEST, "splits"), exist_ok=True)
for nome in ("train", "val", "test"):
    crops = [c for c in split_de if split_de[c] == nome and c in selecionados]
    with open(os.path.join(DEST, "splits", f"{nome}_X.txt"), "w") as f:
        f.write("\n".join(crops) + "\n")

with open(os.path.join(DEST, "indice_crops.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(linhas[0]))
    w.writeheader()
    w.writerows(linhas)

print(f"{len(selecionados)} de {len(arquivos)} crops selecionados -> {DEST}")
