"""Figuras da dispersão (evolução, trajetória e erro da previsão).

Partiu de `oleo/graficos.py` do Paulo (PR #1). Agora as funções recebem tabelas e se ajustam aos dados: sem
limites de eixo, posições de rótulo ou datas fixas no código, e com números no formato brasileiro.
"""
import matplotlib.pyplot as plt
import numpy as np

CORES = ["#1b4965", "#d95f02", "#2a9d8f", "#7b2cbf", "#e63946", "#457b9d"]
COR_ENVELOPE, COR_UNET = "#1b4965", "#e09f3e"
COR_PERSISTENCIA, COR_LIVRE, COR_COSTA = "#457b9d", "#e63946", "#f4a261"


def configurar_estilo():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})


def num(x, casas=1):
    """Número no formato brasileiro: 32.055,4."""
    texto = f"{x:,.{casas}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def rotulo_data(data):
    """'2021-08-28' -> '28/08'."""
    return f"{data[8:10]}/{data[5:7]}"


def evolucao(por_data, pares, destino=None):
    """Três painéis: área (envelope × U-Net, escala log), comprimento do eixo maior e σ² com o K aparente.

    `por_data`: colunas data, area_envelope_km2, area_unet_km2, comprimento_km, sigma2_km2.
    `pares`: colunas data_t, data_t1, K_aparente_m2s.
    """
    datas = list(por_data["data"])
    x = np.arange(len(datas))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.2))

    # (a) área: o envelope é um limite superior; a U-Net dentro do envelope, um limite inferior
    largura = 0.38
    env, unet = por_data["area_envelope_km2"].to_numpy(), por_data["area_unet_km2"].to_numpy()
    a1.bar(x - largura / 2, env, largura, color=COR_ENVELOPE, label="envelope manual (abrangência)")
    a1.bar(x + largura / 2, np.where(unet > 0, unet, np.nan), largura, color=COR_UNET, label="óleo detectado pela U-Net")
    a1.set_yscale("log")
    piso = np.nanmin(np.where(unet > 0, unet, env)) / 3
    for xi, v in zip(x - largura / 2, env):
        a1.annotate(num(v, 0), (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    for xi, v in zip(x + largura / 2, unet):
        a1.annotate(num(v, 1) if v > 0 else "nada\ndetectado", (xi, v if v > 0 else piso * 1.2), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8 if v == 0 else 8.5, color="#8a5a00")
    a1.set_ylim(piso, env.max() * 12)
    a1.set_xticks(x, [rotulo_data(d) for d in datas])
    a1.set_ylabel("área (km², escala log)")
    a1.set_title("(a) Área: faixa entre o envelope e a U-Net")
    a1.legend(loc="upper right", fontsize=8.5)

    # (b) comprimento do eixo maior (4σ da elipse)
    comp = por_data["comprimento_km"].to_numpy()
    a2.plot(x, comp, "-o", color=CORES[1], lw=2)
    for xi, v in zip(x, comp):
        a2.annotate(f"{num(v, 0)} km", (xi, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5)
    a2.set_xticks(x, [rotulo_data(d) for d in datas])
    a2.set_ylim(0, comp.max() * 1.2)
    a2.set_ylabel("eixo maior L (km)")
    a2.set_title("(b) Extensão do envelope")

    # (c) variância espacial e K aparente de cada intervalo
    s2 = por_data["sigma2_km2"].to_numpy()
    a3.plot(x, s2, "-o", color=CORES[2], lw=2)
    for xi, v in zip(x, s2):
        a3.annotate(num(v, 0), (xi, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5)
    posicao = {d: i for i, d in enumerate(datas)}
    for _, p in pares.iterrows():
        i, j = posicao[p["data_t"]], posicao[p["data_t1"]]
        a3.annotate(f"K_ap = {num(p['K_aparente_m2s'], 0)} m²/s", ((i + j) / 2, (s2[i] + s2[j]) / 2), xytext=(4, -16),
                    textcoords="offset points", ha="center", fontsize=8.5, color=CORES[3])
    a3.set_xticks(x, [rotulo_data(d) for d in datas])
    a3.set_ylim(0, s2.max() * 1.2)
    a3.set_ylabel("σ² do envelope (km²)")
    a3.set_title("(c) Variância espacial e K aparente")

    fig.tight_layout()
    if destino:
        fig.savefig(destino, bbox_inches="tight")
    return fig


def trajetoria(terra, extensao_km, envelopes_km, observados, previsoes, destino=None):
    """Mapa em km (UTM): costa, envelopes, centroides observados e previsões com e sem costa.

    `terra`: máscara booleana; `extensao_km`: (leste_min, leste_max, norte_min, norte_max) da máscara, em km.
    `envelopes_km`: {data: [array (n, 2) em km]}.
    `observados`: DataFrame com data, leste_km, norte_km (ordem temporal).
    `previsoes`: lista de dicionários com data_t, data_t1, livre (array (n, 2) km), costa (array (n, 2) km).
    """
    fig, ax = plt.subplots(figsize=(8.5, 8))
    ax.imshow(np.where(terra, 0.82, 1.0), cmap="gray", vmin=0, vmax=1, extent=extensao_km, origin="upper",
              interpolation="nearest")
    cores = {d: CORES[i % len(CORES)] for i, d in enumerate(observados["data"])}
    for d, poligonos in envelopes_km.items():
        for k, p in enumerate(poligonos):
            fechado = np.vstack([p, p[:1]])
            ax.plot(fechado[:, 0], fechado[:, 1], "-", color=cores.get(d, "gray"), lw=1.2, alpha=0.8,
                    label=f"envelope {rotulo_data(d)}" if k == 0 else None)
    ax.plot(observados["leste_km"], observados["norte_km"], "-", color="black", lw=2, zorder=4)
    for _, o in observados.iterrows():
        ax.scatter(o["leste_km"], o["norte_km"], s=70, color=cores[o["data"]], edgecolor="black", zorder=5)
        ax.annotate(rotulo_data(o["data"]), (o["leste_km"], o["norte_km"]), xytext=(-8, 6), textcoords="offset points",
                    ha="right", fontsize=9, fontweight="bold")
    for k, p in enumerate(previsoes):
        o = observados.set_index("data").loc[p["data_t"]]
        for chave, cor, marcador, nome in [("livre", COR_LIVRE, "x", "vento, atravessando a costa"),
                                           ("costa", COR_COSTA, "+", "vento, encalhando na costa")]:
            pts = p[chave]
            ax.scatter(pts[:, 0], pts[:, 1], s=6, color=cor, alpha=0.35, zorder=3)
            c = pts.mean(axis=0)
            ax.annotate("", c, (o["leste_km"], o["norte_km"]),
                        arrowprops=dict(arrowstyle="-|>", color=cor, lw=1.6, ls="--"), zorder=4)
            ax.scatter(*c, marker=marcador, s=90, color=cor, linewidths=2.5, zorder=6,
                       label=f"previsão: {nome}" if k == 0 else None)
    todos = np.vstack([observados[["leste_km", "norte_km"]].to_numpy()]
                      + [np.vstack(v) for v in envelopes_km.values()]
                      + [np.vstack([p["livre"], p["costa"]]) for p in previsoes])
    margem = 8
    ax.set_xlim(todos[:, 0].min() - margem, todos[:, 0].max() + margem)
    ax.set_ylim(todos[:, 1].min() - margem, todos[:, 1].max() + margem)
    ax.set_aspect("equal")
    ax.set_xlabel("leste, UTM 36N (km)")
    ax.set_ylabel("norte, UTM 36N (km)")
    ax.set_title("Centroides dos envelopes e deriva prevista só com vento (3%)\n"
                 "pontos = partículas no fim de cada intervalo; terra em cinza")
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    fig.tight_layout()
    if destino:
        fig.savefig(destino, bbox_inches="tight")
    return fig


def erros(pares, destino=None):
    """Barras do erro de posição do centroide em cada intervalo: persistência × vento livre × vento com costa.

    `pares`: colunas data_t, data_t1, angulo_vento_graus, erro_persistencia_km, erro_vento_livre_km,
    erro_vento_costa_km.
    """
    rotulos = [f"{rotulo_data(p['data_t'])} → {rotulo_data(p['data_t1'])}\n(deslocamento a {num(p['angulo_vento_graus'], 0)}° do vento)"
               for _, p in pares.iterrows()]
    x = np.arange(len(pares))
    largura = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    series = [("erro_persistencia_km", COR_PERSISTENCIA, "persistência (mancha parada)"),
              ("erro_vento_livre_km", COR_LIVRE, "vento 3%, atravessando a costa"),
              ("erro_vento_costa_km", COR_COSTA, "vento 3%, encalhando na costa")]
    for k, (coluna, cor, nome) in enumerate(series):
        barras = ax.bar(x + (k - 1) * largura, pares[coluna], largura, color=cor, label=nome)
        for b in barras:
            ax.annotate(num(b.get_height(), 1), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(x, rotulos)
    ax.set_ylim(0, pares[[s[0] for s in series]].to_numpy().max() * 1.2)
    ax.set_ylabel("erro do centroide previsto (km)")
    ax.set_title("Erro da previsão do centroide do envelope em cada intervalo")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    if destino:
        fig.savefig(destino, bbox_inches="tight")
    return fig
