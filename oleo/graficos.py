import csv
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


def configurar_estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def carregar_dados(run_dir: Path) -> tuple[list[dict], list[dict]]:
    with open(run_dir / "atributos_por_data.csv", encoding="utf-8", newline="") as f:
        attr = list(csv.DictReader(f))
    with open(run_dir / "evolucao_temporal_deriva.csv", encoding="utf-8", newline="") as f:
        deriva = list(csv.DictReader(f))
    return attr, deriva


def plot_evolucao_dispersao(attr: list[dict], deriva: list[dict], fig_dir: Path) -> None:
    dts = [datetime.strptime(r["data"], "%Y-%m-%d") for r in attr]
    area_ha = np.array([float(r["area_ha"]) for r in attr])
    comp_km = np.array([float(r["comprimento_m"]) / 1000.0 for r in attr])
    sigma2_km2 = np.array([float(r["variancia_sigma2_m2"]) / 1e6 for r in attr])

    dts_t = [datetime.strptime(r["data_t"], "%Y-%m-%d") for r in deriva]
    dts_t1 = [datetime.strptime(r["data_t1"], "%Y-%m-%d") for r in deriva]
    k_disp = np.array([float(r["K_dispersao_m2s"]) for r in deriva])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Painel (a): Área e alongamento
    l1 = ax1.plot(dts, area_ha, "-o", lw=2.2, color="#1b4965", label="Área da pluma (ha)")
    for r, dt_val, a_val in zip(attr, dts, area_ha):
        dy = -13 if r["data"] == "2021-09-02" else 7
        ax1.annotate(
            f"{a_val:,.0f} ha",
            (dt_val, a_val),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#1b4965",
            fontweight="bold",
        )
    ax1.annotate(
        "Oclusão parcial\npor nuvens",
        xy=(dts[2], area_ha[2]),
        xytext=(dts[1], 9500),
        arrowprops=dict(arrowstyle="->", color="#555555"),
        fontsize=8.5,
        ha="center",
    )
    ax1.set_ylabel("Área superficial (ha)", color="#1b4965")
    ax1.set_ylim(0, 42000)

    ax1b = ax1.twinx()
    ax1b.grid(False)
    l2 = ax1b.plot(dts, comp_km, "--s", lw=1.8, color="#d95f02", label="Eixo maior L (km)")
    ax1b.set_ylabel("Comprimento característico L (km)", color="#d95f02")
    ax1b.set_ylim(0, 78)
    ax1.set_title("(a) Área Segmentada e Alongamento da Pluma")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax1.set_xticks(dts)
    ax1.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper left", frameon=True)

    # Painel (b): Variância espacial e difusividade K
    l3 = ax2.plot(dts, sigma2_km2, "-o", lw=2.2, color="#2a9d8f", label=r"Variância espacial $\sigma^2$ (km²)")
    for dt_val, s2 in zip(dts, sigma2_km2):
        ax2.annotate(
            f"{s2:.1f}",
            (dt_val, s2),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#2a9d8f",
            fontweight="bold",
        )
    ax2.set_ylabel(r"Variância espacial $\sigma^2$ (km²)", color="#2a9d8f")
    ax2.set_ylim(0, 320)

    ax2b = ax2.twinx()
    ax2b.grid(False)
    mid_dt = [t0 + (t1 - t0) / 2 for t0, t1 in zip(dts_t, dts_t1)]
    l4 = ax2b.bar(mid_dt, k_disp, width=1.8, alpha=0.28, color="#7b2cbf", edgecolor="#7b2cbf")
    for mdt, kval in zip(mid_dt, k_disp):
        ax2b.annotate(
            f"K={kval:.1f}",
            (mdt, kval),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#7b2cbf",
            fontweight="bold",
        )
    ax2b.set_ylabel(r"Difusividade turbulenta $K$ (m²/s)", color="#7b2cbf")
    ax2b.set_ylim(0, 85)
    ax2.set_title("(b) Crescimento da Variância e Difusividade Horizontal")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax2.set_xticks(dts)
    ax2.legend([l3[0], l4], [r"Variância espacial $\sigma^2$ (km²)", r"Difusividade $K$ (m²/s)"], loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_evolucao_area_dispersao.png")
    plt.close(fig)


def plot_trajetoria_deriva(attr: list[dict], deriva: list[dict], fig_dir: Path) -> None:
    x_utm = np.array([float(r["centroide_x_utm"]) for r in attr])
    y_utm = np.array([float(r["centroide_y_utm"]) for r in attr])
    x_km = (x_utm - x_utm[0]) / 1000.0
    y_km = (y_utm - y_utm[0]) / 1000.0

    fig, ax = plt.subplots(figsize=(7.8, 6.8))
    ax.plot(x_km, y_km, "-o", color="#1b4965", lw=2.4, markersize=8, zorder=4, label="Trajetória observada (centroides)")

    for i, r in enumerate(attr):
        dx = -10 if i in (0, 1) else 8
        dy = 6 if i != 2 else -12
        ax.annotate(
            f"{r['data'][5:]} ({float(r['area_ha']):,.0f} ha)",
            (x_km[i], y_km[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
            color="#1b4965",
            ha="right" if dx < 0 else "left",
        )

    for i, r in enumerate(deriva):
        dt_s = float(r["dt_dias"]) * 86400.0
        x_pred = x_km[i] + (0.03 * float(r["u10_medio_ms"]) * dt_s) / 1000.0
        y_pred = y_km[i] + (0.03 * float(r["v10_medio_ms"]) * dt_s) / 1000.0

        ax.annotate(
            "",
            xy=(x_pred, y_pred),
            xytext=(x_km[i], y_km[i]),
            arrowprops=dict(arrowstyle="->", color="#e63946", lw=2.0, ls="--"),
        )
        ax.scatter(
            [x_pred],
            [y_pred],
            marker="x",
            s=55,
            color="#e63946",
            zorder=5,
            label=r"Advecção livre pelo vento ($0,03\,\vec{u}_{10}$)" if i == 0 else None,
        )
        ax.plot(
            [x_km[i + 1], x_pred],
            [y_km[i + 1], y_pred],
            ":",
            color="#6c757d",
            lw=1.3,
            label=r"Erro de deriva ($\Delta r$)" if i == 0 else None,
        )

        dx_p, dy_p, alinhamento = (-6, 8, "right") if i == 0 else (8, -4, "left")
        ax.annotate(
            f"Pred. {r['data_t1'][5:]}\n(erro={float(r['erro_modelo_deriva_km']):.1f} km)",
            (x_pred, y_pred),
            xytext=(dx_p, dy_p),
            textcoords="offset points",
            fontsize=8,
            color="#b5172c",
            ha=alinhamento,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )

    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("Deslocamento Leste–Oeste relativo a 23/08 (km)")
    ax.set_ylabel("Deslocamento Norte–Sul relativo a 23/08 (km)")
    ax.set_title("Trajetória Costeira Observada vs. Projeção Advectiva Onshore (ERA5)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-28, 52)
    ax.set_ylim(-26, 38)
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_trajetoria_centroide_deriva.png")
    plt.close(fig)


def plot_comparacao_erros(deriva: list[dict], fig_dir: Path) -> None:
    labels = [
        f"{r['data_t'][5:]} → {r['data_t1'][5:]}\n($\\Delta\\theta = {float(r['angulo_obs_vs_vento_graus']):.1f}^\\circ$)"
        for r in deriva
    ]
    erro_deriva = np.array([float(r["erro_modelo_deriva_km"]) for r in deriva])
    erro_persist = np.array([float(r["erro_persistencia_km"]) for r in deriva])
    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    b1 = ax.bar(x - w / 2, erro_deriva, width=w, color="#e63946", label=r"Modelo advectivo livre ($0,03\,\vec{u}_{10}$)")
    b2 = ax.bar(x + w / 2, erro_persist, width=w, color="#457b9d", label=r"Baseline de persistência ($\vec{v}_{\mathrm{óleo}} = 0$)")

    for bars, cor in [(b1, "#b5172c"), (b2, "#1d3557")]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f} km",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8.8,
                fontweight="bold",
                color=cor,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Erro de posição do centroide em 5 dias (km)")
    ax.set_ylim(0, 68)
    ax.set_title("Erro de Previsão da Deriva: Advecção Livre Onshore vs. Persistência Costeira")
    ax.legend(frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_comparacao_erros_deriva.png")
    plt.close(fig)