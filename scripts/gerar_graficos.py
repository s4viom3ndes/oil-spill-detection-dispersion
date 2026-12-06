import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oleo.graficos import (
    carregar_dados,
    configurar_estilo,
    plot_comparacao_erros,
    plot_evolucao_dispersao,
    plot_trajetoria_deriva,
)


def main() -> None:
    run_dir = Path("runs/dispersao_baniyas")
    fig_dir = run_dir / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)

    configurar_estilo()
    attr, deriva = carregar_dados(run_dir)
    plot_evolucao_dispersao(attr, deriva, fig_dir)
    plot_trajetoria_deriva(attr, deriva, fig_dir)
    plot_comparacao_erros(deriva, fig_dir)
    print(f"[OK] 3 figuras salvas em: {fig_dir.resolve()}")


if __name__ == "__main__":
    main()