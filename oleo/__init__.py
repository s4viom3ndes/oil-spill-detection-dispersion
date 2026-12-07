"""Pipeline de detecção de óleo: classificador (ResNet18) -> segmentação (U-Net ResNet34) -> atributos.

Uso típico:

    from oleo import PipelineOleo, normalizar, atributos
    pipeline = PipelineOleo()
    resultado = pipeline.prever_cena(imagem_uint8)          # imagem B4-B2-B11 normalizada
    atributos(resultado["mascara"], tamanho_pixel_m=10)
"""
from .atributos import atributos, manchas
from .bandas import normalizar


def __getattr__(nome):
    # os modelos só são importados quando usados: importar o torch leva minutos nesta máquina, e a análise
    # temporal (atributos, vento, deriva, envelopes) não precisa dele
    if nome in ("PipelineOleo", "UNetResNet34"):
        from . import modelos
        return getattr(modelos, nome)
    raise AttributeError(f"module 'oleo' has no attribute {nome!r}")
