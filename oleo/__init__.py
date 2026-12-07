"""Pipeline de detecção de óleo: classificador (ResNet18) -> segmentação (U-Net ResNet34) -> atributos.

Uso típico:

    from oleo import PipelineOleo, normalizar, atributos
    pipeline = PipelineOleo()
    resultado = pipeline.prever_cena(imagem_uint8)          # imagem B4-B2-B11 normalizada
    atributos(resultado["mascara"], tamanho_pixel_m=10)
"""
from .atributos import atributos, manchas
from .bandas import normalizar
from .modelos import PipelineOleo, UNetResNet34
