# Detecção, segmentação e dispersão de manchas de óleo em imagens Sentinel-2

Projeto final de Modelagem Computacional (UNIFESP, Profa. Raquel Lobosco), de Savio Mendes e Paulo Felipe Crot Ramos.

O pipeline recebe uma imagem do Sentinel-2 e:

1. **classifica** se há óleo (ResNet18);
2. **segmenta** os pixels de óleo (U-Net ResNet34);
3. calcula os **atributos da mancha**: área, centroide, orientação, dimensões e espalhamento;
4. **acompanha a dispersão** entre passagens do satélite e a compara com o vento ERA5 e com um modelo de deriva.

Os modelos foram treinados no dataset MADOS e aplicados ao vazamento de **Baniyas (Síria, agosto de 2021)**.
Nesse evento, a detecção automática é comparada com envelopes desenhados à mão.

**Relatório completo:** [docs/relatorio_parcial.md](docs/relatorio_parcial.md), com métodos, métricas, resultados,
problemas encontrados e limites.

## Estrutura

| pasta | conteúdo |
|---|---|
| `notebooks/` | análise exploratória, dados, treino e avaliação dos modelos, atributos e série temporal de Baniyas |
| `oleo/` | pacote reutilizável: modelos e inferência em cenas grandes, atributos, leitura do Sentinel-2 na AWS, UTM, vento ERA5, deriva, envelopes manuais e figuras |
| `scripts/` | `processar_baniyas.py` (baixa as imagens e roda o pipeline), `delimitar_manchas.py` (desenha envelopes à mão) |
| `runs/` | métricas, limiares e figuras de cada experimento; `runs/baniyas/` traz as tabelas, as figuras e os envelopes do evento |
| `docs/` | relatório |

Os dados (`dados/`) e os pesos dos modelos (`*.pt`) não estão no Git por causa do tamanho.

## Como reproduzir

Ambiente: Python 3.13 com as dependências de `requirements.txt` (PyTorch com CUDA para treinar).

1. `notebooks/analise_exploratoria.ipynb`: baixa o MADOS
2. `notebooks/dados_oleo.ipynb`
3. `notebooks/classificacao_oleo.ipynb`
4. `notebooks/segmentacao_oleo.ipynb`
5. `notebooks/atributos_oleo.ipynb`
6. `python scripts/processar_baniyas.py`: baixa as passagens de 2021 da AWS e roda o pipeline (~45 min)
7. `notebooks/serie_temporal_baniyas.ipynb`: série temporal, vento, deriva e envelopes

Para desenhar ou refazer um envelope: `python scripts/delimitar_manchas.py 2021-09-02 --autor "Nome"`.
