# Detecção, segmentação e dispersão de manchas de óleo em imagens Sentinel-2

**Relatório de andamento: estado atual, métricas e próximos passos**

Modelagem Computacional · Profa. Raquel Lobosco · UNIFESP

| Aluno | RA |
|---|---|
| Savio Mendes | 163991 |
| Paulo Felipe Crot Ramos | 169055 |

Data: 07/12/2026 · Código: https://github.com/s4viom3ndes/oil-spill-detection-dispersion

---

## Resumo

Construímos um pipeline que recebe uma imagem do satélite Sentinel-2 e (1) **classifica** se há óleo,
(2) **segmenta** os pixels de óleo e (3) **calcula os atributos da mancha** (área em hectares, centroide,
orientação, comprimento, largura e espalhamento). O treino e a avaliação usaram o dataset público MADOS.

Resultados no conjunto de teste:

- o classificador encontra 91% dos recortes com óleo (AP de 0,93);
- a segmentação quase não dá alarmes falsos (precisão de 0,99), mas perde parte do óleo (recall de 0,56).

Depois aplicamos o pipeline a um **derramamento real**: o vazamento de Baniyas (Síria, agosto de 2021). Usamos
8 passagens do Sentinel-2 obtidas gratuitamente na AWS e o vento do ERA5 (seção 9). Principais resultados:

- o modelo detectou a mancha nas imagens reais depois de um ajuste simples de domínio. No controle antes do
  vazamento, só 0,001% da água foi marcada como óleo;
- o óleo junto à costa se moveu na direção do vento (diferença de ~5°);
- já o óleo que foi para o mar aberto se deslocou ~80 km para o noroeste, a 79° do vento;
- um modelo de deriva só com vento errou mais do que supor a mancha parada. Com a costa no modelo (o óleo encalha)
  o erro cai para perto da persistência, mas não a supera. Neste evento, a **corrente marinha** dominou o
  transporte;
- os **envelopes desenhados à mão** (Paulo, seção 9.6) dão a **abrangência** da mancha junto à costa: 182 a
  321 km², contra 5,6–5,7 km² de óleo detectado pela U-Net dentro deles. A área real de óleo fica nessa faixa.

---

## 1. Objetivo e definição da "pluma"

O guia da disciplina propõe detectar e caracterizar uma pluma em imagens, acompanhar sua evolução no tempo e
compará-la com o vento. Aplicamos esse fluxo a um caso ambiental concreto: **manchas de óleo no mar vistas por
satélite**.

**O que consideramos a pluma:** a região de óleo na superfície do mar (classe *Oil Spill* do MADOS) em imagens
multiespectrais do Sentinel-2 com 10 m por pixel. Fenômenos parecidos que **não** são óleo entram como exemplos
negativos, para medir as confusões do modelo: água com sedimento, ondas e esteiras de navio, água turva, algas
e navios.

**Meta final:** um pipeline que, dada uma sequência de imagens,

1. **classifica**: este recorte tem óleo?
2. **segmenta**: quais pixels são óleo?
3. **calcula os atributos da mancha**: área, centroide, orientação, dimensões e espalhamento;
4. **acompanha a dispersão**: como a mancha se desloca, cresce e se espalha entre imagens, comparando com o
   vento e com uma previsão de deriva.

### Por que satélite e não vídeo de câmera?

O guia sugere um vídeo próprio, mas deixa a fonte em aberto. Escolhemos o satélite por três motivos:

- não é viável filmar um derramamento real;
- existe um dataset público, anotado por especialistas e com divisão por cena;
- no satélite, **o tamanho do pixel é conhecido (10 m × 10 m)** e as imagens são georreferenciadas. Por isso as
  medidas saem em metros e hectares, sem a calibração de câmera que o guia exige para medidas físicas.

A contrapartida é a resolução temporal: o Sentinel-2 revisita o mesmo local a cada ~5 dias (2–3 dias em
latitudes médias, onde as órbitas se sobrepõem). A análise temporal será entre passagens do satélite, e não
quadro a quadro.

---

## 2. Estado atual: o que está pronto e o que falta

Cada item do escopo do guia, com a situação atual:

| item do escopo (guia) | situação | onde está |
|---|---|---|
| organizar e documentar os dados | ✅ pronto | `analise_exploratoria`, `dados_oleo` |
| divisão treino/validação/teste por sequência/local | ✅ pronto (por cena, sem vazamento) | `dados_oleo` |
| pré-processamento registrado | ✅ pronto | `transformacao_dados`, `dados_oleo` |
| treinar o detector YOLO | ✅ feito e avaliado; substituído por modelo melhor (seção 4) | `treino_yolo` |
| **detectar** a região da pluma | ✅ pronto (classificador ResNet18) | `classificacao_oleo` |
| **segmentar** a forma | ✅ pronto, com recall a melhorar (U-Net ResNet34) | `segmentacao_oleo` |
| **atributos**: área, largura, altura, razão, centroide, orientação, proporção | ✅ pronto e conferido | `oleo/atributos.py`, `atributos_oleo` |
| pipeline reutilizável em imagens de qualquer tamanho | ✅ pronto | pacote `oleo/` |
| **acompanhar** posição e forma em sequências | ✅ feito no evento de Baniyas, com associação entre datas | `serie_temporal_baniyas`, seção 9 |
| **associar** a coordenadas, horários e meteorologia (ERA5) | ✅ feito (UTC, UTM/lat-lon, ERA5 interpolado) | `oleo/geo.py`, `oleo/vento.py` |
| **comparar** a evolução com o vento | ✅ feito | seção 9 |
| delimitação visual da mancha e comparação com a detecção | ✅ envelopes desenhados à mão (Paulo) em 4 passagens; 23/08 descartado | `runs/baniyas/envelopes_manuais.geojson`, seção 9.6 |
| previsão de trajetória (modelo físico de deriva) | ✅ modelo só com vento, com e sem encalhe na costa, avaliado contra a persistência; ⏳ falta incluir corrente | seção 9 |
| avaliar desempenho e limites em cenários diferentes | ✅ teste do MADOS + evento real com controle antes do vazamento | seções 6 e 9 |
| super-resolução | ⬜ não aplicada (opcional, seção 8, pergunta 5) | — |
| segmentação assistida por SAM | ⬜ não aplicada (opcional; usamos U-Net treinada) | — |
| vídeo próprio | ⬜ substituído por imagens de satélite (seção 1) | — |
| reprodutibilidade (sementes, versões, pesos) | 🟡 parcial: os pesos `.pt` ainda não estão publicados | seção 11 |

**O que ainda falta:**

- incluir a **corrente superficial** (Copernicus Marine) no modelo de deriva;
- testar a deriva em um segundo evento com mais imagens;
- publicar os pesos dos modelos.

**Melhorias pendentes na segmentação:**

- recall de 0,56: as manchas finas e lineares se perdem;
- testar as 11 bandas do Sentinel-2 em vez de 3;
- testar uma loss que favoreça o recall;
- revisar os rótulos dos crops "duvidosos".

---

## 3. Dados

### 3.1 MADOS (*Marine Debris and Oil Spill*)

| item | valor |
|---|---|
| fonte | Zenodo, registro 10664073 (baixado pela API em `analise_exploratoria.ipynb`) |
| sensor | Sentinel-2A e 2B (MSI), reflectância com correção de Rayleigh (produto ACOLITE L2R, `rhorc`) |
| tamanho | 174 cenas, recortadas em **2.803 crops de 240 × 240 px** (2,4 km × 2,4 km) |
| bandas | 11 bandas, em 10 m, 20 m e 60 m |
| anotação | 15 classes + "não anotado", e um mapa de confiança da anotação |
| divisão | oficial: 1.433 treino / 642 validação / 728 teste; **nenhuma cena em mais de um split** |

### 3.2 Características que guiaram as decisões

| característica | número | consequência |
|---|---|---|
| pixels **não anotados** | **99,1%** | "não anotado" ≠ "sem óleo": esses pixels não podem ser tratados como fundo |
| pixels de óleo | 0,15% do total, em 361 crops | classe muito minoritária |
| tamanho das manchas | mediana de 287 px (~2,9 ha); 10% dos crops têm menos de 37 px | não podemos reduzir a imagem |
| cenas com óleo | 61 de 174 | |
| georreferência | os TIFF têm o sistema (WGS84), mas **não a posição** | os crops do MADOS não se ligam ao ERA5 |
| pixels inválidos (NaN) | 23 crops com NaN, 2 com mais de 50% | tratados como "ignorar" |

### 3.3 Grupos de crops

| grupo | critério | treino / val / teste |
|---|---|---|
| **positivo** | ≥ 1 pixel anotado como óleo | 204 / 77 / 80 |
| **negativo** | sem óleo anotado, de cena onde **ninguém** anotou óleo | 960 / 417 / 475 |
| **duvidoso** | sem óleo anotado, mas de cena **com** óleo em outros crops | 269 / 148 / 173 |

Os duvidosos podem ter óleo que não foi marcado, por isso não entram como negativos no classificador.

---

## 4. Métodos

### 4.1 Pré-processamento

Todas as transformações estão registradas nos notebooks, e os dados originais não são alterados.

1. **Composição B4-B2-B11** no lugar do `rgb.png` do MADOS. A escolha veio da análise espectral:

   | canal | banda | comprimento de onda | papel |
   |---|---|---|---|
   | R | B4 | 665 nm | sedimento brilha |
   | G | B2 | 492 nm | óleo se destaca no azul |
   | B | B11 | 1610 nm (SWIR) | separa sedimento (escuro) de óleo |

2. **B11 reamostrada** de 20 para 10 m por interpolação bilinear. Na máscara usamos sempre o vizinho mais
   próximo, para não criar classes intermediárias.
3. **Normalização por percentis** (1% → 0 e 99% → 255), com os mesmos valores para todas as imagens e
   calculados **só no treino**. Ficam salvos em `oleo/normalizacao.json` e são reutilizados na inferência.
4. **Máscara de 3 valores:** 1 = óleo, 0 = não-óleo anotado, 255 = ignorar.
5. **Resolução nativa de 240 px**, sem ampliar.

### 4.2 Evolução da abordagem

| versão | modelo | resultado | por que mudamos |
|---|---|---|---|
| 1 | YOLOv8 pré-treinado no COCO, sem ajuste | detectou um "vaso" ou nada | o COCO não tem a classe óleo |
| 2 | YOLOv8s-seg com ajuste fino (v1: `rgb.png`; v2: B4-B2-B11) | mAP50 de máscara de 0,11 / 0,07 | underfitting causado pelos dados (seção 7) |
| 3 | **classificador ResNet18 → U-Net ResNet34** | AP 0,93; IoU 0,56 | versão atual |

### 4.3 Pipeline atual

```
imagem Sentinel-2 (B4-B2-B11 normalizada)
        │  dividida em janelas de 240 px com sobreposição de 50%
        ▼
┌──────────────────────┐   nota < 0,45    nenhum pixel é óleo
│ 1. Classificador     │ ───────────────►
│    ResNet18          │
└──────────────────────┘
        │ nota ≥ 0,45
        ▼
┌──────────────────────┐
│ 2. Segmentação       │ ──► máscara de óleo (P(óleo) ≥ 0,5)
│    U-Net ResNet34    │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│ 3. Atributos         │ ──► área (ha), centroide, orientação, comprimento,
│    oleo/atributos.py │     largura, razão de aspecto, σ², nº de manchas
└──────────────────────┘
```

**Classificador** (`classificacao_oleo.ipynb`)

- ResNet18 pré-treinada no ImageNet, com 1 saída.
- Treino com positivos e negativos (1.164 crops). A BCE usa `pos_weight = 4,71` para compensar a proporção
  de ~1:5.
- Aumento de dados: rotações de 90°, espelhamento e brilho ±20%. Não mexemos no matiz, porque a cor carrega a
  informação espectral.
- AdamW (lr 3e-4, cosseno), 40 épocas, `seed=0`. A melhor época foi escolhida pelo AP na validação, e o
  limiar (0,45) pelo maior F1 na validação.

**Segmentação** (`segmentacao_oleo.ipynb`)

- U-Net com codificador ResNet34 pré-treinado (24,4 M de parâmetros).
- Loss: entropia cruzada com `ignore_index=255` e peso 4,42 para o óleo, somada à Dice do óleo.
- **Negativos completos:** nos crops negativos, todo pixel válido vira "não-óleo". Os pixels de não-óleo
  no treino passam de 621 mil para 54,8 milhões.
- AdamW (lr 3e-4, cosseno), 50 épocas, `seed=0`. A melhor época foi escolhida pelo IoU de óleo na validação.

**Atributos** (`oleo/atributos.py`)

São calculados a partir dos momentos de 1ª e 2ª ordem dos pixels da máscara. A seção 5.3 detalha cada um.

**Inferência em cenas grandes** (`PipelineOleo.prever_cena`)

- A imagem é percorrida em janelas de 240 px com passo de 120 px.
- A probabilidade de cada pixel é a média das janelas que o cobrem.
- O pixel só é óleo se pelo menos uma dessas janelas passou no classificador.

---

## 5. Glossário de métricas e termos

### 5.1 Contagens básicas

Considerando "óleo" a classe positiva:

| termo | significado |
|---|---|
| **VP** (verdadeiro positivo) | era óleo e o modelo disse óleo |
| **FP** (falso positivo, alarme falso) | não era óleo e o modelo disse óleo |
| **FN** (falso negativo, óleo perdido) | era óleo e o modelo disse que não |
| **VN** (verdadeiro negativo) | não era óleo e o modelo disse que não |
| **matriz de confusão** | tabela com as quatro contagens acima |

Na **classificação**, cada contagem é um crop. Na **segmentação**, é um pixel.

### 5.2 Métricas de desempenho

| métrica | fórmula | como ler |
|---|---|---|
| **precisão** | VP / (VP + FP) | "quando o modelo diz óleo, quantas vezes acerta?" Alta precisão = poucos alarmes falsos |
| **recall** (sensibilidade) | VP / (VP + FN) | "de todo o óleo que existe, quanto o modelo encontrou?" Alto recall = pouco óleo perdido |
| **F1** | 2·P·R / (P + R) | média harmônica de precisão e recall; só é alta se as duas forem |
| **acurácia** | (VP + VN) / total | **não usada**: com ~85% de crops sem óleo, dizer "nunca há óleo" já daria ~85% |
| **limiar** | — | probabilidade a partir da qual se diz "óleo". Limiar menor encontra mais óleo (recall ↑), mas dá mais alarmes (precisão ↓). Escolhido sempre na **validação** |
| **AP** (*average precision*) | área sob a curva precisão × recall | resume o classificador em **todos** os limiares. Aleatório ≈ fração de positivos (0,14 aqui); perfeito = 1 |
| **AUC ROC** | área sob a curva ROC | probabilidade de um crop com óleo receber nota maior que um sem óleo. Aleatório = 0,5; perfeito = 1 |
| **IoU** (*Intersection over Union*, Jaccard) | VP / (VP + FP + FN) | sobreposição entre a máscara prevista e a real; 1 = idênticas. **Métrica principal da segmentação** |
| **Dice** | 2·VP / (2·VP + FP + FN) | outra medida de sobreposição, igual ao F1 por pixel. Também é usada como loss |
| **mAP50** (YOLO) | AP médio entre as classes, contando um acerto quando a máscara prevista tem IoU ≥ 0,5 com a real | métrica de **instâncias** (objeto por objeto). Não é diretamente comparável ao IoU por pixel |
| **mAP50-95** (YOLO) | média do mAP com IoU mínimo de 0,50 a 0,95 | versão mais exigente do mAP50 |

### 5.3 Termos específicos deste projeto

| termo | significado |
|---|---|
| **protocolo MADOS** | as métricas de segmentação são calculadas **só nos pixels anotados** (como no artigo do dataset). Os 99% sem rótulo ficam de fora |
| **negativos completos** | variação da avaliação em que todos os pixels dos crops negativos contam como "não-óleo". Pune alarmes em água limpa, que o protocolo MADOS não vê |
| **% de pixels de negativos marcados como óleo** | taxa de alarme falso em água sem óleo. Quanto menor, melhor |
| **% do crop prevista como óleo** | fração da imagem pintada de óleo. Serve para detectar **super-segmentação** (pintar água como óleo), que o IoU do protocolo MADOS não detecta |
| **`ignore_index` / 255** | valor da máscara que a loss ignora (pixel sem rótulo ou inválido) |
| **`pos_weight` / peso da classe** | multiplica o erro na classe óleo, para compensar a minoria |
| **underfitting** | o modelo não aprende nem o treino (métrica ruim até no treino) |
| **overfitting** | o modelo decora o treino e piora na validação |
| **época** | uma passagem completa pelo conjunto de treino |
| ***look-alike*** | feição escura que parece óleo, mas não é (água calma, sombra, algas) |

### 5.4 Atributos da mancha

| atributo | definição | unidade |
|---|---|---|
| **área** | nº de pixels de óleo × 100 m² | ha (1 ha = 10.000 m²) |
| **fração da imagem** | pixels de óleo / pixels da imagem | — |
| **centroide** c = (u, v) | posição média dos pixels de óleo | pixel → coordenada geográfica |
| **orientação** | azimute do eixo maior da elipse de mesmos momentos de 2ª ordem, no sentido horário a partir do norte | graus (0–180) |
| **comprimento / largura** | eixos completos dessa elipse (4σ em cada direção) | m |
| **razão de aspecto** | comprimento / largura | — |
| **variância espacial σ²** | σ²_maior + σ²_menor: o quanto o óleo está espalhado em torno do centroide | m² |
| **nº de manchas** | componentes conexos da máscara (vizinhança 8) | — |

### 5.5 Grandezas da análise temporal

| grandeza | definição | unidade |
|---|---|---|
| **deslocamento aparente** Δc | c(t+1) − c(t): vetor entre os centroides de duas passagens | m (e direção em graus) |
| **velocidade aparente** | \|Δc\| / Δt | m/s ou km/dia |
| **taxa de variação de área** | ΔA / Δt | ha/dia |
| **coeficiente de espalhamento aparente K_ap** | K_ap = Δσ² / (4·Δt). Seria a difusividade de Fick em 2D (σ² cresce linearmente no tempo) se a mancha fosse sempre a mesma e se espalhasse livremente. Junto à costa mede só o espalhamento **observado**: σ² cresce quando o óleo se estende ao longo da costa e cai quando ele encalha, evapora ou sai da imagem | m²/s |
| **u, v** do vento | componentes leste (u) e norte (v) do vento a 10 m | m/s |
| **erro de previsão** | distância entre o centroide previsto pelo modelo de deriva e o observado | km |
| **persistência** | previsão de referência: a mancha fica parada. Seu erro é o próprio deslocamento observado | km |
| **encalhe** | no modelo de deriva, a partícula que chegaria à terra para na última posição na água | — |
| **envelope** | polígono desenhado à mão em volta da região com óleo visível. Inclui a água entre os filamentos, por isso mede a **abrangência** da mancha (limite superior da área de óleo) | km² |

---

## 6. Resultados (conjunto de teste, nunca usado em treino ou ajuste)

### 6.1 Classificador

Avaliado em 555 crops: 80 com óleo e 475 sem óleo.

| métrica | valor |
|---|---|
| AP | **0,93** (aleatório ≈ 0,14) |
| AUC ROC | 0,96 |
| precisão / recall / F1 (limiar 0,45) | 0,83 / **0,91** / 0,87 |

Matriz de confusão:

| | previsto sem óleo | previsto com óleo |
|---|---|---|
| **real sem óleo** | 460 (VN) | 15 (FP) |
| **real com óleo** | 7 (FN) | 73 (VP) |

Recall por tamanho da mancha:

| área de óleo no crop | crops | recall |
|---|---|---|
| < 50 px | 10 | 0,80 |
| 50–300 px | 27 | 0,81 |
| 300–1000 px | 27 | 1,00 |
| > 1000 px | 16 | 1,00 |

### 6.2 Segmentação

| métrica | YOLO v1 | U-Net, tentativa 1 | U-Net + negativos completos | **pipeline (classif. → U-Net)** |
|---|---|---|---|---|
| IoU de óleo (protocolo MADOS) | 0,09 | 0,84 *(enganoso)* | 0,56 | **0,56** |
| precisão / recall | 1,00 / 0,09 | 0,85 / 0,98 | 0,99 / 0,56 | **1,00 / 0,56** |
| Dice (F1 por pixel) | 0,17 | | 0,72 | |
| % de pixels de negativos marcados como óleo | | 10% | 0,04% | **0,003%** |
| % do crop prevista como óleo (positivos, mediana) | | 14,8% | 1,2% | 1,1% |

A fração anotada como óleo nos positivos tem mediana de 0,6%. Como a anotação é esparsa, esse valor é um
mínimo.

### 6.3 Atributos

| | valor |
|---|---|
| conferência com elipses sintéticas | orientação exata (0°, 45°, 90°); dimensões e área a ~2% do teórico |
| crops de teste com óleo previsto | 72 de 728 (60 positivos, 11 duvidosos, 1 negativo) |
| positivos **sem nenhum pixel previsto** | 20 de 80 (7 descartados pelo classificador, 13 não segmentados pela U-Net) |
| área prevista / área anotada (mediana) | 2,7× (esperado, porque a anotação é um mínimo) |
| mancha típica (mediana, positivos) | 15,6 ha · 1,3 km × 330 m · razão de aspecto 2,6 · 3 manchas por crop |
| área total prevista no teste | 1.849,5 ha nos positivos, 50,2 ha nos duvidosos, 8,0 ha nos negativos |

---

## 7. Problemas observados durante o desenvolvimento

| # | problema | como percebemos | o que fizemos |
|---|---|---|---|
| 1 | YOLO do COCO não conhece óleo | detectou "vaso" ou nada | fine-tuning com dados anotados |
| 2 | **YOLO em underfitting** (mAP50 de 0,11) | mAP baixo até no treino (0,147) | diagnóstico dos dados → itens 3 a 6 |
| 3 | **anotação esparsa** (99% sem rótulo), tratada como fundo pelo YOLO | contagem de pixels por classe | máscara com "ignorar" (255) e loss com `ignore_index` |
| 4 | nenhum exemplo de "oceano sem óleo" no subconjunto do YOLO | só havia crops com as 3 classes | MADOS completo, com negativos |
| 5 | classes difíceis demais juntas (31 exemplos de sedimento; ondas de ~4×4 px) | mAP por classe | alvo reduzido a óleo × não-óleo |
| 6 | imagem ampliada de 240 → 640 px sem informação nova | | resolução nativa de 240 px |
| 7 | `rgb.png` com pouco contraste, sem separar óleo de sedimento | análise espectral | composição B4-B2-B11 com percentis do treino |
| 8 | nome da B11 diferente entre Sentinel-2A e 2B (`1610` × `1614`) | arquivos "faltando" | lista de nomes possíveis por banda |
| 9 | crops duvidosos com provável óleo não anotado | o classificador acusou 51% dos duvidosos, contra 3% dos negativos | grupo separado, fora do treino do classificador |
| 10 | **super-segmentação escondida pela métrica:** a tentativa 1 tinha IoU 0,84, mas pintava até 65% do crop | inspeção visual das previsões | negativos completos + métricas de alarme falso |
| 11 | validação instável (precisão de 0,1 a 1,0 entre épocas) | curvas de treino | poucas cenas com óleo na validação; guardamos a melhor época |
| 12 | manchas **finas e lineares** perdidas | recall de 0,56; 13 positivos sem segmentação | **em aberto** |
| 13 | *look-alikes* viram falsos positivos | erros do classificador | em aberto; mais bandas devem ajudar |
| 14 | crops sem posição geográfica | tags dos TIFF | usar imagens de outra fonte na etapa temporal (seção 9) |
| 15 | manchas curvas mal resumidas pela elipse (o eixo cruza água) | inspeção dos atributos | documentado; usar também os atributos por mancha |
| 16 | GPU de 6 GB: dois treinos simultâneos travaram a máquina | | um treino por vez |
| 17 | `rasterio` (GDAL) bloqueado pelo Controle de Aplicativo do Windows | erro ao importar a DLL | leitor de COG em Python puro (`oleo/cog.py`), baixando só os blocos necessários |
| 18 | reflectância negativa nas imagens da AWS | água com B4 ≈ −0,09 | os itens reprocessados já vêm sem o +1000; o `offset = −0,1` do metadado não deve ser reaplicado |
| 19 | **diferença de domínio** L2A (Sen2Cor) × L2R (MADOS): o modelo quase não detectava óleo real | água muito mais escura que no treino | ajuste aditivo da água pela mediana do MADOS; percentis 25 e 75 testados como sensibilidade |
| 20 | as duas órbitas cobrem áreas diferentes; a passagem das 08:40 não vê a costa síria | centroide "andando" por causa da cobertura | associação por cobertura e sobreposição; só compara a mesma mancha |
| 21 | detecções espalhadas sob reflexo do sol | 26/08 com 2,3 km² sem mancha formada | mancha principal (agrupamento a 2 km) e mínimo de 1 km² |
| 22 | média do vento igual ao valor instantâneo | conferência da interpolação | o pandas devolve o tempo em µs; conversão trocada por `timestamp()` |
| 23 | área do envelope manual tratada como área de óleo (320 km² em 28/08, contra 11 km² da U-Net) | U-Net cruzada com o envelope: só 1,8–3,1% do envelope é óleo detectado | envelope tratado como **abrangência** (limite superior) e a U-Net como limite inferior |
| 24 | envelope de 23/08 junto ao porto de Latakia, numa imagem anterior ao vazamento | passagem às 08:30 UTC × início do vazamento às 10:00 UTC (UNEP/MAP, REMPEC) | descartado (`usar = false` no GeoJSON, com o motivo) |
| 25 | modelo de deriva levava o óleo para dentro do continente | no modelo livre, 100% das partículas terminavam em terra após 5 dias (seção 9.6) | variante com encalhe na costa; máscara de terra tirada das próprias imagens |
| 26 | máscaras desenhadas salvas como PNG do tamanho da cena (21–26 MB por data, ~96 MB) | tamanho da PR #1 | envelopes em GeoJSON (28 KB) |
| 27 | importar o pacote `oleo` carregava o PyTorch (minutos) mesmo sem usar o modelo | tempo de importação | `PipelineOleo` só é importado quando usado |

**Principal lição:** com anotação esparsa, uma métrica calculada só nos pixels anotados pode ser ótima para um
modelo ruim. Foi preciso medir os alarmes falsos de forma explícita e olhar as previsões. É o que o guia
recomenda: tratar a máscara automática como proposta a revisar.

---

## 8. Respostas às perguntas de pesquisa

**1. O detector identifica a mancha em diferentes condições?**
Em boa parte sim, com limites claros. O recall é de 0,91, mas cai para ~0,80 em manchas menores que 300 px. Os
erros se concentram em cenas atípicas, pouco representadas no treino: `Scene_138`, muito saturada, e
`Scene_132`, um porto com manchas de 2 a 33 px. Os falsos positivos são faixas escuras na água.

**2. A segmentação representa de forma consistente a forma visível?**
Parcialmente. A precisão é alta (0,99–1,00) e quase não há alarmes em água limpa. O recall de 0,56 mostra que o
núcleo das manchas é capturado, mas as feições finas e lineares se perdem.

**3. Como área, orientação e centroide variam entre imagens consecutivas?**
No evento de Baniyas, o único par de datas com a mesma mancha observada (28/08 → 02/09, junto à costa) mostra:

- deslocamento do centroide de 7 km;
- área caindo de 10,2 para 4,8 km²;
- espalhamento σ caindo de 15,7 para 5,5 km;
- orientação estável, paralela à costa (156° → 169°).

A mancha de mar aberto de 31/08 foi vista uma única vez. Sabemos quando ela chegou e quando saiu da região,
mas não sua trajetória (seção 9).

Os envelopes manuais (seção 9.6) contam outra parte da história. A região com óleo visível junto à costa se
estende de 40 para 64 km entre 28/08 e 07/09, e σ² cresce (K_ap de 31 e 61 m²/s). Já a U-Net vê a área e o
espalhamento caírem. As duas leituras discordam até no sinal do espalhamento, então K_ap não é uma medida
robusta neste evento.

**4. O deslocamento observado é compatível com o vento?**
Depende de onde está o óleo:

- **junto à costa**, sim: o centroide se moveu para 40°, com o vento soprando para 35°;
- **em mar aberto**, não: o óleo foi ~80 km para o noroeste, a 79° do vento.

O modelo só com vento errou mais do que a persistência. Com a costa no modelo, o erro cai para perto da
persistência, porque o óleo encalha, mas continua maior. O transporte exige uma corrente de ~31 cm/s para o
oeste-noroeste. Como pede o guia, a compatibilidade com o vento é tratada como associação possível, não como
causa.

**5. A super-resolução melhora a detecção ou a segmentação?**
Não aplicamos super-resolução por rede neural. Há duas evidências indiretas: (a) ampliar de 240 para 640 px no
YOLO não trouxe ganho; (b) a B11 já é reamostrada de 20 para 10 m por interpolação bilinear. Um teste
controlado é possível, mas não é prioridade.

---

## 9. Etapa 3: série temporal de um derramamento real (Baniyas, Síria, 2021)

Notebook: `serie_temporal_baniyas.ipynb`. Processamento: `scripts/processar_baniyas.py`.

### 9.1 Por que outra fonte de dados

O MADOS tem recortes **sem posição geográfica** e **sem sequência temporal** da mesma mancha. Para acompanhar a
dispersão e comparar com o vento, precisávamos de várias imagens do mesmo derramamento, com data, hora e
coordenadas.

### 9.2 Dados

| item | valor |
|---|---|
| evento | vazamento de um tanque da usina termelétrica de **Baniyas (Síria)**, a partir de 23/08/2021 |
| imagens | Sentinel-2 **L2A** (Sen2Cor), catálogo STAC **Earth Search**, bucket público `sentinel-cogs` na AWS, gratuito e sem conta |
| tiles | 36SYE e 36SXE (mesma passagem, juntos num mosaico) |
| área de estudo | UTM 36N, E 620–780 km, N 3.890–3.985 km (**160 × 95 km**), a 10 m |
| bandas | B2, B4, B11 (reamostrada de 20 para 10 m) e **SCL**, usada para excluir terra, nuvem e sombra de nuvem |
| passagens | 18/08 (**controle, antes do vazamento**), 23/08, 26/08, 28/08, 31/08, 02/09, 05/09, 07/09 |
| horário | 08:30 UTC (órbita que cobre a costa síria) ou 08:40 UTC (órbita a oeste, que não cobre a costa) |
| vento | ERA5, 10 m, horário, grade de 0,25°, pela API histórica do Open-Meteo (`models=era5`), interpolado no espaço e no tempo |
| envelopes manuais | polígonos desenhados à mão pelo Paulo em 23/08, 28/08, 02/09 e 07/09 (`runs/baniyas/envelopes_manuais.geojson`) |

**Leitura dos dados:** os GeoTIFF da AWS são *Cloud-Optimized*. Baixamos só os blocos da área de estudo, com
requisições HTTP de intervalo, sem baixar o tile inteiro de 110 km. Cada data leva de 2 a 14 minutos (download +
inferência).

### 9.3 Adaptação do modelo às imagens da AWS

O modelo foi treinado com o produto L2R do MADOS (ACOLITE, sem remoção de aerossol). No L2A da AWS a água é bem
mais escura: B4 ≈ 0,010 contra 0,026 no MADOS. **Sem ajuste, o modelo quase não detectava o óleo** (1.483 px num
bloco de 24 km com filamentos bem visíveis).

**Ajuste:** somamos a cada banda a diferença entre a mediana da água do MADOS (classe *Marine Water*, treino) e a
mediana da água da cena (SCL = água). O ajuste é aditivo porque imita o aerossol que o Sen2Cor remove e preserva o
contraste óleo × água. Usar o percentil 50 recuperou os filamentos sem criar alarmes em mar aberto; os
percentis 25 e 75 detectaram menos.

### 9.4 Método da análise temporal

1. **Mancha principal:** as detecções a menos de 2 km umas das outras são agrupadas e fica o maior grupo. A data
   só entra na análise se esse grupo tiver ≥ 1 km² (≈ 10× o ruído do controle).
2. **Associação entre datas**, como pede o guia. Duas manchas são a mesma se:
   - ≥ 50% da mancha de t estava na área válida de t' (cobertura);
   - ≥ 50% da mancha de t' está a menos de 10 km da de t (reencontro).

   Lacunas não são tratadas como trajetória conhecida.
3. **Atributos e evolução:** centroide em lat/lon, Δc, rumo, velocidade aparente, ΔA e K_ap = Δσ²/(4Δt).
4. **Vento:** média de u e v a 10 m entre as passagens, no centroide.
5. **Deriva:** 200 partículas soltas na mancha, integradas a cada 30 min com velocidade = α · R(θ) · vento.
   Testamos α = 2–4% e θ = 0–15°, **sem corrente**. A referência é a **persistência** (a mancha fica parada).
6. **Costa:** na variante com encalhe, a partícula que chegaria à terra para na última posição na água. A máscara
   de terra sai das próprias imagens: é terra o que nunca foi água válida em nenhuma das 8 passagens (a 40 m).
7. **Envelopes manuais:** cada polígono é cruzado com a água válida da passagem. Comparamos a sua área com a da
   U-Net dentro dele e repetimos a evolução e a deriva com os centroides dos envelopes (seção 9.6).

### 9.5 Resultados

**Controle (18/08, antes do vazamento):** 0,12 km² marcados em 10.489 km² de água, ou seja, **0,001%**. Esse é o
ruído de fundo do método na região.

| data | hora (UTC) | área válida (km²) | óleo detectado (km²) | mancha principal (km²) | o que foi observado |
|---|---|---|---|---|---|
| 18/08 | 08:30 | 10.489 | 0,12 | 0,11 | controle: só ruído |
| 23/08 | 08:30 | 11.449 | 0,03 | 0,02 | nada: a passagem foi antes do início do vazamento (10:00 UTC) |
| 26/08 | 08:40 | 7.842 | 2,33 | 0,49 | detecções espalhadas sob reflexo do sol, sem mancha; a costa não é coberta |
| **28/08** | 08:30 | 12.167 | 11,41 | **11,27** | óleo ao longo da costa síria (~59 km, orientação 152°, paralela à costa) e filamentos para oeste |
| **31/08** | 08:40 | 7.564 | 60,94 | **47,83** | mancha em mar aberto a noroeste de Latakia (35,83°N; 35,16°E) |
| **02/09** | 08:30 | 10.527 | 7,66 | **4,82** | resto junto à costa |
| 05/09 | 08:40 | 7.647 | 1,72 | 0,96 | abaixo do limiar |
| 07/09 | 08:30 | 11.414 | 0,02 | 0,01 | nada |

![Manchas principais e deriva](../runs/baniyas/mapa_deriva.png)

*Mapa: manchas de 28/08 (laranja), 31/08 (vermelho) e 02/09 (azul). A seta vermelha é o transporte entre os
centroides de 28/08 e 31/08; a seta azul é o vento médio no período; os × são as posições previstas pelo modelo
só com vento.*

**Associação entre datas**

| par | cobertura | reencontro | mesma mancha? |
|---|---|---|---|
| 28/08 → 31/08 | 0% | 0% | não: a órbita de 31/08 não cobre a costa de 28/08 |
| 28/08 → 02/09 | 91% | 100% | **sim** |
| 31/08 → 02/09 | 98% | 0% | não: a região de 31/08 foi vista limpa em 02/09 |

**A mancha de mar aberto (31/08)** apareceu numa única passagem. A região dela foi vista **sem nuvem e sem
óleo** em 26/08 e 28/08 (100% observada) e de novo em 02/09 (99% observada). Portanto o óleo **chegou** lá entre
28/08 08:30 e 31/08 08:40 UTC e **saiu** da área (ou se dispersou abaixo do limite de detecção) até 02/09.

**Óleo junto à costa (par associado 28/08 → 02/09)**

| Δc | rumo | velocidade | área | σ | K_ap | orientação |
|---|---|---|---|---|---|---|
| 7,1 km | 40° | 1,6 cm/s | 10,2 → 4,8 km² (−53%) | 15,7 → 5,5 km | −125 m²/s | 156° → 169° |

O K_ap negativo não é "anti-difusão". Ele indica **perda de óleo** do grupo: os filamentos foram para o mar
aberto, e parte do óleo evaporou ou encalhou na costa.

**Vento × deslocamento**

| período | vento médio | vento sopra para | deslocamento observado | diferença |
|---|---|---|---|---|
| 28/08 → 02/09 (costa) | 3,1 m/s | 35° | 40° (7 km) | **~5°**: compatível |
| 28/08 → 31/08 (para o mar aberto) | 3,4 m/s | 32° | 314° (~81 km entre centroides; ≥ 33 km entre bordas) | **79°**: incompatível |

**Modelo de deriva (só vento) × persistência**, partículas de 28/08 até 31/08:

| modelo | mediana da distância até a mancha de 31/08 | partículas a < 2 km |
|---|---|---|
| persistência (parado) | **68,7 km** | 0% |
| vento α = 3%, θ = 0° | 72,6 km | 0% |
| vento α = 3%, θ = 15° | 73,7 km | 0% |
| vento α = 2%, θ = 0° | 69,2 km | 0% |
| vento α = 4%, θ = 0° | 70,5 km | 0% |
| vento α = 3%, θ = 0°, encalhando na costa | 69,1 km | 0% |

Nenhuma variante foi melhor que a persistência. Com a costa, o erro do vento cai de 72,6 para 69,1 km: o vento
empurra as partículas contra a costa, elas encalham depois de ~10 km e a previsão fica perto da mancha parada. O vento empurra o óleo para a costa (NE), mas o óleo foi para o
mar aberto (NO). Para levar o centroide de 28/08 ao de 31/08 falta uma velocidade de **~31 cm/s para 293°
(oeste-noroeste)**, compatível com uma corrente superficial. A circulação do Mediterrâneo oriental tem uma
corrente costeira para o norte ao longo do Levante e vórtices; um vórtice é visível na imagem de 05/09.

### 9.6 Envelopes manuais × detecção automática (contribuição do Paulo)

Notebook: seção 9 de `serie_temporal_baniyas.ipynb`.

O Paulo desenhou à mão, sobre o mosaico L2A das passagens das 08:30, o contorno da região com óleo visível: o
**envelope**. São quatro passagens: 23/08, 28/08, 02/09 e 07/09. Os polígonos estão em
`runs/baniyas/envelopes_manuais.geojson` (longitude/latitude, abre em qualquer SIG). Novos envelopes podem ser
desenhados com `scripts/delimitar_manchas.py`.

Esta seção incorpora a análise da PR #1 com seis correções:

1. a área do envelope é tratada como **abrangência** (limite superior), e não como área de óleo;
2. o envelope de 23/08 foi descartado;
3. o espalhamento passou a se chamar **K aparente**;
4. a deriva usa partículas, o vento ERA5 interpolado hora a hora e uma variante que encalha na costa, em vez de
   um ponto com o vento médio;
5. tudo roda sobre as mesmas 8 passagens e a mesma grade da detecção automática, sem baixar as imagens de novo;
6. os polígonos ficam em GeoJSON (28 KB), em vez de máscaras PNG de ~96 MB.

**Envelope × U-Net** (os dois cruzados com a água válida da passagem)

| data | envelope (km²) | U-Net dentro do envelope (km²) | óleo detectado no envelope | U-Net na cena inteira (km²) |
|---|---|---|---|---|
| 23/08 | 25,7 | 0 | 0% | 0,03 (envelope descartado) |
| 28/08 | 320,7 | 5,6 | 1,8% | 11,4 |
| 02/09 | 182,5 | 5,7 | 3,1% | 7,7 |
| 07/09 | 255,8 | 0 | 0% | 0,02 |

- O envelope inclui a água limpa entre os filamentos e as bordas desenhadas com folga: é um **limite superior**.
  A U-Net, com recall de 0,56, dá o **limite inferior**. A área real de óleo fica entre os dois.
- Em 28/08, metade do óleo detectado pela U-Net fica **fora** do envelope: são os filamentos a oeste, que depois
  seguiram para o mar aberto.
- Em 07/09 a U-Net não marca nada, mas a REMPEC relata poluição moderada a leve na superfície entre Baniyas e
  Latakia de 5 a 12/09. O envelope provavelmente marca óleo fino, que é justamente o que a U-Net perde.

**Por que 23/08 ficou de fora**

- A passagem foi às **08:30 UTC**. Segundo a UNEP/MAP e a REMPEC, o vazamento começou em 23/08 às **13:00 locais
  (10:00 UTC)**, depois da imagem. Uma imagem Planet do mesmo dia também não mostrava a mancha.
- O envelope fica junto ao **porto de Latakia**, a 44 km da cidade de Baniyas, e a U-Net não marca óleo nele.

A feição escura existe, mas não pode ser óleo de Baniyas. O polígono continua no GeoJSON, com `usar = false` e o
motivo registrado.

![Porto de Latakia em 18/08, 23/08 e 28/08](../runs/baniyas/envelope_23ago.png)

**Evolução do envelope**

| par | Δc | rumo Δc | vento sopra para | ângulo Δc × vento | área | eixo maior L | K_ap | envelope de t visto em t+1 |
|---|---|---|---|---|---|---|---|---|
| 28/08 → 02/09 | 18,1 km | 145° | 31° | 114° | 321 → 182 km² | 40 → 51 km | 31 m²/s | 85% |
| 02/09 → 07/09 | 7,7 km | 329° | 46° | 77° | 182 → 256 km² | 51 → 64 km | 61 m²/s | 100% |

![Evolução dos envelopes](../runs/baniyas/envelopes_evolucao.png)

- Entre 28/08 e 02/09, o centroide do **envelope** andou 18 km para SE, enquanto o da **U-Net** (par associado,
  seção 9.5) andou 7 km para NE. Isso não é um conflito sobre o transporte. O envelope de 28/08 tinha um lóbulo
  em mar aberto a oeste de Latakia (os filamentos que seguiram para o mar), e o de 02/09 cobre a costa mais ao
  sul, até Baniyas. **O centroide de um envelope se move quando muda o trecho com óleo**, não só quando o óleo
  anda.
- O K_ap do envelope é positivo (31 e 61 m²/s) porque a faixa com óleo visível se alonga ao longo da costa. O da
  U-Net é negativo (−125 m²/s), porque ela vê o óleo diminuir. O sinal depende do método, então K_ap descreve o
  espalhamento observado e não é uma difusividade.

**Deriva com os envelopes** (200 partículas em cada envelope, α = 3%, θ = 0°, sem corrente)

| par | persistência | vento livre (atravessa a costa) | vento com encalhe | partículas em terra no modelo livre | partículas encalhadas |
|---|---|---|---|---|---|
| 28/08 → 02/09 | **18,1 km** | 43,7 km | 20,6 km | 100% | 100% |
| 02/09 → 07/09 | **7,7 km** | 28,6 km | 8,6 km | 100% | 100% |

![Trajetória dos centroides e deriva prevista](../runs/baniyas/envelopes_trajetoria.png)

![Erro da previsão](../runs/baniyas/envelopes_erros.png)

- Sem a costa (como no original da PR), o modelo põe todas as partículas dentro do continente e erra 2 a 4 vezes
  mais que a persistência.
- Com encalhe, todas as partículas param na costa e o erro cai para perto da persistência, mas não a supera. É a
  mesma conclusão da seção 9.5: o vento sozinho não explica o deslocamento.

**Fontes sobre o horário do vazamento:** UNEP/MAP, notícia de 01/09/2021 (https://www.unep.org/unepmap/node/22793);
REMPEC, notícia de 10/09/2021 (https://rempec.org/en/news-media/rempec-news/incident-involving-a-fuel-leakage-into-the-mediterranean-sea-from-the-baniyas-thermal-station-syria-1);
AP, via The National, 25/08/2021 (https://www.thenationalnews.com/mena/syria/2021/08/25/oil-spill-from-power-station-spreads-along-syrias-coast).

### 9.7 Conclusões da etapa

- O pipeline treinado no MADOS **funcionou num evento real** de outra fonte de dados, depois de um ajuste simples
  de domínio, com ruído de fundo de 0,001% da água.
- **Perto da costa**, o óleo detectado pela U-Net andou devagar na direção do vento, e a faixa com óleo visível
  (envelopes) se estendeu ao longo da costa, de 40 para 64 km. **Em mar aberto** o transporte foi dominado pela
  **corrente**. Um modelo só com vento não supera a persistência, nem quando trata a costa.
- Detecção automática e delimitação visual se complementam. Elas concordam sobre **onde** está o óleo e dão uma
  faixa para a área: 5,6 a 321 km² em 28/08. Discordam sobre o espalhamento (sinal de K_ap), que por isso não é
  conclusivo neste evento.
- As três grandezas que o guia pede para distinguir ficaram separadas:
  1. o deslocamento observado, medido pelo pipeline e pelos envelopes;
  2. o vento, do ERA5;
  3. a trajetória prevista, pelo modelo de deriva com hipóteses explícitas.

### 9.8 Limites

- **Revisita:** só um par de datas pôde ser associado com segurança, porque são 5 dias entre passagens da mesma
  órbita e as duas órbitas cobrem áreas diferentes.
- **Áreas mínimas:** feições finas continuam sendo perdidas (recall), então as áreas são valores mínimos.
- **Sem rótulo no evento:** o desempenho no L2A não pôde ser medido com rótulos; a validação foi visual e pelo
  controle de 18/08.
- **Escala do vento:** o ERA5 (~28 km) é mais grosseiro que a mancha.
- **Modelo simples:** o modelo de deriva não tem corrente, e a costa só entra como encalhe definitivo (o óleo
  não volta ao mar).
- **Envelopes:** dependem de quem desenha e da folga do traço. Só há um desenhista, então não medimos a
  concordância entre pessoas. O centroide do envelope muda quando muda o trecho com óleo, e não só quando o óleo
  se move.

---

## 10. Próximos passos

| ordem | tarefa |
|---|---|
| 1 | incluir **corrente superficial** (Copernicus Marine, cadastro gratuito) no modelo de deriva e repetir a comparação com a persistência |
| 2 | repetir a análise em um segundo evento (por exemplo, Peru 2022) para ver se as conclusões se mantêm |
| 3 | melhorar o recall da segmentação (11 bandas, loss focada em recall) |
| 4 | relatório final e publicação dos pesos (GitHub Release) |

---

## 11. Reprodutibilidade

- **Código:** https://github.com/s4viom3ndes/oil-spill-detection-dispersion
- **Ambiente:**
  - Python 3.13, PyTorch 2.6 (CUDA 12.4), torchvision 0.21, Ultralytics 8.4.220;
  - `pystac-client`, `tifffile` e `requests` para os dados da AWS;
  - GPU RTX 4050 6 GB;
  - dependências em `requirements.txt`.
- **Sementes:** `seed=0` em todos os treinos e no sorteio das partículas.
- **Divisão:** a oficial do MADOS, por cena e sem vazamento.
- **Normalização e ajuste:**
  - percentis do treino em `oleo/normalizacao.json`;
  - mediana da água do MADOS em `oleo/agua_mados.json`;
  - deslocamento aplicado em cada data, registrado em `dados/baniyas/processado/meta_<data>.json`.
- **Experimentos em `runs/`:**
  - pesos, limiares, histórico por época e métricas de cada versão;
  - tabelas e figuras do evento em `runs/baniyas/`;
  - envelopes manuais em `runs/baniyas/envelopes_manuais.geojson`, com autor, uso e motivo de cada descarte.

  Os pesos `.pt` e os dados não estão no Git por causa do tamanho e serão publicados num Release.
- **Módulos da análise temporal** (`oleo/`): `vento.py` (ERA5 e deriva com encalhe), `deriva.py` (grandezas
  entre passagens, máscara de terra, partículas), `envelopes.py` (GeoJSON ↔ máscara) e `graficos.py` (figuras).
- **Ordem de execução:**
  1. `analise_exploratoria.ipynb` (download do MADOS)
  2. `dados_oleo.ipynb`
  3. `classificacao_oleo.ipynb`
  4. `segmentacao_oleo.ipynb`
  5. `atributos_oleo.ipynb`
  6. `python scripts/processar_baniyas.py` (baixa as imagens da AWS e roda o pipeline, ~45 min)
  7. `serie_temporal_baniyas.ipynb` (~4 min)

  Opcional: `python scripts/delimitar_manchas.py <data> --autor <nome>` desenha ou refaz um envelope sobre a
  prévia de 40 m gerada no passo 6.

  A abordagem anterior está em `transformacao_dados.ipynb`, `treino_yolo.ipynb` e
  `scripts/separar_plumas.py`.
