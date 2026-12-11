# dataset_marlim

> **10/12: 1000 tiles** (`Synthetic/SyntheticMarlim/files/calibration/regions_v15_1000.json`: 591 raso, 258 fundo, 151 brilhante, a mesma
> receita da V15 abaixo; até a reestruturação de 10/12 esta pasta era o `dataset_marlim_1000`, e o de 220 saiu). Os tamanhos menores e os
> mixes são `data_filter` no `info.json`, sem pasta: `"dataset_marlim"` com `220` (131/56/33 por região), o `dataset_marlim_wu`
> (`{"dataset_marlim": 110, "dataset_wu": 220}`), o `dataset_marlim_74` (`{"dataset_marlim": 220, "dataset_wu": 220, "dataset_74": 220}`)
> e o `dataset_marlim_wu_40` (`{"dataset_wu": 220, "dataset_marlim": 330}`); o `Model/1 - Format` espalha os N, um a cada len/N, e mantém
> as regiões. O resto deste arquivo descreve a V15 de 330 tiles e os resultados dela (modelos 141–157, hoje em `Documents/Backups/MarlimSynthetic`).

Dataset sintético dedicado ao bloco Marlim: 330 tiles de 128³ cujo perfil sísmico segue o do Marlim em cada profundidade, com as falhas
rotuladas. Foi feito pelo `Synthetic/SyntheticMarlim/`. O `README.html` desta pasta explica o método passo a passo, com figuras; o `Synthetic/SyntheticMarlim/README.md`
tem todas as medidas e versões.

## O que tem (versão V15, desde 09/12)

- **Três regiões** (`Synthetic/SyntheticMarlim/files/calibration/regions_v15.json`), 330 tiles para o `dataset_wu_marlim` ter 40% de Wu:
  - **raso e zona média**: 195 tiles com o centro em z 64–800, nos parâmetros da V7 (`params_v7.json`), com falhas;
  - **fundo**: 85 tiles com o centro em z 1200–1536, nos parâmetros da V13 (`params_v13.json`: sem falhas abaixo de z 1150), com os arcos;
  - **pacote brilhante**: 50 tiles com o centro em z 850–1150 (`params_v15_brilhante.json`), com falhas como as do Wu: rejeito de 1,5–3,5
    períodos, mergulho de 68–82°, todas cortando a inline perto do mergulho verdadeiro, o dobro de falhas.
- **Tiles:** `(x, z, y)`, `float32`; cada tile é uma janela de 128 amostras numa coluna do Marlim, com as curvas por profundidade (14 nós).
- **Rótulo:** toda falha cujo rejeito passa de 0,3 período local.
- **Escala:** já na escala [0, 1] do p01/p99 do Marlim; o `Format` usa o corte do bloco (0, 1) com rótulo `percentile`.
- **Versões anteriores:** modelos 102–120 = V7 (1 000 tiles), 121–130 = V12, 131–140 = V14 (230 do raso + 100 do fundo), 141–157 = V15.

## Como regerar

O `synthetic.json` é o `options` do `dataset()` do **`MarlimGenerator`** (não do `SyntheticGenerator`: as curvas por profundidade são dele).
O `directory` é relativo a esta pasta.

Abra o `Synthetic/SyntheticMarlim/Analysis.ipynb` com o kernel `torch-gpu`, ponha `GENERATE = True` na célula de configuração
(`DATASET = 'dataset_marlim'`, `REGIONS` no `regions_v15_1000.json`, `SEED = 20261205`, `FAST = True` já são os
desta versão) e rode de cima para baixo. O `GENERATE` fica desligado por padrão porque apaga o dataset atual.

A seção O DATASET grava o `synthetic.json` (uma entrada por região), gera cada região em `original/<região>` na GPU (~3 min), junta tudo em
`original/` e roda o `Format` numa cópia que lê um `info.json` próprio, então o `Task/info.json` não muda. Cada tile sai da semente mais o
índice, então a mesma configuração dá os mesmos tiles. Com `FAST` os campos de ruído são sorteados na placa (mesma distribuição, ~0,5 s por tile). O mesmo
`seed` na mesma placa dá os mesmos tiles.

## Os mixes

- **`dataset_wu_marlim` (o recomendado; até 09/12 se chamava `dataset_marlim330_wu`):** os 220 do `dataset_wu` e os 330 deste, 40% de Wu
  nos lotes; 40 épocas no `Task` (os passos do `model_1`). O `dataset_marlim` tem 330 tiles para manter os 40%.
- `dataset_74_wu_marlim`: o mix `dataset_74_wu` (110 do `dataset_74` e os 220 do Wu) e os 330 deste.
- `dataset_marlim_wu`: os 220 do Wu e o `dataset_marlim` inteiro; hoje é igual ao `dataset_wu_marlim` (os modelos 104–114 usaram o
  `dataset_marlim` de 1 000 tiles da V7, 18% de Wu).

Desde 10/12 os mixes não têm pasta: são o `data_filter` do `info.json`, e o `DataBase.csv` deles sai do `Model/1 - Format` em `Dataset/mixes/<nome>.csv`.

## Resultado da V15 (rodada oficial, 10/12, modelos 141–157)

| rede | `dataset_wu` | **`dataset_wu_marlim`** (40% de Wu) | só o `dataset_marlim` | `dataset_74_wu_marlim` |
|---|---|---|---|---|
| `resaceunet_grva_v2` | 0,206 ± 0,005 | **0,248** (0,258 / 0,230 / 0,258) | 0,220 | 0,241 |
| UNet do Wu | 0,168 ± 0,008 | **0,224** (0,212 / 0,232 / 0,229) | 0,204 | 0,226 |
| Plus | 0,203 ± 0,004 | 0,217 (1 semente) | – | – |
| ResACEUnet do Zu | 0,128 ± 0,007 | 0,198 (1 semente) | – | – |
| `dbrnet_v2` | 0,206 ± 0,009 | **0,188** (0,209 / 0,181 / 0,174) | 0,180 | 0,233 |

Quatro redes passam o `dataset_wu`; a `dbrnet_v2` cai no `dataset_wu_marlim` (na V14 ela dava 0,223 ± 0,004, as três sementes acima do Wu).

## Resultado da V14 (rodada oficial, 08/12)

| treinada em | `dbrnet_v2` | UNet do Wu |
|---|---|---|
| `dataset_wu` (3 sementes) | 0,206 ± 0,009 | 0,168 ± 0,008 |
| **`dataset_marlim330_wu`** (3 sementes) | **0,223 ± 0,004** (0,221 / 0,221 / 0,227) | **0,235 ± 0,023** (0,244 / 0,253 / 0,209) |
| só o `dataset_marlim` | 0,193 | 0,234 |
| `dataset_74_wu_marlim` | 0,218 | 0,218 |

As três sementes da `dbrnet_v2` no mix ficam acima das três do `dataset_wu`, e o teste no `Synthetic/SyntheticMarlim/files/runs` (outra divisão)
tinha dado 0,223 ± 0,009. O F3 fica igual (0,691 na `dbrnet_v2`, 0,688 na UNet). Modelos 131–140.

## Resultado da V7 (05/12, semente 0, nota no Marlim nos 4 patches)

| treinada em | `dbrnet_v2` | UNet do Wu |
|---|---|---|
| `dataset_wu` (3 sementes) | 0,206 | 0,168 |
| `dataset_marlim` sozinho | 0,174 | 0,168 |
| `dataset_marlim_wu` (Marlim + Wu) | **0,233** | **0,198** |
| `dataset_74_wu_marlim` | 0,225 | 0,182 |

Com as sementes (confirmação de 05/12), o `dataset_marlim_wu` leva todas as redes a ~0,20 no Marlim. Sobe a UNet do Wu (0,168 → 0,202 em
3 sementes) e a Zu (0,128 → 0,196), empata o Plus, e não melhora a `dbrnet_v2` (0,199 ± 0,034 contra 0,206) nem a `resaceunet_grva_v2`. A
semente 0 da `dbrnet_v2` (0,233) foi sorte.

A proporção importa (06/12): com 1 000 tiles do Marlim o Wu vira 18% dos lotes, e é ele que ensina o pacote brilhante. No
`dataset_marlim330_wu` (40% de Wu, 3 sementes, mesmos passos):

| rede | `dataset_wu` | `dataset_marlim_wu` | `dataset_marlim330_wu` |
|---|---|---|---|
| UNet do Wu | 0,168 ± 0,008 | 0,202 ± 0,024 | **0,221 ± 0,009** (F3 0,685) |
| `dbrnet_v2` | 0,206 ± 0,009 | 0,199 ± 0,034 | 0,202 ± 0,031 (F3 0,682) |

A UNet do Wu ganha +0,053 com as três sementes acima de todas as do `dataset_wu`; a `dbrnet_v2` empata. Modelos 115–120.

## A V12 (07/12, não adotada)

As sementes ruins da `dbrnet_v2` nos mixes gastam um terço do orçamento nos eventos retos de ~45° do fundo do Marlim, onde o especialista não
traça nada. A V12 reforçou os arcos sem rótulo do fundo. No teste (`Synthetic/SyntheticMarlim/files/runs`) a `dbrnet_v2` deu 0,224 ± 0,018 no mix de
40%; na rodada oficial (modelos 121–130), com o mesmo dado e as mesmas sementes, 0,203 ± 0,033, e a UNet do Wu 0,207 (0,221 na V7). Nas
seis configurações oficiais a V7 soma 1,172 e a V12 1,125, então o dataset voltou à V7. O passo a passo, com figuras, está no `README.html`.

## Limitações

- Nenhuma versão do sintético do Marlim ensina as redes a ver as falhas do **pacote brilhante** real como a rede treinada no `dataset_wu`
  vê. Esse é o motivo dos mixes (o Wu com ~40% dos lotes) e de a V14 não ter tiles lá; a cobertura do pacote brilhante (0,22–0,30) ainda fica
  abaixo da rede só no Wu (~0,40).
- O F3 cai cerca de 0,08–0,10 contra o `dataset_wu`: o dataset é do Marlim, não do F3.
