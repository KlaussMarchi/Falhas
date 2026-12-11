# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Segmentação de falhas geológicas em sísmica 3D: gera volumes sintéticos, treina redes 3D neles e prediz nos blocos reais
de `Blocks/` — Marlim (com a interpretação do especialista, onde o resultado é medido), Iracema e F3 (o recorte que o Wu usa no artigo; os dois sem interpretação). Não
há build, lint nem suíte de testes — a verificação é rodar o notebook de cima para baixo e comparar os números.

## Ambiente e execução

Tudo roda no ambiente conda `torch-gpu` (torch 2.7.1, cu128 como no `requirements.txt`, monai 1.5.2, torchmetrics, albumentations, papermill,
opencv, scikit-image, psutil). O python do `base` **não tem torch** — nunca rode um script deste projeto sem ativar:

```bash
conda activate torch-gpu           # ou: conda run -n torch-gpu python ...
```

- **Campanha de treinos (o caminho normal):** edite `Task/task.json` (lista de rodadas, cada uma no formato de
  `Task/info.json`) e rode `cd Task && python index.py`. Duas classes: o `NotebookRunner` é um rodador genérico de notebooks pelo
  papermill (o `cwd` em `base_path`, o TCP do kernel cifrado com CurveZMQ, `transport_encryption` `'auto'`, a barra de células opcional e
  nada gravado do executado: `output_path=None`, sem a pasta `logs/`); o `PipelineLoader` é a fila. Para cada trial de cada rodada
  (`n_trials`, ou a lista `trials`; o trial vai no `info.json` e a semente é `42 + trial`) ele grava `Task/info.json`, roda o
  `Model/1 - Format.ipynb` (o `DataBase.csv` da rodada, com o split do trial) e, se ele passar, o `Model/2 - Model.ipynb` numa thread, com
  uma barra de épocas lida do `Model/progress.json` (o `log_output` fica desligado: era ele que quebrava a barra em várias linhas). No fim da
  rodada, roda o `Model/4 - Predict.ipynb` só nos modelos que ela gravou (uma cópia em memória com a célula de configuração como parâmetros):
  a matriz de confusão, a acurácia, a ROC e as outras métricas de teste vão para o `test.<dataset>` do `info.json` de cada um. O kernel é
  `python3`, que resolve para o do `torch-gpu`.
  Cada trial que grava o modelo sai do `task.json` (a rodada interrompida fica com os `trials` que faltam e os modelos já feitos em `trained`),
  e a rodada inteira sai depois do `4 - Predict`: se parar no meio, rodar `python index.py` de novo continua de onde parou.
- **Um notebook só:** abra no Jupyter/VS Code com o kernel `torch-gpu`, ou
  `papermill <nb> /tmp/out.ipynb -k python3 --cwd <pasta do nb>` — todo caminho dentro de um notebook é relativo à
  **pasta dele**, então o `cwd` errado quebra tudo.
- GPU: desde 21/10/2026 o projeto roda na `mint-alien` (RTX 5070 de 12 GB). Nela a `dbrnet` com `num_filters` 32 e
  lote 2 estoura a memória mesmo com AMP: use lote 1 (10,9 GB); nf 16 com lote 2 usa 10,7 GB. Só um job de GPU por vez.
  A máquina antiga do usuário é uma Quadro P6000 de 24 GB (Pascal: AMP não acelera). Nas duas o float64 roda a uma
  fração do float32. O treino roda com AMP só quando o `info.json` tem `"amp": true` (padrão desligado), `epochs` do
  `info.json` (padrão 100) e early stopping sobre `val_iou` com `patience` do `info.json` (padrão 15). Uma rodada custa
  horas; nunca re-execute um treino para "verificar" sem pedir.
- `.gitignore` exclui `*.npy`, `*.npz`, `*.pkl`, `*.pth`, `*.dat`, `*.zip`, `Documents/Reference`, `Synthetic/SyntheticWU/files/`
  e `Synthetic/SyntheticMarlim/files/` (só alguns arquivos antigos do primeiro seguem versionados): datasets, blocos reais, pesos, perfis e experimentos são locais.
  Os PNG (curvas, matrizes, figuras dos blocos) e os `info.json` dos modelos entram no git. Um clone limpo precisa
  regerar os dados pelo `SyntheticGenerator` com o `synthetic.json` de cada dataset (o `dataset_74`: semente base 121958,
  220 tiles) + o `Format.ipynb` da pasta.
- Disco: os patches do Marlim ocupam 29 GB; o Iracema inteiro teria 302 GB, mas só os 896 tiles da inline 1375 estão
  em disco (7,1 GB), e o F3 ocupa 1,5 GB (desde 11/12 só o recorte do Wu: o F3 inteiro, 11 GB de tiles e as predições dele em toda pasta de modelos, saiu a pedido do usuário pelo `aux/remover_f3.py`). Predizer um modelo no Marlim grava 0,9 GB do
  `predicted.npy` por patch, mais ~7,3 GB de máscaras com `SAVE_TILES = True`; as máscaras do Iracema inteiro (~308 GB)
  não cabem. Confira o espaço antes.
- Rodadas longas: log fora do `/tmp`, que é apagado no boot. Para encerrar um processo use o PID explícito, porque
  `pkill -f` e `pgrep -f` casam com a própria linha de comando.

## Fluxo dos dados

Os estágios trocam **arquivos**, nunca variáveis, e cada um lê o que o anterior gravou:

A pasta `Synthetic/` tem duas subpastas (desde 10/12): `SyntheticWU/` (o gerador do FaultSeg3D, a busca do L-SHADE e o `Nature`: itens 1 e 8)
e `SyntheticMarlim/` (o sintético dedicado ao Marlim, item 8b, que era o `MarlimSynthetic/` da raiz).

1. **`Synthetic/SyntheticWU/Generator/index.py` — `SyntheticGenerator`.** O fluxo do FaultSeg3D (Wu et al. 2019,
   `Documents/Reference/projeto_wu/article/fault_seg (wu).pdf`): refletividade → dobra → cisalhamento → falhamento → wavelet de Ricker →
   ruído → corte da margem.
   - O cubo de 256³ é calculado na GPU em torch float64 e reproduz a versão scipy antiga bit a bit.
   - `fast = True` sorteia os campos de ruído em float32 na placa: mesma distribuição, outro tile, ~0,7 s por tile
     contra 2–7 s. Serve só para buscas.
   - `get()` devolve `(image z-scorado, mask)`.
   - `set(options)` sobrescreve os parâmetros. Cada atributo é uma faixa `(low, high)` sorteada por tile; o teto do
     `randint` é exclusivo, então `faultCount (0, 1)` é tile sem falha.
   - `dataset(options)` gera em série na placa e grava `<directory>/<output>/{images,masks}/img_XXXX.npy`. O `options` é
     `{'directory', 'seed', 'regions': {nome: {'n_images', 'output', 'params'}}}`, e chave desconhecida levanta erro.
   - `gain`/`gainJitter`/`clip` ajustam o contraste por região depois do z-score.
   - Os padrões da classe são a configuração do `dataset_74`, e a ordem dos sorteios do `np.random` define cada tile.
     Ao mudar uma etapa, confira um tile contra o `git show HEAD:Synthetic/SyntheticWU/Generator/index.py`: a máscara tem de sair idêntica.
   - Desde 24/11 a `SyntheticWU/` tem só `Generator/`, `Nature/`, `Utils/`, `Analysis.ipynb` e o roteiro `prompt` (com os ajustes de
     26/11; o original em `files/prompt_original`). Os `1 - Profile`/`2 - Calibration`, o `Regions/` e o `files/experiments/`
     da calibração por medida de 10–11/2026 saíram (estão no histórico do git).
   - **`Synthetic/SyntheticWU/Analysis.ipynb` (26/11): otimização das faixas do gerador pelo L-SHADE do `Nature`.** Cada candidato
     gera 200 tiles em `Dataset/dataset_syntest` (a pasta foi apagada em 09/12: para retomar, recriar com uma cópia do `Format.ipynb` do `dataset_74`) (sementes iguais para todos: tile i = 121958 + i), roda o `Format.ipynb` da
     pasta (cópia do do `dataset_74`, que só é lido), grava o `DataBase.csv` pelo `Model/1 - Format.ipynb` e treina um proxy pelo `Model/2 - Model.ipynb` (`unet_wu_z`, receita do Wu,
     30 épocas, AMP, EMA). O objetivo (27/11) é o clDice (`Model/Metrics/ClDice`) em três lugares, somado com os pesos `WEIGHTS`
     (desde 01/12: sintético 0,6, F3 0,1, Marlim 0,3, com piso `FLOOR` de 95% da referência no sintético do Wu: acima dele só o Marlim e o F3 decidem; pop 25 × 16 gerações; a confirmação usa sementes e tiles novos): as 20 validações do Wu contra o rótulo (`SyntheticScore`, em `sintetico`), o F3 contra o modelo do artigo
     do Wu e os patches 1200/1300 do Marlim contra o especialista (`BlockScore`, em `blocos`; 1400/2600 de prova). Cada termo é dividido
     pelo da referência: o mesmo proxy treinado nos 200 volumes de treino do Wu (o `dataset_74` não é régua: o usuário o considera ruim).
     `Dataset/dataset_wu_treino` (volumes 0–199: `images/` e `masks/` com links para os do `dataset_wu` e um `DataBase.csv` com o `scaling` dele, uma fonte do
     `1 - Format`) e `Dataset/dataset_wu_val` (200–219, só o `DataBase.csv`, na ordem dos volumes) são refeitos pelo notebook. O SPACE tem 25 genes (camadas, dobra e mergulho abertos em 27/11); os fixos são os padrões do gerador.
     O IoU e a AUC nas validações (`4 - Predict` com `FULL_DATASET = True`) ficam só para comparar. `Synthetic/SyntheticWU/files/rodar.sh` roda o
     notebook solto (papermill) até o `DEADLINE` e para sem fechar a campanha: rodar de novo continua da `memory`.
     Os notebooks do `Model/` rodam em cópias (`runNotebook`) que leem `Synthetic/SyntheticWU/files/info.json` e gravam em
     `Synthetic/SyntheticWU/files/runs/model_N`: o `Task/info.json` e o `Model/Backup` não mudam. Retomada: `files/memory` (o notebook põe
     `Memory.EVERY = 1`) e o cache por `info.json` em `files/runs`. Genoma: cada faixa vira (centro, largura).
   - `Synthetic/SyntheticWU/Utils/index.py`: `runNotebook` (cópia com trechos trocados e parâmetros do papermill, gravada na pasta do log e
     rodada com o `cwd` na pasta do notebook, para nunca deixar arquivo nas pastas do pipeline; um trecho que sumiu do
     notebook levanta erro, para a cópia nunca gravar no lugar errado), `BlockScore` (prediz o F3 todo e só a inline
     anotada de cada patch do Marlim), `SyntheticScore` (prediz os tiles de um dataset, o `dataset_wu_val`, e mede contra o rótulo;
     referências das duas guardadas em `files/blocks/`) e `getRuns`. A conta do clDice (esqueleto 2D por seção, tolerância,
     orçamento igual) mora só em `Model/Metrics/ClDice`, usada por essas duas classes.
2. **`Dataset/<nome>/Format.ipynb`.** Lê `original/*/images|masks`, escalona e grava só `images/`, `masks/` e o catálogo no `DataBase.csv`
   (`id`, caminhos e a coluna `scaling` com o escalonamento aplicado, que o `1 - Format` confere e regrava com as estatísticas e o split);
   com `img_size`, corta também em `tiles/`. Desde 10/12 não há `Dataset/index.py`:
   cada `Format` traz as funções que usa (`getFiles`, `setFolder`, `showTile`, `getDataInfo` — a tabela de formato, shape, mínimo,
   máximo, média e desvio do `original/` e do `images/` —, `TilesBuilder` e a `Normalization`), e nenhum reescreve o `Task/info.json`.
   A `Normalization` é escolhida pelo `scaling` do `Task/info.json`:
   `'normalize'` (o padrão sem a chave: **min-max de cada volume** para `[0,1]`, decisão de 06/10/2026), `'percentile'`
   (corte no p01/p99 do conjunto inteiro, reescalado para `[0,1]`), `'standardize'` (média 0 e desvio 1 por volume, o
   passo do artigo da ResACEUnet) ou `null` (volume cru). Os datasets com `images/` são quatro: `dataset_74`, `dataset_wu` e
   `dataset_marlim` em `'percentile'` e `dataset_zu` em `'normalize'`; os mixes não têm pasta (item 2b). O `dataset_marlim` é do
   `Synthetic/SyntheticMarlim/` (item 8b). Os modelos salvos antes de 06/10/2026 têm `scaling: "percentile"`. O Marlim continua no p01/p99 do próprio bloco;
   medido: a `dbrnet` treinada com percentil perde só 0,005 de IoU no dado com min-max. O `dataset_zu` é o `200-20.zip` que os
   autores da ResACEUnet publicaram (Zenodo 20339874): o próprio FaultSeg3D do `dataset_wu`, bit a bit e só renumerado
   (o `Compare.ipynb` da pasta prova; mapa no `README.md`).
2b. **`Model/1 - Format.ipynb`** (10/12) — o `DataBase.csv` da rodada, a partir do `dataset`, do `data_filter`, do `scaling` e do `trial`
   do `Task/info.json`. `data_filter: null` pega todos os tiles do `dataset`; um número N pega N deles; um dicionário `{fonte: N}` junta
   as fontes na ordem dada (`null` pega a fonte inteira), e o `dataset` vira só o nome do mix (`"dataset": "dataset_74_wu"` com
   `{"dataset_74": 110, "dataset_wu": 220}`). Os N de cada fonte são espalhados pela lista, um a cada len/N, porque o `dataset_marlim`
   está em sequência por região. A fonte sem `DataBase.csv` ou com outro `scaling` na coluna dele (e toda fonte numa rodada com `img_size`)
   tem o `Format` dela rodado por papermill (sem gravar o executado). Mostra o primeiro tile de cada fonte, monta a
   tabela (`id`, estatísticas, `shape`, `img_path`/`mask_path` absolutos, `scaling`) e sorteia o split que era do `1 - Model` antigo
   (as mesmas frações, ~4,5% para validação e ~4,5% para teste, e `random_state = 42 + trial`) na coluna `split` (`train`, `val`, `test`),
   com as linhas na ordem do sorteio: com os mesmos tiles, a divisão e o treino saem bit a bit iguais aos de antes (conferido em 10/12).
   Grava em `Dataset/<dataset>/DataBase.csv` ou, num mix, em `Dataset/mixes/<dataset>.csv`, e põe o caminho no `database` do
   `Task/info.json`. O `DataBase.csv` de um dataset muda a cada rodada (filtro e trial): o split de um modelo é a cópia na pasta dele.
3. **`Task/info.json`** é a configuração única da rodada (`network`, `dataset`, `data_filter`, `img_size`, `lr`, `loss`, `batch_size`,
   `scheduler`, `dropout`, `num_filters`, `ema`, `n_trials`, opcionais `epochs`, `patience`, `amp`, `scaling` e
   `augmentations`), lida como `OPTIONS`; o `1 - Format` acrescenta o `database`.
4. **`Model/2 - Model.ipynb`** — o treino. Lê o `DataBase.csv` do `database` e treina nas linhas `train`, com `val` para a validação
   e `test` para o teste (desde 10/12 cada trial tem a sua divisão; o trial 0 segue com a de antes), `CustomDataset`, `Trainer` (clip de gradiente,
   `plateau` = `ReduceLROnPlateau` por época, `cosine` = aquecimento 1e-6 → `lr` em 10 épocas e cosseno até 1e-7 a cada
   batch (a agenda da ResACEUnet), `constant` (ou outro nome) = `lr` fixo, como o Adam 1e-4 do FaultSeg3D, `ModelEMA` do
   `Model/EMA/` quando `ema` é true, progresso
   corrente em `Model/progress.json`). Salva `Model/Backup/model_N/` com `info.json`, `model.pth`
   (`{'model', 'optimizer', 'timestamp', 'history'}`), `train.png`, `predictions/` e a cópia do `DataBase.csv` da rodada (o split
   do modelo); `N` é o maior `model_N` + 1. No `info.json` salvo, `processing` é o `Task/info.json` como o `2 - Model` o leu (copiar
   e colar reproduz a rodada), `division` guarda o `seed` e o `n_images` (`total`, `train`, `val`, `test`; os de antes de 10/12 têm
   também `val_size` e `test_size`) e `model` os argumentos da rede: o `model.img_size` vem do `shape` do `DataBase.csv` ou, com
   `crop` no `augmentations`, da janela do recorte. Os 103 modelos de antes de 10/12 (`Model/Backup` e `Documents/Backups`) ganharam
   o `data_filter` no `processing` e, quando os tiles ainda existem, a cópia do `DataBase.csv` com a divisão antiga refeita (50 deles; os
   do `dataset_marlim_wu_40` e os testes da V7–V15 ficaram sem, porque os tiles do Marlim deles foram regerados). Em 10/12 o `Model/Backup`
   foi renumerado de 1 a 29 na ordem de antes (54 → 16, 95 → 23, 27 → 14, 26 → 13, 141/144/147/151 → 26–29; o mapa completo está no
   `RESULTS.md` do `Synthetic/SyntheticMarlim`), com o `trainer.path`, os `predict.json`, o `outputs/`, os logs do `aux/` e o `Validation`
   trocados; os modelos apagados viraram `apagado_N` nos logs e nos relatórios, para não colidir com os novos (o próximo do `Task` é o 30).
5. **`Model/3 - Compare.ipynb`** junta todo `Backup/*/info.json` numa tabela e compara variações (média±std entre
   trials); **`Model/4 - Predict.ipynb`** reavalia os modelos de um `BASE_PATH` nas linhas `test` da cópia do `DataBase.csv` de cada
   um (ou num `DATASET` comum, o split `test` do `DataBase.csv` dele sem os tiles vistos no treino; com `FULL_DATASET = True`, esse
   dataset inteiro em vez do split de teste; modelo sem a cópia ou com fonte cujo `DataBase.csv` não está no `scaling` do treino fica
   fora), somando os voxels de todos os tiles de teste antes de dividir —
   a mesma conta do `test_iou` — e grava as métricas no `test.<dataset>` do `info.json`. O protocolo da Tabela 2 da
   ResACEUnet (recortes 96³) saiu dele em 08/10/2026 e só aparece nos relatórios de `Documents/`. A matriz de confusão e
   a curva ROC (opcional, `ROC_CURVE`; histograma de log-odds por voxel, acumulado na mesma passada da rede) moram em
   `Model/Metrics/ConfusionMatrix` e `Model/Metrics/ROC`. Com `SAVE_PATH`, cada modelo grava `matrix.png` e `roc.png` na
   própria pasta (`_<dataset>` no nome quando testado fora do dataset do treino), e a `auc` entra no `test.<dataset>` do
   `info.json`.
6. **`Blocks/Marlim/Analysis.ipynb`** — o bloco real com interpretação. Predição e análise ficam num notebook só.
   - **Código comum:** os notebooks de `Blocks/` importam do `Blocks/index.py` o `TileGrid` (grade e montagem pelos
     núcleos), a `SlidingWindow`, o `BlockPredictor`, o `FaultStickExtractor`, a `BlockSection` (painéis; a camada
     `expert` é a anotação), o `getBlockInfo` (shape, tiles e min/máx/média/desvio de uma amostra), o `modelSummary` e o
     `saveReport`. Cada notebook tem só a configuração e o fluxo; o `FaultComparer` do Marlim estende a `BlockSection`.
   - **Volume e tiles:** `getVolume(grid, tiles, cache, context)` monta o bloco pelos núcleos e grava em
     `files/cache/volume*.npy` (no Marlim, `context=32` guarda os 128 inlines reais dos tiles); `writeTiles` corta um
     volume em tiles no formato dos blocos (núcleo 64, borda 32 espelhada) e reproduzia os `.dat` do F3 original com diferença zero.
   - **3D:** a seção "VISUALIZAÇÃO 3D" de cada notebook grava `<pasta do bloco>/view3d.html` pelo `saveViewer`, a partir
     do `predicted.npy` (por isso `SAVE_PRED = True` nos três). O `Viewer3D` usa o template `Blocks/viewer3d.html` (Three.js 0.128
     do jsdelivr) em resolução cheia: a probabilidade em uint8 embutida, e a sísmica em partes `.js` compartilhadas em
     `Blocks/<bloco>/files/cache/view3d/`, lidas pelo caminho relativo (abrir o HTML dentro do repositório). Mostra a
     fatia de tempo e as paredes inline/crossline como a figura 7 do Wu, limiar ajustável, sísmica ou fundo preto, anotação na
     inline anotada do Marlim, ficha da rede (`viewerInfo`) e, com várias camadas, comparação lado a lado com orçamento igual opcional
     (`#a=<índice ou grupo__modelo>&b=...&thr=&budget=1&mode=mask` no link).
   - **Configuração:** `BASE_PATH` (a pasta dos `model_N/`: `../../Model/Backup` ou `../../Documents/Backups/<campanha>`),
     `MODELS`, `PATCH_IDS`, `SAVE_TILES`, `SAVE_PRED`, `SKIP_DONE`, `OVERLAP`, `WINDOW` e os botões do extrator
     (`STICK_TOL 0.80`, `STICK_MIN 140`, `STICK_GAP 59`, calibrados no patch 1200).
   - **Entrada:** `files/patches/<id>/tiles/*.dat`, float32 cru em `[0,1]` (p01/p99 do bloco), eixos
     `(inline, z, xline)`, shape no `patch_metadata.json` da mesma pasta. Os 128 inlines de cada `.dat` são reais; o
     `original_shape` de 64 é só o miolo.
   - **Predição:** roda a `SlidingWindow` **na janela em que a rede foi treinada**, com peso de Hanning na emenda, e
     grava `predict.json` em `<BASE_PATH>/<modelo>/marlim/patch_<id>`, o `predicted.npy` com `SAVE_PRED` (padrão `True`)
     e as `masks/` (um `.dat` por tile) só com `SAVE_TILES` (padrão `False`). Com `SKIP_DONE`, um `predicted.npy` pronto
     dispensa a predição e os `.dat` inteiros de `masks/` são relidos. Só prediz modelo com `scaling` `'normalize'` ou
     `'percentile'`.
   - **Análise:** extrai sticks (`FaultStickExtractor`) e compara com o especialista (`FaultComparer`, contra
     `files/patches/<id>/<id>_interpretado.png`). A inline anotada não é a central; o índice dela está em
     `files/cache/inline_index.json`.
   - **Saída:** figuras e `sticks_report.csv` em `<BASE_PATH>/outputs/marlim`.
   - A anotação é parcial (só as falhas principais): a precisão é limite inferior e o F1 premia marcar pouco.
7. **`Blocks/Iracema/Analysis.ipynb`** — o mesmo notebook para o Iracema, que não tem interpretação: só figuras e o
   resumo da inline. Os tiles ficam soltos em `files/patches/`, com um `files/patch_metadata.json` (2751 × 2000 × 1754,
   38 528 tiles; só os 896 da inline 1375 estão em disco). Com `FULL_PREDICT = False` ele prediz só os tiles que cobrem
   a `INLINE`; `SAVE_TILES` e `SAVE_PRED` (padrão `False`) gravam as `masks/` e o `predicted.npy` (~38,6 GB).
   - **`Blocks/f3/Analysis.ipynb`** é a mesma cópia para o F3 (Mar do Norte, Holanda), também sem interpretação: o recorte que o
     Wu usa no artigo (o `gxl.dat`: inline 0:512, z 334:462, xline 0:384 do F3 original, o `CROP` do notebook), 512 × 128 × 384 em
     96 tiles de `files/patches/` (mesma escala p01/p99 em `[0,1]`, cortados do F3 original pelo `writeTiles`; o `crop_origin` do
     `patch_metadata.json` guarda a origem). Até 11/12 este era o `Blocks/f3_wu` e havia também o F3 inteiro (651 × 462 × 951), que
     saiu: o nome `f3` vale para o recorte em todo o repositório (pastas dos modelos, CSVs do `aux/logs`, `Validation`, `files/runs`).
     Prediz o bloco inteiro e grava em `<BASE_PATH>/<modelo>/f3` e `<BASE_PATH>/outputs/f3` (o `predicted.npy` tem ~0,1 GB); além do
     fluxo do Iracema, desenha a fatia de tempo do artigo (`TIME_SLICE = 99`, z 433); `STICK_MIN 60` porque a seção tem 128 de altura.
8. **`Synthetic/SyntheticWU/Nature/`** — framework mono-objetivo de otimização usado pelo `Synthetic/SyntheticWU/Analysis.ipynb`.
    - No notebook, com a pasta `Synthetic/SyntheticWU/` como cwd: `from Nature.index import NatureSelector`.
    - `NatureSelector(nome, params, memory)` escolhe entre `genetic` (CMA-ES; aceita `mean` para a primeira nuvem nascer
      num ponto conhecido), `pso`, `de`, `lshade` (população ≥ 8; o orçamento é população × gerações avaliações) e
      `lsrtde`, e delega `update()`/`portrait()`/`info()`; `n_gaussian > 1` não combina com `memory`.
    - `Problem` traduz `{variável: {'type', 'bounds'}}` em genoma; um objetivo `nan` vira penalidade.
    - `Memory` persiste `state.npz`/`best.json`/`history.json`, a cada `Memory.EVERY` gerações (padrão 10).
8b. **`Synthetic/SyntheticMarlim/`** (03–05/12; até 10/12 era o `MarlimSynthetic/` da raiz) — o sintético dedicado a um bloco real, hoje o Marlim; o método vale para outro bloco trocando a
    fonte dos tiles reais. O `README.md` da pasta tem o plano, as medidas, as versões V1–V9 e os resultados.
    - Módulos: `Profile/` (`TileProfile`: 12 medidas por tile; `BlockTiles` corta os tiles reais de um bloco em cache), `Generator/` (`MarlimGenerator`, subclasse do `SyntheticGenerator`, que não muda),
      `Calibration/`, `Detector/`, `Train/`, `Figures/` e `Report/` (o `README.html` didático da pasta, num arquivo só: o texto e os esquemas em SVG
      moram no `Report/template.html` e os marcadores `<!-- figura|tabela|json|valor|predicao: ... -->` viram figura embutida e números lidos dos
      resultados; tem o gerador em 3D etapa por etapa, os 14 nós no Marlim, a calibração passo a passo com um exemplo número a número e o resultado).
    - `MarlimGenerator`: cada tile é uma janela numa coluna do bloco. Curvas por profundidade em 14 nós guiam período, amplitude, arcos, ruído,
      dobra, cauda dos refletores, quantidade de falhas, rejeito e ganho aleatório. A saída sai já na escala [0, 1] do bloco, com a água em
      0,5026. As chaves `blurSignal`, `arcHatch` e `lensCurve` reproduzem versões antigas.
    - `Calibration/`: casa as medidas por profundidade sem treinar. Cada tile é comparado com a curva do Marlim na profundidade efetiva dele,
      com passo decrescente e média de Polyak; `move()` dá o passo de uma curva nó a nó (peso, resíduo, fator, antes e depois). A densidade de
      falhas é contada só na rocha, e `twoSample` é o C2ST.
    - `Analysis.ipynb` (desde 10/12, no lugar do `run.py`): todas as etapas de cima para baixo, com os nomes em variáveis na célula de configuração
      (`CALIBRATION`, `REJECT`, `PARAMS`, `REALISM`, `DETECTORS`, `FIDELITY`, `DATASET`, `REGIONS`, `GENERATE`, `REDO`, `TEST`): o perfil, a calibração, o
      realismo, um passo da calibração número a número, o dataset (só com `GENERATE`, porque apaga o atual), as figuras, o `README.html` e o
      treino de teste opcional em `files/runs`. Toda etapa que já tem resultado em `files/` é lida de lá. Tudo o que grava vai para `files/`, fora do git.
    - Datasets (padronizados em 10/12, todos na receita da V15: as três regiões de `files/calibration/regions_v15.json` (raso z 64–800 com a V7,
      fundo z 1200–1536 sem falhas, pacote brilhante z 850–1150 com falhas tipo Wu) na proporção 59/26/15%, pela seção O DATASET do `Analysis.ipynb`):
      o `dataset_marlim` tem 1000 tiles (`regions_v15_1000.json`: 591 raso, 258 fundo, 151 brilhante; até 10/12 era o `dataset_marlim_1000`,
      e o de 220 saiu). Os outros são `data_filter`: `"dataset_marlim"` com `220` (131/56/33 por região), o `dataset_marlim_wu`
      (`{"dataset_marlim": 110, "dataset_wu": 220}`), o `dataset_marlim_74` (`{"dataset_marlim": 220, "dataset_wu": 220, "dataset_74": 220}`)
      e o `dataset_marlim_wu_40` (`{"dataset_wu": 220, "dataset_marlim": 330}`, 40% de Wu, o antigo `dataset_wu_marlim`). A rodada das 4 redes
      (`dbrnet_v2`, `resaceunet_grva_v2`, `unet_wu_z`, `resaceunet_zu`) no Marlim de 220, nos dois mixes e no de 1000, na receita das comparações do
      `dataset_wu` (100 épocas, trial 0), está no `Task/task.json` (24 rodadas; cópia em `aux/tasks/marlim_padrao.json`); no fim dele, as duas v2
      nos 4 com a `dice_focal` no lugar da `bce_balanced` (o resto igual), para ver se ela melhora. Os 152 e 153 (`dbrnet_v2` e
      `resaceunet_grva_v2` no Marlim de 220 apagado) foram para `Documents/Backups/MarlimSynthetic` como 158 e 159 e voltaram ao `task.json`. Desde 10/12 só a semente 0 conta (os modelos com `trial` > 0 foram apagados do `Model/Backup` e do
      `Validation`). Os modelos do `dataset_marlim_wu_40` são os 26–29 (eram 141, 144, 147 e 151: V15, 330 tiles sorteados antes, 40 épocas, os passos
      do `model_1`); os novos começam no 30 e, no `Validation`, os 152–157 do arquivo (V15 só Marlim e 74 + Wu + Marlim) saem quando eles entrarem. Os outros testes
      (102–140, 150 e 152–157: V7 a V15, com o `dataset_marlim` de 1000 ou 330 tiles, 17–22 épocas nos de 1000) estão em
      `Documents/Backups/MarlimSynthetic` (sem `predicted.npy`; nos logs dos blocos, grupo `MarlimSynthetic`); os de 1000 são da V7/V12 e não
      valem como o `dataset_marlim` de 1000. Datasets de experimento ficam em `Synthetic/SyntheticMarlim/files/datasets/` (`FOLDER` no `Analysis.ipynb`)
      e entram num mix como fonte pelo caminho relativo ao `Dataset/` (`"../Synthetic/SyntheticMarlim/files/datasets/<nome>": N`).
    - Resultado (05/12, confirmado com sementes): sozinho, o `dataset_marlim` não passa o `dataset_wu`. O mix `dataset_marlim_wu` leva todas
      as redes a ~0,20 no Marlim. A UNet do Wu sobe de 0,168 para 0,202 (3 sementes) e a Zu de 0,128 para 0,196; o Plus empata (0,207 contra
      0,203); a `dbrnet_v2` (0,199 ± 0,034 contra 0,206) e a `resaceunet_grva_v2` (0,194 contra 0,206) não melhoram. No mix a `dbrnet_v2`
      varia muito entre sementes (0,233, 0,200, 0,165). O pacote brilhante (z 850–1150) perde sensibilidade porque o Wu, que o ensina, vira 18%
      dos lotes. Com 40% de Wu (`dataset_marlim330_wu`, 06/12, modelos 115–120) a UNet do Wu vai a 0,221 ± 0,009 (F3 0,685) e a `dbrnet_v2`
      empata (0,202 ± 0,031). Treinar mais não resolve (3× os passos: 0,189 no `dataset_wu`; 0,241, 0,222 e 0,143 no mix). As sementes ruins
      gastam um terço do orçamento nos eventos de ~45° do fundo (z > 1150), e os tiles sintéticos do pacote brilhante ensinam a falha errada.
      A V14 (sem tiles no pacote brilhante, fundo sem falhas, 40% de Wu) resolve: na rodada oficial a `dbrnet_v2` vai a 0,223 ± 0,004 (as 3
      acima do `dataset_wu`) e a UNet do Wu a 0,235 ± 0,023, com o F3 igual. O treino é determinístico (repetir dá ±0,004), mas a nota
      varia ±0,03 com a semente e a divisão: uma versão só é adotada depois da rodada oficial (a V12 caiu nela). Na V15 (rodada oficial, 10/12)
      passam o Wu a `resaceunet_grva_v2` (0,248), a UNet do Wu (0,224), o Plus (0,217) e o Zu (0,198), e a `dbrnet_v2` cai (0,188). O estado e
      os próximos passos estão no `Synthetic/SyntheticMarlim/RESULTS.md`.
9. **`Documents/Backups/<campanha>/model_N/`** (`Dissertacao`, `Marcia`, `Multiscale`) guarda modelos de campanhas
    anteriores no formato de `Model/Backup`, com as figuras dos blocos em `outputs/`; os notebooks dos blocos trocam a
    pasta pelo `BASE_PATH`. O relatório geral é o `Validation/REPORT.html`; o 3D dos blocos, a própria pasta `Validation/` (gerada sob pedido).
10. **`Documents/Reference/`** (fora do git) é a validação contra os dois artigos, rodando o código dos autores:
    - `projeto_wu/code` (o `faultSeg` do Wu, ambiente `~/envs/wu-tf`, sempre por `~/envs/wu-tf/bin/wupython`: TF 2.21 +
      `tf_keras`) e `projeto_zu/code` (a ResACEUnet, ambiente `~/envs/zu`); os scripts acrescentados (`train_ref.py`,
      `predict_blocks.py`, `evaluate_val.py`) e os desvios de compatibilidade estão no `README.md` de cada `results/`.
    - `projeto_*/results/<modelo>/` tem o formato de uma pasta de modelos (`info.json`, `marlim/patch_*/`, `f3/`
      com `predicted.npy` gravado pelo código dos autores), então os notebooks de `Blocks/` só analisam.
    - Na raiz ficam só os dois projetos; os auxiliares moram em `aux/`. `aux/rodar_blocos.py --base <pasta> --models ...`
      roda os três notebooks de `Blocks/` para qualquer pasta de modelos (cópia temporária com `BASE_PATH`/`MODELS`/`PATCH_IDS`
      trocados; saída em `aux/logs/`); as filas da GPU são `.sh` em `aux/` (log em `aux/logs/fila.log`).
    - `aux/controle/` treina pelo `Model/1 - Format.ipynb` e pelo `Model/2 - Model.ipynb` sem tocar no `Task/info.json` nem no `Model/Backup` (`treinar.py`);
      `aux/experimentos.py` testa pré (contraste casado, z-score do bloco) e pós-processamento (suavização) por bloco;
      `metricas_blocos.py` mede a continuidade (pedaços por 10 mil voxels, no limiar 0,5 e no orçamento igual ao fseg-70) e o
      Marlim contra o especialista (`aux/logs/metricas_blocos.csv`).
    - `aux/mapeamento.py` mede, no F3, quanto das falhas do modelo do artigo do Wu (`wu_artigo_2018`) e do fseg-70 cada modelo acha
      (orçamento igual, tolerância de 3 amostras; `aux/logs/mapeamento.csv`); `aux/sintetico.py` dá o IoU sintético no 0,5 e no melhor limiar, a AUC
      e o IoU nas validações do Wu (200–219) que cada modelo não viu (`aux/logs/sintetico.csv`); `aux/metricas_sinteticas.py` (CPU) mede no teste
      sintético as candidatas a métrica de escolha (AP, F1 com tolerância, clDice, continuidade) para a correlação com os blocos no README; `aux/ablacao.sh` + `ablacao_pos.sh` é a ablação
      perda × otimizador (UNet do Wu/`dataset_wu` e MACNN/`dataset_74`), treinada em `aux/controle/model_3..6`.
    - Relatórios: `aux/readme_task.py` refaz o `Validation/REPORT.html`, um arquivo só e sem dependência (só os modelos do `Model/Backup`
      com o Wu e o Zu como régua; textos em `aux/readme_task_textos.json`), sem 3D. O item 2 (as redes v2, por que a normalização atrapalha e as predições lado a lado) é a seção `item2` do
      REPORT, feita pelo `itemTwo()` do `aux/report_novas.py`; os números de "seção N" dentro de um link saem da âncora, então uma seção nova não desnumera o texto (o antigo `NETWORK.html` foi juntado a ele em 03/12). O 3D dos blocos é a pasta `Validation/` da raiz
      (no `.gitignore`), gerada só sob pedido do usuário por `aux/validation.py` para os modelos do `MODELS` no topo dele: `index.html`,
      `src/index.js` (o visualizador, cuja fonte mora em `aux/validation/` e é copiada a cada rodada), `blocks/<bloco>/` (a sísmica) e
      `results/<modelo>/` (`info.json` reduzido com a legenda e as predições); zipada, abre em qualquer computador sem internet. O
      `Validation/README.md` explica o formato e como gerar para outros modelos; **antes de tocar no `Validation/`, leia a seção "Leia antes de mexer" dele**:
      só o `validation.py` escreve lá (`--add`, `--drop` e `--rename` para uma renumeração; nunca `mv`/`cp`/`sed` à mão, que foi o que apagou da tela as
      predições dos modelos 3–29 em 10/12), e toda mudança termina no `aux/validation_conferir.py` em "tudo certo" (o `aux/validation_teste.py` testa a
      página no Chrome, a seleção pelos filtros inclusive, e o `aux/validation_pesos.py` reprediz cada modelo pelo `model.pth` e exige a predição da tela).
      O hook do `.claude/settings.local.json` (`aux/validation_guarda.py`) recusa qualquer escrita à mão no `Validation/`. A nota geral de escolha é o clDice com tolerância de 3 amostras no
      orçamento igual (`aux/cldice_blocos.py`: F3 contra o modelo do artigo do Wu, Marlim contra o especialista na inline anotada); no 3D
      o esqueleto é a união dos esqueletos 2D das seções inline e crossline, porque o `skeletonize` 3D do scikit-image reduz uma superfície
      a linhas. `aux/teste_metricas.py` é o teste que a escolheu (defeitos de propósito e concordância entre os patches do Marlim); `aux/readme_projetos.py` gera o `README.html`
      de `projeto_wu` e `projeto_zu` (pipeline, rede, arquivos do `code/`, como rodar); `aux/esquemas.py` desenha as redes e os
      fluxos em SVG. O relatório antigo ficou em `aux/README_anterior_23-11.html`.
    - Disco: cada modelo grava ~3,7 GB de `predicted.npy` nos dois blocos (Marlim 4 × 0,9, F3 0,1; até 11/12 o F3 inteiro somava 1,1); 35 modelos encheram o
      disco em 26/11. Confira o espaço antes de rodar muitos modelos.

## Convenções que atravessam o repositório

- **Módulo é pasta com `index.py`** exportando o tipo principal: `from Network.index import ModelNetwork`,
  `from Losses.index import Losses`, `from Synthetic.SyntheticWU.Nature.index import NatureSelector`. Notebook fora da pasta ajusta
  o path (`sys.path.append('../../Model')` nos `Blocks/`; o `Synthetic/SyntheticWU/Utils/index.py` põe a raiz e o `Model/`).
  Importar módulo nunca executa trabalho.
- **Eixos:** os datasets são gravados em `(x, z, y)` — o `saveTile` transpõe `(0, 2, 1)` na saída do gerador, e
  `Synthetic/utils.formatAxis` faz o mesmo para visualizar. Os tiles reais (os `.dat` dos blocos e as regiões) são
  `(inline, z, xline)`, o mesmo arranjo.
- **Nova rede:** arquivo em `Model/Network/types/X.py`, import e um `if` em `ModelNetwork.get()` com uma linha
  MAIÚSCULA citando a origem; o nome usado ali é o que vai em `Task/info.json`. Hoje (desde a limpeza de 04/12, só redes com modelo no
  `Model/Backup`):
  - `dbrnet` (a antiga `unet3d_v2`: um `info.json` com o nome velho só carrega trocando o nome) e `dbrnet_notnorm` (01/12: o mesmo
    arquivo com `batchnorm=False`);
  - `dbrnet_v2` (a nossa rede final, fechada em 03/12: `types/DBRNetV2.py`, `model_16` no `dataset_wu` (era o 54), `21`–`22` nos datasets
    do item 3; a `dbrnet` original não se toca; as 27 edições testadas estão no `aux/protocolo_rede.md`, o código delas em `aux/arquivo_redes/`);
  - `resaceunet_grva` e os controles `resaceunet_grva_notnorm` e `resaceunet_grva_batchnorm` (03/12: cada GroupNorm trocado só pela
    escala e deslocamento por canal, ou pelo BatchNorm3d, por `swapNorm`);
  - `resaceunet_grva_v2` (03/12, `types/ResACEUnetV2.py`: a `resaceunet_grva` sem GroupNorm nem LayerNorm, atenção por cosseno, entrada
    em z e as duas leituras no z da `dbrnet_v2`; `model_23` no `dataset_wu` (era o 95), `24` no 74 e `25` no mix);
  - `resaceunet_zu` (a do artigo, 3 estágios, do primeiro commit) e `resaceunet_grva_2` (26/11: a híbrida, esqueleto e entrada em z da
    `unet_wu_z`, pares residuais e os blocos ACE do Zu nos níveis 1/4 e 1/8; 14,9 M com nf 16);
  - `macnn`, `faultseg_plus` (a UNet do FaultSeg3D Plus, transpilada do Keras dos autores em `Documents/Reference/projeto_wu_plus`, com a
    entrada em z da `unet_wu_z`) e `unet_wu_z` (a UNet do FaultSeg3D, sem normalização, com a entrada `[0, 1]` do percentil levada de volta à
    escala z).

  Em 09/12, a pedido do usuário, saíram do `Model/Backup` (e do `Validation`) todos os modelos das variantes que não são v2: `dbrnet`,
  `dbrnet_notnorm`, `resaceunet_grva`, `resaceunet_grva_notnorm`, `resaceunet_grva_batchnorm` e `resaceunet_grva_2` (o código delas continua
  no `ModelNetwork`); ficam a `dbrnet_v2`, a `resaceunet_grva_v2`, a `resaceunet_zu`, a `macnn`, o Plus e a UNet do Wu. Saíram também os
  modelos do `dataset_regions` (32, 63, 74, 93), que não é mais usado.
  Saíram em 04/12: `unet_3d`, `segresnet`, `unet_wu`, `ensemble` e as da campanha Multiscale e da Marcia (`resaceunet_wu`,
  `fault_seg_net`, `nru_net`, `fault_edge_former`, `nra_sanet`). O código e o `index.py` de antes estão em
  `aux/arquivo_redes/04-12_limpeza/` (o `LEIAME.md` de lá diz como voltar a carregar um modelo antigo).
- **Nova loss:** classe em `Model/Losses/index.py` e entrada em `Losses.options` (`cross_entropy`, `dice_focal`,
  `dice_ce`, `focal`, `smooth_dice`, `compound`, `tversky`, `dice_focal_cldice`, `ce_dice_balanced` — a CE-Dice do FaultSeg3D Plus —, `bce_balanced` — a BCE balanceada do
  FaultSeg3D). Toda loss força `float32` fora do autocast. No MONAI 1.5.2 o termo
  focal do `DiceFocalLoss` é sempre sigmoide, mesmo no caso multiclasse — considere isso antes de comparar campanhas
  `dice_focal`.
- **Aumentação:** só pelo `augmentations` do `info.json` (`null`/ausente = tiles do `Format` como estão, bit a bit igual
  ao pipeline sem ela). `Model/Augmentation/index.py` reproduz o `build_data.py` da ResACEUnet (as chaves `contrast` (gamma),
  `rotate90`, `flip`, `rotate`, `smooth`, `noise` e `crop` (recorte falha/fundo), mais `stretch` (estira um eixo, por padrão o z, de um fator ≥ 1: as duas taxas de amostragem do FaultSeg3D Plus); chave fora de `Augmentation.OPTIONS`
  levanta erro) mais o `zoom` isotrópico (fator ≥ 1, para cobrir o período de 17–25 px
  das falhas do Marlim) e o `gain` (o desvio do tile multiplicado por um fator sorteado: a rede sem normalização passa a
  aceitar o contraste menor com que os blocos chegam pelo p01/p99), sorteado no `DataLoader` com semente `(42 + trial, época, índice)`,
  na ordem do JSON e só no treino; `n_aug` (padrão 1, como nos autores) é quantas variações de cada tile entram por
  época. Os eixos do config são os nossos `(x, z, y)`: giros e flips em `[0, 2]`. Com `crop`, a
  rede é montada na janela e o `Trainer`/`4 - Predict` predizem o tile inteiro por `Augmentation.infer` (janela deslizante).
- **Pool por `fork` depois de cv2:** notebook que usa cv2 no processo principal e depois cria pool por `fork` chama
  `cv2.setNumThreads(1)` na primeira célula — sem isso os filhos travam em futex e o `pool.map` espera para sempre.
- **Idioma:** identificadores em inglês e `camelCase`; comentários, markdown, títulos de gráfico, commits e relatórios
  em português. O relatório de qualquer trabalho feito aqui é em português.
- **Estilo de escrita:** uma linha de comentário MAIÚSCULA acima de cada classe, sem docstring, sem type hint, sem
  underscore inicial, chamada nunca quebrada em várias linhas; nos notebooks, uma etapa por célula terminando numa prova
  visível (print, tabela ou figura), e a explicação vai no markdown da seção, em tópicos.
