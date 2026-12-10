# RESULTS — o sintético dedicado ao Marlim (`MarlimSynthetic/`, `Dataset/dataset_marlim`)

Resumo do trabalho de 03/12 a 10/12/2026, para outro chat continuar de onde parou. Os detalhes técnicos de cada etapa estão no
`MarlimSynthetic/README.md`; o passo a passo didático, no `MarlimSynthetic/REPORT.html`; as regras do projeto, no `CLAUDE.md`.

## 1. O pedido

Criar um `dataset_marlim`: um sintético dedicado ao bloco Marlim, com `synthetic.json` próprio, feito numa pasta nova (`MarlimSynthetic/`)
para não mexer no resto. O perfil dos tiles tem de ser o do Marlim em todas as regiões, as falhas têm de ser boas, e qualquer rede
(`dbrnet_v2`, UNet do Wu, ResACEUnet do Zu, `resaceunet_grva_v2`, Plus) treinada com ele tem de achar mais falhas do especialista no Marlim
do que a mesma rede treinada no `dataset_wu`. Comparar com as referências e com o especialista, que anotou só as falhas principais em cada
patch (1200, 1300, 1400, 2600). Iterar até ficar bom. O método deve servir depois para outros blocos (F3 etc.). No fim, treinar as redes no
`dataset_marlim` sozinho, no mix com o Wu e no mix dos três (74 + Wu + Marlim).

## 2. Onde está hoje

- **Padronização de 10/12 (pedido do usuário), a rodada que vale daqui para a frente.** Todos os datasets do Marlim seguem a receita da V15
  (as três regiões na proporção 59/26/15%):
  - `dataset_marlim`: 220 tiles (`files/calibration/regions_v15_220.json`: 130 raso, 57 fundo, 33 brilhante);
  - `dataset_marlim_1000`: 1000 tiles (`regions_v15_1000.json`: 591, 258, 151);
  - `dataset_marlim_wu`: 110 do `dataset_marlim` (um a cada dois, para manter as regiões) + os 220 do `dataset_wu`;
  - `dataset_marlim_74`: os 220 do `dataset_marlim` + 220 do `dataset_wu` + 220 do `dataset_74`;
  - `dataset_marlim_wu_40` (o antigo `dataset_wu_marlim`): 330 do `dataset_marlim_1000` (um a cada três) + os 220 do Wu = 550, 40% de Wu.
    Não entra no `task.json`: os modelos 141–149 e 151 (as 4 redes; treinados na V15 com 330 tiles sorteados antes e 40 épocas) voltaram ao
    `Model/Backup` com o dataset renomeado no `info.json`, nos logs e no `Validation`. O Plus desse mix (150) ficou no arquivo.
  O `Task/task.json` (cópia em `Documents/Reference/aux/tasks/marlim_padrao.json`) treina `dbrnet_v2`, `resaceunet_grva_v2`, `unet_wu_z` e
  `resaceunet_zu` nos quatro, na receita das comparações do `dataset_wu` (o `processing` dos model_54, 95, 1 e 27 com o dataset trocado:
  100 épocas, trial 0). **O usuário roda o `task.json` e avisa; aí os modelos novos substituem os da V15 no `Validation` e no `REPORT.html`.**
  Os modelos novos vão ser numerados a partir do 152: no `Validation`, tirar os 152–157 antigos (`--drop`) antes de acrescentar os novos.
  Os modelos de 1000 tiles do arquivo (102–114, 127–130) são da V7/V12 com 17–22 épocas: não valem como `dataset_marlim_1000`.
- **Os testes de antes saíram do `Model/Backup`**: os modelos 102–157 (V7 a V15) estão em `Documents/Backups/MarlimSynthetic/`, sem os
  `predicted.npy` (o `info.json`, os pesos e as figuras ficaram); nos logs dos blocos (`cldice_blocos.csv`, `metricas_blocos.csv`,
  `orientacao.csv`, `silencio.csv`) as linhas deles estão no grupo `MarlimSynthetic`. Os da V15 (141–157) seguem no `Validation` até a troca.
  O `MarlimSynthetic/Report/index.py` lê os dois lugares (`SOURCES`: o `Model/Backup` e o arquivo, cada um com o seu grupo no
  `cldice_blocos.csv`); os modelos novos de Marlim no `Backup` ganham a etiqueta `padrão` (ex.: `dataset_marlim padrão`).
- **Mix antigo sem uso**: `dataset_74_wu_marlim` aponta para o `dataset_marlim` de 330 tiles, que não
  existe mais (o de 220 tem os nomes `img_0000`–`img_0219`). O que está abaixo, até a seção 9, é o histórico das versões V1–V15.

- **`Dataset/dataset_marlim` = V15** (desde 09/12): 330 tiles em três regiões (`MarlimSynthetic/files/calibration/regions_v15.json`):
  - 195 no raso e na zona média (centro em z 64–800, parâmetros da V7, com falhas);
  - 85 no fundo (z 1200–1536, sem falhas, com os arcos de migração);
  - 50 no pacote brilhante (z 850–1150, falhas tipo Wu).
- **Mix recomendado: `Dataset/dataset_wu_marlim`** (antes `dataset_marlim330_wu`): os 220 do `dataset_wu` e os 330 do `dataset_marlim`, ou
  seja 550 tiles com 40% de Wu nos lotes. Treino com 40 épocas (os passos do `model_1`). O `dataset_74_wu_marlim` (110 do 74 + 220 do Wu +
  330 do Marlim, 33 épocas) fica para comparação; o `dataset_marlim` sozinho, 67 épocas.
- **Resultado:** quatro das cinco redes passam o `dataset_wu` no Marlim com a V15 (tabela da seção 5). A exceção é a `dbrnet_v2`, que
  passou o Wu na V14 (0,223 ± 0,004) e cai na V15 (0,188). **Ainda não há uma versão boa para todas as redes ao mesmo tempo.**
- **O pacote brilhante** (z 850–1150) continua sendo o ponto fraco: a cobertura do traço do especialista lá (~0,20–0,35) segue abaixo da
  rede treinada só no Wu (~0,40).
- **Onde ver:**
  - `Validation/index.html`: o 3D com todos os datasets e as redes treinadas; o atalho "MELHOR ATÉ AGORA" mostra a V15 contra o
    `dataset_wu`;
  - `Validation/REPORT.html`, seção "O dataset do Marlim";
  - `MarlimSynthetic/REPORT.html` (só nele; a cópia na pasta do dataset saiu em 10/12): o relatório enxuto, com o esquema do caminho, do
    gerador e das regiões, um tile etapa por etapa, a comparação Marlim | sintético | Wu em cinco profundidades, o resultado por rede e o
    `synthetic.json`. As figuras saem de `Figures/index.py` (`process`, `comparison`; geram na CPU, ~40 s) e a página de `python run.py readme`.
- **Sem sementes (10/12, pedido do usuário):** só a semente 0 conta. Foram apagados do `Model/Backup` (52 GB) e do `Validation` todos os
  modelos com `trial` > 0 (34, 35, 38, 39, 57–60, 98, 99, 142, 143, 145, 146, 148, 149); o filtro "semente" saiu do `index.html` e o
  `REPORT.html` usa só a semente 0. O teste da divisão por semente (`marlim-divisao`) e o Zu da V15 (`falhas-restaura`) foram interrompidos.
  O arquivo `Documents/Backups/MarlimSynthetic` ainda guarda testes com semente > 0 (sem predição).

## 3. O método

1. **Perfil** (`MarlimSynthetic/Profile`): 12 medidas por tile de 128³ (desvio, saturação, curtose, fração morta, período RMS e de pico,
   tendência de energia, mergulho e mergulho p90 dos refletores, "plano ou caótico", continuidade e aspereza lateral), nos 3 264 tiles dos
   quatro patches do Marlim, no `dataset_wu` e no sintético. O Marlim muda muito com a profundidade (raso fino, zona caótica, pacote
   brilhante saturado em z 850–1150, fundo fraco cheio de arcos de migração); o Wu é um tile "médio" (período 8–10, desvio ~0,19).
2. **Gerador** (`MarlimSynthetic/Generator`, `MarlimGenerator`, subclasse do `SyntheticGenerator`, que não mudou): cada tile é uma janela de
   128 amostras numa coluna do Marlim; a profundidade do centro é sorteada e cada parâmetro é uma curva com 14 nós (z 150…1500) avaliada em
   cada z da janela. Fundo do mar em z 170–420 com a água em 0,5026; saída já na escala [0, 1] do p01/p99 do bloco.
3. **Calibração sem treinar rede** (`MarlimSynthetic/Calibration`): gera 24 tiles por faixa, mede, compara com o Marlim na profundidade de
   cada tile e corrige cada curva pela sua medida (amplitude → desvio, período → período, ruído → aspereza, dobra → mergulho, arcos → plano,
   cauda → curtose, falhas → falhas por 128 traços). Passo multiplicativo ×0,67–×1,5, amortecido e suavizado entre nós; 12 rodadas e média de
   Polyak das 6 últimas. Realismo pelo C2ST (classificador Marlim × sintético: `dataset_wu` 1,00; calibrado 0,63; Marlim × Marlim 0,47).
   A anotação do especialista não entra na calibração.
4. **Régua** (validação por treino): receita do `model_1` (BCE balanceada, Adam 1e-4 constante, lote 2, nf 16), sempre com o **mesmo número
   de passos** (épocas = 100·200/(0,909·n tiles)). Nota no Marlim = clDice com tolerância de 3 amostras no orçamento igual, contra o
   especialista, na inline anotada dos 4 patches (média); F3_wu = a mesma conta contra o modelo publicado do Wu. Testes pelo
   `MarlimSynthetic/run.py treinar` (gravam em `MarlimSynthetic/files/runs`, sem predições); rodadas oficiais pelo `Task` (via
   `Documents/Reference/aux/rodada2.sh`), que gravam no `Model/Backup` com blocos, métricas e o `Validation`.
5. **Iteração**: o erro por faixa de profundidade (cobertura e acerto do traço do especialista) diz o que mudar no gerador.

## 4. As versões

Nota no Marlim (clDice). Referências no `dataset_wu` (3 sementes): `dbrnet_v2` 0,206 ± 0,009; UNet do Wu 0,168 ± 0,008; Plus 0,203 ± 0,004;
`resaceunet_grva_v2` 0,206 ± 0,005; ResACEUnet do Zu 0,128 ± 0,007.

| versão | o que mudou | resultado | o que ensinou |
|---|---|---|---|
| V1–V4 | calibração inicial; mais falhas; força por profundidade; densidade só na rocha | UNet 0,160–0,173 | sobe o raso, perde o pacote brilhante e o fundo |
| V5 | borrão lateral fraco (falha corta seco) | UNet 0,189, dbrnet 0,143 | corte nítido dá precisão à UNet |
| V7 | rejeito 0,6–2,5 períodos, rótulo só na falha visível | dbrnet 0,203, UNet 0,168 | a melhor para as duas juntas; base das seguintes |
| V8–V9 | sem arcos de migração | nenhuma passa o Wu nas duas | sozinho, o sintético do Marlim não basta |
| mix V7 1 220 (18% Wu) | V7 + os 220 do Wu | todas ~0,20 (UNet 0,202, Zu 0,196, dbrnet 0,199) | sobe as redes fracas, não as fortes |
| mix V7 40% Wu | 330 do V7 + 220 do Wu | UNet 0,221 ± 0,009, dbrnet 0,202 ± 0,031 | a proporção importa |
| V10, V11 | sintético só no raso / sem tiles fundos | piora | os arcos do fundo seguram os eventos de 45° |
| V12 | arcos mais fortes no fundo | teste 0,224, oficial 0,203 | o teste não se repetiu: ruído de semente e divisão |
| V13 | fundo sem falhas | dbrnet 0,209 ± 0,014 | some a marcação do fundo, vai para o raso |
| V14 | sem tiles centrados no pacote brilhante + fundo sem falhas | oficial: dbrnet 0,223 ± 0,004, UNet 0,235 ± 0,023; Plus 0,204 (teste) | dbrnet e UNet passam o Wu; o Plus não |
| **V15** | V14 + região no pacote brilhante com falhas tipo Wu (rejeito 1,5–3,5 períodos, 68–82°, cortando a inline perto do mergulho verdadeiro) | grva 0,248, UNet 0,224, Plus 0,217, Zu 0,198, dbrnet 0,188 | a atual; quatro redes passam o Wu, a dbrnet_v2 não |

## 5. Resultado da V15

Rodada oficial pelo `Task` (modelos 141–157), nota no Marlim (média dos 4 patches) contra a mesma rede no `dataset_wu`:

| rede | `dataset_wu` | **`dataset_wu_marlim`** (40% de Wu) | só o `dataset_marlim` | `dataset_74_wu_marlim` |
|---|---|---|---|---|
| `resaceunet_grva_v2` | 0,206 ± 0,005 | **0,248** (0,258 / 0,230 / 0,258) | 0,220 | 0,241 |
| UNet do Wu (`unet_wu_z`) | 0,168 ± 0,008 | **0,224** (0,212 / 0,232 / 0,229) | 0,204 | 0,226 |
| Plus (`faultseg_plus`) | 0,203 ± 0,004 | 0,217 (1 semente; no teste 0,224 ± 0,006) | – | – |
| ResACEUnet do Zu | 0,128 ± 0,007 | 0,198 (1 semente; sementes 1 e 2 rodando) | – | – |
| `dbrnet_v2` | 0,206 ± 0,009 | **0,188** (0,209 / 0,181 / 0,174) | 0,180 | 0,233 |

A mesma comparação na V14 (oficial, 131–140) e no teste da V15 (`files/runs`):

| rede | V14 oficial | V15 teste (610 tiles, 36% Wu) | V15 oficial |
|---|---|---|---|
| `dbrnet_v2` | **0,223 ± 0,004** | 0,223 ± 0,026 | 0,188 ± 0,019 |
| UNet do Wu | **0,235 ± 0,023** | 0,204 ± 0,027 | 0,224 ± 0,011 |
| Plus | 0,204 ± 0,020 (teste) | 0,224 ± 0,006 | 0,217 (1) |
| `resaceunet_grva_v2` | – | 0,250 ± 0,014 | **0,248 ± 0,016** |

- O F3_wu fica perto do Wu na `dbrnet_v2` e na UNet (0,65–0,69); cai mais no `dataset_marlim` sozinho (0,51–0,58).
- A `dbrnet_v2` é a rede mais sensível à composição do dado: o teste da V15 (com a V14 inteira mais 60 tiles brilhantes) deu 0,223, e a
  oficial (330 tiles redistribuídos entre as regiões) deu 0,188. No mix dos três, ela vai a 0,233 (uma semente).
- O melhor modelo de cada rede está no atalho "MELHOR ATÉ AGORA" do `index.html`.

## 6. Os achados que valem para qualquer bloco

- **Sozinho o sintético do bloco não basta**: as falhas do pacote brilhante quem ensina é o Wu. O certo é o mix, com ~40% de Wu nos lotes
  (com 18% a rede perde sensibilidade lá; não é efeito do limiar: no 0,5 fixo a cobertura cai de 0,38 para 0,22).
- **O sintético não deve ensinar o que não é do bloco**: os tiles sintéticos do pacote brilhante (V7) ensinavam uma falha diferente da real, e
  as falhas sintéticas do fundo faziam a rede marcar os eventos retos de ~45° do fundo do Marlim, que não são falha (as sementes ruins
  gastavam 30–46% do orçamento lá). O que funcionou: fundo com arcos e sem falhas; no pacote brilhante, só falhas "tipo Wu" (V15).
- **Treinar mais não resolve**: no `dataset_wu`, 3× os passos pioram o Marlim (0,206 → 0,189) e o F3_wu enquanto o val_iou sobe (decora o
  sintético).
- **O ruído manda nas conclusões**: o treino é determinístico (repetir o mesmo treino dá ±0,004), mas trocar a semente ou só a ordem das linhas
  do mix (que muda a divisão treino/validação) muda a nota em ±0,03. Com 3 sementes, diferenças de ~0,02 não se separam. **Uma versão só é
  adotada depois do teste e da rodada oficial** (a V12 caiu na oficial).
- **Calibrar por medidas é barato e acerta o sinal**, mas o realismo das medidas não é a meta: a V5 piorou o C2ST (0,63 → 0,78) e melhorou a
  rede (corte nítido).

## 7. O que falta e próximos passos

1. **Uma versão boa para todas as redes.** Hoje a V14 é a melhor para a `dbrnet_v2` (0,223) e a V15 para as outras. Caminhos, do mais
   barato ao mais caro:
   - a V15 com a proporção das regiões da V14 (mais raso, menos pacote brilhante), ou com o pacote brilhante em 20–30 tiles;
   - o mix dos três (onde a `dbrnet_v2` deu 0,233 na V15) em 3 sementes, nas cinco redes;
   - a V15 com 3× menos falhas na região brilhante (o dobro de falhas pode ensinar a marcar demais).
   Testar sempre pelo `run.py treinar` (3 sementes, sem gravar predição) e só então fazer a rodada oficial.
2. **O pacote brilhante.** A cobertura lá segue abaixo da rede só no Wu. A V15 sobe a da `dbrnet_v2` no teste (até 0,35 / 0,32), mas não
   de forma estável. Hipótese aberta: as falhas reais de lá aparecem como eventos lineares íngremes (reflexão no plano de falha, difração),
   não só como degrau do refletor.
3. **A rodada padronizada** (seção 2): depois dela, refazer a tabela da seção 5 com os modelos novos e trocar o `Validation`.
4. **Levar o método ao F3** (`MarlimSynthetic/README.md`, seção 6): trocar a fonte dos tiles reais no `perfil` (`Profile.BLOCKS` já tem o
   F3), recalibrar e repetir as regras de ouro: proporção de ~40% de Wu, nada de falha onde o bloco não tem, só falhas "tipo Wu" no regime
   que o Wu já ensina.
5. **Commitar** (só a pedido do usuário). Ficaram de fora do git: `MarlimSynthetic/files/` (gitignored), datasets e pesos.
6. **Pendências de limpeza:**
   - Os modelos 102–130 (V7 e V12) estão no `Model/Backup` sem `predicted.npy` e fora do `Validation`.
   - Os 131–140 (V14) têm predição, mas saíram do `Validation` (a regra é trocar pelo da versão atual).
   - Para voltar algum: `validation.py --add model_N` (se tiver predição) ou `aux/rodar_blocos.py --models model_N` antes (GPU).
   - O `REPORT.html` mostra menos modelos nas seções antigas (as redes não-v2 foram apagadas); os textos dessas seções podem citar modelos
     que não existem mais.

## 8. O que levar em conta (regras do usuário e armadilhas)

- **Commit só a pedido.** Há ~600 arquivos modificados ou novos no `git status`; nada desta tarefa foi commitado.
- **`Validation/index.html`**: nunca tirar modelo, rede ou dataset por conta própria; "mais leve" não autoriza (em 09/12 tirei 89 modelos e o
  usuário mandou restaurar tudo). **Sempre que o `dataset_marlim` mudar, trocar no `index.html` os modelos dele pelos da versão nova** (no
  `dataset_marlim`, no `dataset_wu_marlim` e no `dataset_74_wu_marlim`, com `dbrnet_v2`, UNet do Wu e `resaceunet_grva_v2`). O atalho
  "MELHOR ATÉ AGORA" (primeiro do `PRESETS` do `Documents/Reference/aux/validation.py`) mostra o melhor de cada dataset contra a mesma rede
  no `dataset_wu`. `validation.py --add a,b` acrescenta; `--drop a,b` tira; `--drop nada` só reescreve o índice. A tela abre na inline 20, crossline 20 e
  tempo 430 no F3 e no F3_wu (`START` no `validation.py`; no F3_wu, que começa em z 334, o tempo vira o índice 96); nos patches do Marlim,
  inline e crossline no meio e o tempo no fim (z 1600), para mostrar o bloco inteiro (pedido de 10/12). Cada cartão mostra, em letra
  pequena, os dados do modelo selecionado (`dados`, do `getData` do `validation.py`): o total por fonte e quantos de cada foram para o
  treino, refazendo a divisão do `1 - Model` com a semente do `division`; dataset que mudou depois do treino usa o `HISTORY` (só o total). Os cartões
  ficam recolhidos num resumo e abrem os filtros e os dados de treino com o mouse em cima; o olho de cada cartão o reduz a uma pílula (o S faz os dois; o botão
  "seleção" do topo saiu). Pedido de 10/12, para não tampar a cena.
- **Apagado a pedido em 09/12**: do `Model/Backup`, todos os modelos das redes não-v2 (`dbrnet` 3, 4, 9, 13, 21, 68, 76; `dbrnet_notnorm` 66;
  `resaceunet_grva` 7, 8, 11, 15, 23, 69, 70; `resaceunet_grva_2` 18, 19, 22; `_notnorm` 96; `_batchnorm` 97) e os do `dataset_regions`
  (32, 63, 74, 93); do `Dataset/`, o `dataset_marlim_wu` (mix antigo) e o `dataset_syntest` (área do L-SHADE). Os `predicted.npy` dos modelos
  102–130 (V7 e V12) foram apagados para liberar disco: eles não estão no `Validation` e refazer exige GPU (`aux/rodar_blocos.py`).
- **Nomes**: o mix de 40% chama-se `dataset_wu_marlim` (era `dataset_marlim330_wu`; os `info.json` dos modelos 115–126 e 131–136 foram
  trocados para o nome novo). O `dataset_marlim` tem sempre **330 tiles** para o mix ter 40% de Wu. Modelos por versão: 102–120 = V7,
  121–130 = V12, 131–140 = V14, 141–157 = V15 (os geradores de relatório marcam a versão por esses intervalos: `VERSIONS` no
  `aux/report_novas.py` e no `MarlimSynthetic/Report/index.py`; uma rodada nova precisa de um intervalo novo lá).
- **GPU**: um job por vez; filas em `systemd-run --user --unit=... --collect -p OOMPolicy=continue`; análises de CPU com `-p MemoryMax=...`.
  Matar processo pelo PID ou pela unit, nunca `pkill -f`.
- **Disco**: cada modelo do `Task` grava ~5 GB de `predicted.npy` nos três blocos (Marlim 3,6, F3 1,1, F3_wu 0,1); os testes do
  `files/runs` não gravam predição. `BLOCOS='--blocks marlim f3_wu' bash rodada2.sh ...` pula o F3.
- **Divisão por trial (10/12)**: o `1 - Model` passou a sortear a divisão treino/validação/teste com `random_state = 42 + trial` (antes, 42
  fixo); o `seed` vai para o `division` do `info.json` e o `3 - Predict` usa ele (42 nos modelos antigos). O trial 0 não muda. Todos os
  modelos até o 157 e os testes até o `files/runs/model_64` (Zu t1 da V15) usaram a divisão 42; o Zu t2 da V15 (`model_65`) já usa a nova.
  O teste `cadeia_divisao.sh` (`dbrnet_v2` no `dataset_wu`, sementes 1 e 2, `files/runs`) mede o efeito contra os `model_57/58`.
- **Escala e eixos**: tiles `(x, z, y)`; o `Format` do `dataset_marlim` usa o corte do bloco (0, 1) com rótulo `percentile`.
- **O `dataset_74` é intocável** (só ler) e o usuário o considera ruim; o `dbrnet` original (`Unet3D_V2.py`) não se toca.

## 9. Comandos

```bash
conda activate torch-gpu
cd MarlimSynthetic
python run.py gerar --name dataset_marlim --regions files/calibration/regions_v15.json --fast   # o dataset atual (330 tiles)
python run.py gerar --name X --root files/datasets --params P.json --depth 64 800 --n 330 --fast  # um dataset de teste
python run.py juntar --name mix --sources ../Dataset/dataset_wu/DataBase.csv files/datasets/X/DataBase.csv   # um mix de teste
python run.py treinar --dataset ../MarlimSynthetic/files/datasets/mix --network dbrnet_v2 --trial 0   # treino de teste (mesmos passos)
python run.py readme                                                                                  # refaz MarlimSynthetic/REPORT.html
cd ../Documents/Reference/aux
BLOCOS='--blocks marlim f3_wu' bash rodada2.sh <nome> 0           # rodada oficial pelo Task, lendo tasks/<nome>.json (formato do Task/task.json)
python validation.py --add model_N,...                             # põe modelos no Validation
python readme_task.py                                              # refaz Validation/REPORT.html
```
