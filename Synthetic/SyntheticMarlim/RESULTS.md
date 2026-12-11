# RESULTS — o sintético dedicado ao Marlim (`Synthetic/SyntheticMarlim/`, `Dataset/dataset_marlim`)

Resumo do trabalho de 03/12 a 10/12/2026, para outro chat continuar de onde parou. Os detalhes técnicos de cada etapa estão no
`Synthetic/SyntheticMarlim/README.md`; o passo a passo didático, no `Synthetic/SyntheticMarlim/README.html`; as regras do projeto, no `CLAUDE.md`.
Tudo roda pelo `Synthetic/SyntheticMarlim/Analysis.ipynb` (o `run.py` saiu em 10/12).

**Nomes dos modelos:** em 10/12 o `Model/Backup` foi renumerado de 1 a 29, na ordem de antes (o `model_54`, a `dbrnet_v2` do `dataset_wu`, virou
o `model_16`; o 95, a `resaceunet_grva_v2`, o 23; o 27, o Zu, o 14; os 141, 144, 147 e 151 da V15, os 26–29). Os apagados aparecem como
`apagado_N` nos logs; os do arquivo (`Documents/Backups/MarlimSynthetic`, 102–159) ficaram com os números deles. Abaixo, os números do
histórico são os da época.

## 1. O pedido

Criar um `dataset_marlim`: um sintético dedicado ao bloco Marlim, com `synthetic.json` próprio, feito numa pasta nova (`Synthetic/SyntheticMarlim/`)
para não mexer no resto. O perfil dos tiles tem de ser o do Marlim em todas as regiões, as falhas têm de ser boas, e qualquer rede
(`dbrnet_v2`, UNet do Wu, ResACEUnet do Zu, `resaceunet_grva_v2`, Plus) treinada com ele tem de achar mais falhas do especialista no Marlim
do que a mesma rede treinada no `dataset_wu`. Comparar com as referências e com o especialista, que anotou só as falhas principais em cada
patch (1200, 1300, 1400, 2600). Iterar até ficar bom. O método deve servir depois para outros blocos (F3 etc.). No fim, treinar as redes no
`dataset_marlim` sozinho, no mix com o Wu e no mix dos três (74 + Wu + Marlim).

## 2. Onde está hoje

- **Padronização de 10/12 (pedido do usuário), a rodada que vale daqui para a frente.** Todos os datasets do Marlim seguem a receita da V15
  (as três regiões na proporção 59/26/15%):
  - `dataset_marlim`: 1000 tiles (`regions_v15_1000.json`: 591 raso, 258 fundo, 151 brilhante; até a reestruturação de 10/12 era o
    `dataset_marlim_1000`, e o de 220 do `regions_v15_220.json` saiu);
  - os outros são `data_filter` no `info.json` (o `Model/1 - Format` espalha os N de cada fonte, um a cada len/N, e mantém as regiões):
    `"dataset_marlim"` com `220` (131/56/33), o `dataset_marlim_wu` (`{"dataset_marlim": 110, "dataset_wu": 220}`), o `dataset_marlim_74`
    (`{"dataset_marlim": 220, "dataset_wu": 220, "dataset_74": 220}`) e o `dataset_marlim_wu_40` (`{"dataset_wu": 220, "dataset_marlim": 330}`,
    o antigo `dataset_wu_marlim`, 40% de Wu).
    Não entra no `task.json`: os modelos da V15 nesse mix (as 4 redes, hoje 26–29; 330 tiles da V15 sorteados antes, 40 épocas) estão no
    `Model/Backup`, sem a cópia do `DataBase.csv` (os tiles deles foram regerados). O Plus desse mix (150) ficou no arquivo.
  O `Task/task.json` (24 rodadas; cópia em `Documents/Reference/aux/tasks/marlim_padrao.json`) treina `dbrnet_v2`, `resaceunet_grva_v2`,
  `unet_wu_z` e `resaceunet_zu` no Marlim de 220, nos dois mixes e no de 1000, na receita das comparações do `dataset_wu` (o `processing` dos model_16, 23, 1 e 14 com o dataset trocado:
  100 épocas, trial 0). **O usuário roda o `task.json` e avisa; aí os modelos novos substituem os da V15 no `Validation` e no `README.html`.**
  Os modelos novos vão ser numerados a partir do 30; no `Validation`, os 152–157 do arquivo saem (`--drop`) quando os novos entrarem.
  O usuário começou a rodar o `task.json` em 10/12 às 19h31. Em 11/12, a pedido dele, os 8 primeiros (30–33 no Marlim de 220, 34–37 no Marlim
  110 + Wu 220) entraram nos blocos, no `Validation` (3D) e na seção 8 do `REPORT.html` (tabela "A rodada padrão", que se completa sozinha):
  o `Task` foi pausado na fronteira de um treino (11h28, sem perder época), a GPU predisse os blocos e o `Task` voltou às 12h17 em segundo plano
  (unidade `falhas-task` do `systemd --user`, log em `Documents/Reference/aux/logs/task_retomada.log`); o roteiro é o `aux/logs/integrar_30.sh`.
  Os resultados parciais estão na seção 5b.
  Os 152 e 153 desta rodada (`dbrnet_v2` e `resaceunet_grva_v2` no Marlim de 220 apagado) foram para o arquivo como 158 e 159 e voltaram
  ao `task.json`. Os modelos de 1000 tiles do arquivo (102–114, 127–130) são da V7/V12 com 17–22 épocas: não valem como o de 1000 de hoje.
- **Fidelidade da V7 (10/12, seção REALISMO do `Analysis.ipynb`, calculada na CPU porque a GPU estava com o `Task`):** as redes prontas do
  `dataset_wu` (`model_1`, UNet do Wu, e `model_16`, `dbrnet_v2`) nos tiles sintéticos rotulados, 16 por faixa, com o clDice no orçamento igual à
  fração do rótulo. Elas acham quase toda falha sintética no raso (clDice 0,93–0,94 em z 0–650), um pouco menos na zona média (0,81–0,82, z 650–850) e no
  pacote brilhante (0,68–0,83, z 850–1150), e menos da metade no fundo (0,37–0,40, cobertura 0,44–0,49): o sintético fica mais difícil com a
  profundidade, como o Marlim. O cache está em `files/profile/fidelidade_sintetico_v7_<modelo>.csv`.
- **Os testes de antes saíram do `Model/Backup`**: os modelos 102–157 (V7 a V15) estão em `Documents/Backups/MarlimSynthetic/`, sem os
  `predicted.npy` (o `info.json`, os pesos e as figuras ficaram); nos logs dos blocos (`cldice_blocos.csv`, `metricas_blocos.csv`,
  `orientacao.csv`, `silencio.csv`) as linhas deles estão no grupo `MarlimSynthetic`. Os da V15 (141–157) seguem no `Validation` até a troca.
  O `Synthetic/SyntheticMarlim/Report/index.py` lê os dois lugares (`SOURCES`: o `Model/Backup` e o arquivo, cada um com o seu grupo no
  `cldice_blocos.csv`); os modelos novos de Marlim no `Backup` ganham a etiqueta `padrão` (ex.: `dataset_marlim padrão`).
- **Mix antigo sem uso**: `dataset_74_wu_marlim` aponta para o `dataset_marlim` de 330 tiles, que não
  existe mais (o de 220 tem os nomes `img_0000`–`img_0219`). O que está abaixo, até a seção 9, é o histórico das versões V1–V15.

- **`Dataset/dataset_marlim` = V15** (desde 09/12): 330 tiles em três regiões (`Synthetic/SyntheticMarlim/files/calibration/regions_v15.json`):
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
  - `Synthetic/SyntheticMarlim/README.html`: o relatório didático, com o gerador em 3D etapa por etapa, o que são os 14 nós (no Marlim), a
    calibração passo a passo (o fluxo de uma rodada, um passo número a número e o erro de cada rodada), as regiões, a comparação
    Marlim | sintético | Wu, o resultado por rede e o `synthetic.json`. As figuras saem de `Figures/index.py` e a página da seção RELATÓRIO
    do `Analysis.ipynb`.
- **Sem sementes (10/12, pedido do usuário):** só a semente 0 conta. Foram apagados do `Model/Backup` (52 GB) e do `Validation` todos os
  modelos com `trial` > 0 (34, 35, 38, 39, 57–60, 98, 99, 142, 143, 145, 146, 148, 149); o filtro "semente" saiu do `index.html` e o
  `README.html` usa só a semente 0. O teste da divisão por semente (`marlim-divisao`) e o Zu da V15 (`falhas-restaura`) foram interrompidos.
  O arquivo `Documents/Backups/MarlimSynthetic` ainda guarda testes com semente > 0 (sem predição).

## 3. O método

1. **Perfil** (`Synthetic/SyntheticMarlim/Profile`): 12 medidas por tile de 128³ (desvio, saturação, curtose, fração morta, período RMS e de pico,
   tendência de energia, mergulho e mergulho p90 dos refletores, "plano ou caótico", continuidade e aspereza lateral), nos 3 264 tiles dos
   quatro patches do Marlim, no `dataset_wu` e no sintético. O Marlim muda muito com a profundidade (raso fino, zona caótica, pacote
   brilhante saturado em z 850–1150, fundo fraco cheio de arcos de migração); o Wu é um tile "médio" (período 8–10, desvio ~0,19).
2. **Gerador** (`Synthetic/SyntheticMarlim/Generator`, `MarlimGenerator`, subclasse do `SyntheticGenerator`, que não mudou): cada tile é uma janela de
   128 amostras numa coluna do Marlim; a profundidade do centro é sorteada e cada parâmetro é uma curva com 14 nós (z 150…1500) avaliada em
   cada z da janela. Fundo do mar em z 170–420 com a água em 0,5026; saída já na escala [0, 1] do p01/p99 do bloco.
3. **Calibração sem treinar rede** (`Synthetic/SyntheticMarlim/Calibration`): gera 24 tiles por faixa, mede, compara com o Marlim na profundidade de
   cada tile e corrige cada curva pela sua medida (amplitude → desvio, período → período, ruído → aspereza, dobra → mergulho, arcos → plano,
   cauda → curtose, falhas → falhas por 128 traços). Passo multiplicativo ×0,67–×1,5, amortecido e suavizado entre nós; 12 rodadas e média de
   Polyak das 6 últimas. Realismo pelo C2ST (classificador Marlim × sintético: `dataset_wu` 1,00; calibrado 0,63; Marlim × Marlim 0,47).
   A anotação do especialista não entra na calibração.
4. **Régua** (validação por treino): receita do `model_1` (BCE balanceada, Adam 1e-4 constante, lote 2, nf 16), sempre com o **mesmo número
   de passos** (épocas = 100·200/(0,909·n tiles)). Nota no Marlim = clDice com tolerância de 3 amostras no orçamento igual, contra o
   especialista, na inline anotada dos 4 patches (média); F3 = a mesma conta contra o modelo publicado do Wu. Testes pelo
   seção TREINO DE TESTE do `Analysis.ipynb` (gravam em `Synthetic/SyntheticMarlim/files/runs`, sem predições); rodadas oficiais pelo `Task` (via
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

Rodada oficial pelo `Task` (modelos 141–157 na época; os do mix de 40% são hoje os 26–29), nota no Marlim (média dos 4 patches) contra a mesma rede no `dataset_wu`:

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

- O F3 fica perto do Wu na `dbrnet_v2` e na UNet (0,65–0,69); cai mais no `dataset_marlim` sozinho (0,51–0,58).
- A `dbrnet_v2` é a rede mais sensível à composição do dado: o teste da V15 (com a V14 inteira mais 60 tiles brilhantes) deu 0,223, e a
  oficial (330 tiles redistribuídos entre as regiões) deu 0,188. No mix dos três, ela vai a 0,233 (uma semente).
- O melhor modelo de cada rede está no atalho "MELHOR ATÉ AGORA" do `index.html`.

## 5b. A rodada padrão (parcial, 11/12: 8 de 24 modelos)

Receita das comparações do item 3 (100 épocas, semente 0), uma semente por célula. Nota no Marlim (clDice, média dos 4 patches) e, entre
parênteses, o F3; o `dataset_74` e o 74 + Wu têm o mesmo tamanho dos de Marlim e são a comparação justa do sintético:

| rede | `dataset_wu` | `dataset_74` (220) | 74 110 + Wu 220 | **`dataset_marlim` (220)** | **Marlim 110 + Wu 220** | 40% de Wu (V15, 40 épocas) |
|---|---|---|---|---|---|---|
| `dbrnet_v2` | 0,206 (0,683) | 0,179 (0,612) | 0,203 (0,670) | 0,191 (0,576) `model_30` | **0,243** (0,663) `model_34` | 0,209 (0,654) |
| `resaceunet_grva_v2` | 0,201 (0,666) | 0,190 (0,627) | 0,182 (0,664) | **0,227** (0,558) `model_31` | **0,229** (0,658) `model_35` | **0,258** (0,663) |
| UNet do Wu | 0,167 (0,689) | 0,166 (0,633) | 0,184 (0,647) | **0,210** (0,572) `model_32` | **0,209** (0,683) `model_36` | **0,212** (0,682) |
| ResACEUnet do Zu | 0,136 (0,650) | 0,154 (0,636) | 0,144 (0,638) | **0,167** (0,607) `model_33` | **0,173** (0,663) `model_37` | **0,198** (0,663) |

- **No Marlim 110 + Wu 220 as quatro redes passam o `dataset_wu`**, e a `dbrnet_v2` vai a 0,243, a maior nota dela até hoje (V14 0,223; 40% de
  Wu 0,209). O ganho aparece nos 4 patches, inclusive nos de prova (1200 0,226 → 0,287, 1300 0,186 → 0,207, 1400 0,145 → 0,155, 2600 0,269 →
  0,324), e vem do acerto (0,146 → 0,200), com a cobertura um pouco menor (0,386 → 0,342). O F3 quase não muda (−0,02 a +0,01).
- **Contra o 74 do mesmo tamanho, o Marlim ganha em todas**: no mix, +0,040 (`dbrnet_v2`), +0,047 (grva), +0,025 (UNet) e +0,029 (Zu); sozinho,
  +0,012 a +0,044. O sintético dedicado ensina mais sobre o Marlim do que o sintético genérico.
- **Sozinho, o `dataset_marlim` especializa**: três redes passam o `dataset_wu` no Marlim, a `dbrnet_v2` não (0,191), e o F3 cai em todas
  (0,56–0,61 contra 0,65–0,69). É a lição de sempre: o Wu tem de estar no lote.
- **A proporção**: aqui o mix tem 67% de Wu (110 do Marlim + 220 do Wu), e é o melhor para a `dbrnet_v2`; no de 40% a grva e o Zu vão melhor.
  Os passos também diferem (100 épocas × ~300 tiles contra 40 × ~500), então a comparação entre as duas colunas da direita não é limpa.
- Uma semente só: diferenças até ~0,03 são ruído. A grva no mix (+0,028) está no limite; a `dbrnet_v2`, a UNet e o Zu (+0,037 a +0,042) passam dele.
- Faltam 16 rodadas no `task.json`: o mix dos três (`dataset_marlim_74`), o de 1000 e as duas v2 com a `dice_focal`. A tabela da seção 8 do
  `REPORT.html` se completa a cada vez que ele é refeito (`aux/readme_task.py`), depois de `rodar_blocos.py` e `cldice_blocos.py` nos modelos novos.

## 6. Os achados que valem para qualquer bloco

- **Sozinho o sintético do bloco não basta**: as falhas do pacote brilhante quem ensina é o Wu. O certo é o mix, com ~40% de Wu nos lotes
  (com 18% a rede perde sensibilidade lá; não é efeito do limiar: no 0,5 fixo a cobertura cai de 0,38 para 0,22).
- **O sintético não deve ensinar o que não é do bloco**: os tiles sintéticos do pacote brilhante (V7) ensinavam uma falha diferente da real, e
  as falhas sintéticas do fundo faziam a rede marcar os eventos retos de ~45° do fundo do Marlim, que não são falha (as sementes ruins
  gastavam 30–46% do orçamento lá). O que funcionou: fundo com arcos e sem falhas; no pacote brilhante, só falhas "tipo Wu" (V15).
- **Treinar mais não resolve**: no `dataset_wu`, 3× os passos pioram o Marlim (0,206 → 0,189) e o F3 enquanto o val_iou sobe (decora o
  sintético).
- **O ruído manda nas conclusões**: o treino é determinístico (repetir o mesmo treino dá ±0,004), mas trocar a semente ou só a ordem das linhas
  do mix (que muda a divisão treino/validação) muda a nota em ±0,03. Com 3 sementes, diferenças de ~0,02 não se separam. **Uma versão só é
  adotada depois do teste e da rodada oficial** (a V12 caiu na oficial).
- **Calibrar por medidas é barato e acerta o sinal**, mas o realismo das medidas não é a meta: a V5 piorou o C2ST (0,63 → 0,78) e melhorou a
  rede (corte nítido).

## 7. O que falta e próximos passos

1. **Uma versão boa para todas as redes.** Na rodada padrão (seção 5b), o Marlim 110 + Wu 220 da V15 já põe as quatro redes acima do
   `dataset_wu` (a `dbrnet_v2` em 0,243, acima da V14); falta confirmar com sementes antes de adotar. Antes dela, a V14 era a melhor para a
   `dbrnet_v2` (0,223) e a V15 para as outras. Caminhos, do mais barato ao mais caro:
   - a V15 com a proporção das regiões da V14 (mais raso, menos pacote brilhante), ou com o pacote brilhante em 20–30 tiles;
   - o mix dos três (onde a `dbrnet_v2` deu 0,233 na V15) em 3 sementes, nas cinco redes;
   - a V15 com 3× menos falhas na região brilhante (o dobro de falhas pode ensinar a marcar demais).
   Testar sempre pela seção TREINO DE TESTE do `Analysis.ipynb` (3 sementes, sem gravar predição) e só então fazer a rodada oficial.
2. **O pacote brilhante.** A cobertura lá segue abaixo da rede só no Wu. A V15 sobe a da `dbrnet_v2` no teste (até 0,35 / 0,32), mas não
   de forma estável. Hipótese aberta: as falhas reais de lá aparecem como eventos lineares íngremes (reflexão no plano de falha, difração),
   não só como degrau do refletor.
3. **A rodada padronizada** (seção 2): 8 de 24 prontos (seção 5b). Quando ela acabar: os modelos novos nos blocos (`rodar_blocos.py`, GPU, só com
   o `Task` parado), as métricas, o `REPORT.html` e o `validation.py --add`. Os 152–157 do arquivo (V15 só Marlim e 74 + Wu + Marlim) seguem no `Validation` até os
   substitutos deles (o de 1000 e o `dataset_marlim_74`) entrarem; aí saem com `--drop`.
4. **Levar o método ao F3** (`Synthetic/SyntheticMarlim/README.md`, seção 6): trocar a fonte dos tiles reais no perfil (`Profile.BLOCKS` já tem o
   F3), recalibrar e repetir as regras de ouro: proporção de ~40% de Wu, nada de falha onde o bloco não tem, só falhas "tipo Wu" no regime
   que o Wu já ensina.
5. **Commitar** (só a pedido do usuário). Ficaram de fora do git: `Synthetic/SyntheticMarlim/files/` (gitignored), datasets e pesos.
6. **Pendências de limpeza:**
   - Os modelos 102–130 (V7 e V12) estão no arquivo (`Documents/Backups/MarlimSynthetic`) sem `predicted.npy` e fora do `Validation`.
   - Os 131–140 (V14) também estão no arquivo e fora do `Validation` (a regra é trocar pelo da versão atual).
   - Para voltar algum: `validation.py --add model_N` (se tiver predição) ou `aux/rodar_blocos.py --models model_N` antes (GPU).
   - O `Validation/REPORT.html` mostra menos modelos nas seções antigas (as redes não-v2 foram apagadas); os textos dessas seções podem citar modelos
     que não existem mais.

## 8. O que levar em conta (regras do usuário e armadilhas)

- **Commit só a pedido.** Há ~600 arquivos modificados ou novos no `git status`; nada desta tarefa foi commitado.
- **`Validation/index.html`**: nunca tirar modelo, rede ou dataset por conta própria; "mais leve" não autoriza (em 09/12 tirei 89 modelos e o
  usuário mandou restaurar tudo). **Sempre que o `dataset_marlim` mudar, trocar no `index.html` os modelos dele pelos da versão nova** (no
  `dataset_marlim`, no `dataset_wu_marlim` e no `dataset_74_wu_marlim`, com `dbrnet_v2`, UNet do Wu e `resaceunet_grva_v2`). O atalho
  "MELHOR ATÉ AGORA" (primeiro do `PRESETS` do `Documents/Reference/aux/validation.py`) mostra o melhor de cada dataset contra a mesma rede
  no `dataset_wu`. `validation.py --add a,b` acrescenta; `--drop a,b` tira; `--drop nada` só reescreve o índice. A tela abre na inline 20, crossline 20 e
  tempo 430 no F3 e no F3 (`START` no `validation.py`; no F3, que começa em z 334, o tempo vira o índice 96); nos patches do Marlim,
  inline e crossline no meio e o tempo no fim (z 1600), para mostrar o bloco inteiro (pedido de 10/12). Cada cartão mostra, em letra
  pequena, os dados do modelo selecionado (`dados`, do `getData` do `validation.py`): o total por fonte e quantos de cada foram para o
  treino, pela coluna `split` da cópia do `DataBase.csv` na pasta do modelo; sem a cópia (tiles regerados), o `HISTORY` (composição e treino por fonte). Os cartões
  ficam recolhidos num resumo e abrem os filtros e os dados de treino com o mouse em cima; o olho de cada cartão o reduz a uma pílula (o S faz os dois; o botão
  "seleção" do topo saiu). Pedido de 10/12, para não tampar a cena.
- **Apagado a pedido em 09/12**: do `Model/Backup`, todos os modelos das redes não-v2 (`dbrnet` 3, 4, 9, 13, 21, 68, 76; `dbrnet_notnorm` 66;
  `resaceunet_grva` 7, 8, 11, 15, 23, 69, 70; `resaceunet_grva_2` 18, 19, 22; `_notnorm` 96; `_batchnorm` 97) e os do `dataset_regions`
  (32, 63, 74, 93); do `Dataset/`, o `dataset_marlim_wu` (mix antigo) e o `dataset_syntest` (área do L-SHADE). Os `predicted.npy` dos modelos
  102–130 (V7 e V12) foram apagados para liberar disco: eles não estão no `Validation` e refazer exige GPU (`aux/rodar_blocos.py`).
- **Nomes**: o mix de 40% chama-se `dataset_wu_marlim` (era `dataset_marlim330_wu`; os `info.json` dos modelos 115–126 e 131–136 foram
  trocados para o nome novo). O `dataset_marlim` tem sempre **330 tiles** para o mix ter 40% de Wu. Modelos por versão: 102–120 = V7,
  121–130 = V12, 131–140 = V14, 141–157 = V15 (os geradores de relatório marcam a versão por esses intervalos: `VERSIONS` no
  `aux/report_novas.py` e no `Synthetic/SyntheticMarlim/Report/index.py`; uma rodada nova precisa de um intervalo novo lá).
- **GPU**: um job por vez; filas em `systemd-run --user --unit=... --collect -p OOMPolicy=continue`; análises de CPU com `-p MemoryMax=...`.
  Matar processo pelo PID ou pela unit, nunca `pkill -f`.
- **Disco**: cada modelo do `Task` grava ~5 GB de `predicted.npy` nos três blocos (Marlim 3,6, F3 1,1, F3 0,1); os testes do
  `files/runs` não gravam predição. `BLOCOS='--blocks marlim f3' bash rodada2.sh ...` pula o F3.
- **Divisão por trial (10/12)**: a divisão treino/validação/teste passou a ser sorteada com `random_state = 42 + trial` (antes, 42
  fixo); desde a reestruturação de 10/12 ela sai do `Model/1 - Format` na coluna `split` do `DataBase.csv`, que vai junto para a pasta do modelo. O trial 0 não muda. Todos os
  modelos até o 157 e os testes até o `files/runs/model_64` (Zu t1 da V15) usaram a divisão 42; o Zu t2 da V15 (`model_65`) já usa a nova.
  O teste `cadeia_divisao.sh` (`dbrnet_v2` no `dataset_wu`, sementes 1 e 2, `files/runs`) mede o efeito contra os `model_57/58`.
- **Escala e eixos**: tiles `(x, z, y)`; o `Format` do `dataset_marlim` usa o corte do bloco (0, 1) com rótulo `percentile`.
- **O `dataset_74` é intocável** (só ler) e o usuário o considera ruim; o `dbrnet` original (`Unet3D_V2.py`) não se toca.

## 9. Comandos

O sintético inteiro (perfil, calibração, realismo, dataset, figuras e o `README.html`) roda pelo `Synthetic/SyntheticMarlim/Analysis.ipynb`,
de cima para baixo, com os nomes na célula de configuração (`DATASET`, `REGIONS`, `CALIBRATION`, `PARAMS`, `GENERATE`, `REDO`, `TEST`...);
o que já tem resultado em `files/` é lido de lá. O resto:

```bash
conda activate torch-gpu
cd Task && python index.py                                        # a rodada padronizada (task.json)
cd ../Documents/Reference/aux
BLOCOS='--blocks marlim f3' bash rodada2.sh <nome> 0           # rodada oficial pelo Task, lendo tasks/<nome>.json (formato do Task/task.json)
python validation.py --add model_N,...                             # põe modelos no Validation
python readme_task.py                                              # refaz Validation/REPORT.html
```
