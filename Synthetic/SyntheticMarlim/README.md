# SyntheticMarlim (o antigo MarlimSynthetic)

Gera um dataset sintético dedicado ao Marlim (`Dataset/dataset_marlim`): tiles com o mesmo perfil dos tiles reais do bloco, em todas as
profundidades, e falhas com a geometria das falhas do bloco. O objetivo é que qualquer rede treinada nele (dbrnet_v2, UNet do Wu, Plus,
ResACEUnet do Zu, grva_v2) ache mais falhas do especialista no Marlim do que a mesma rede treinada no `dataset_wu`, o melhor dataset até hoje.
O método é o mesmo para outro bloco (F3, Iracema): troca a fonte dos tiles reais e recalibra.

Tudo roda pelo `Analysis.ipynb` desta pasta (perfil, calibração, realismo, dataset, figuras e o `README.html` didático), com os nomes em
variáveis na célula de configuração; o `run.py` de linha de comando saiu em 10/12. Os números de modelo abaixo são os da época: em 10/12 o
`Model/Backup` foi renumerado de 1 a 29 (o `model_54` virou o `model_16`, os 141, 144, 147 e 151 viraram os 26–29; veja o `RESULTS.md`).

Tudo mora nesta pasta; fora dela só o dataset final (`Dataset/dataset_marlim`, com `synthetic.json`, `Format.ipynb` e README) e os
modelos finais (`Model/Backup`, pelo `Task`). O gerador original (`Synthetic/SyntheticWU/Generator`) não muda: o daqui é uma subclasse.

## 1. O que o Marlim tem e os dados de treino não têm (medido em 03/12)

Perfil de 3 264 tiles de 128³ dos quatro patches (grade de passo 64, `Profile/index.py`) contra os 220 do `dataset_wu`, na escala que a rede
recebe ([0, 1]):

| medida (p10–p90) | Marlim | dataset_wu |
|---|---|---|
| desvio do tile | 0,017–0,25 | 0,18–0,20 |
| período RMS no z (amostras) | 7–26 | 8–10 |
| continuidade lateral (correlação entre traços vizinhos) | 0,975–0,996 | 0,89–0,97 |
| aspereza lateral (ruído) | 0,002–0,028 | 0,027–0,17 |
| curtose da amplitude | 2,6–8,4 | 2,9–3,7 |
| energia da base ÷ energia do topo do tile | 0,2–4 | 0,7–1,8 |
| tiles com mais da metade em água | 12% | 0% |

Por profundidade (mediana dos tiles; a água vale 0,5026 cravado):

| faixa de z | desvio | período | mergulho dos refletores | plano (1) ou caótico (0) |
|---|---|---|---|---|
| 0–450 (fundo do mar, camadas finas) | 0,16 | 7 | 8° | 0,97 |
| 450–650 | 0,14 | 10 | 9° | 0,95 |
| 650–850 (caótico, clinoformas) | 0,10 | 17 | 21° | 0,87 |
| 850–1150 (pacote brilhante, saturado) | 0,21 | 19–21 | 19° | 0,85–0,89 |
| 1150–1601 (fundo fraco, arcos de migração) | 0,023 | 24 | 31° | 0,69 |

Onde as redes atuais perdem o traço do especialista (clDice no orçamento igual; cobertura = fração do traço achada):

- **fundo (z > 1150): 15% do traço do especialista e cobertura de 3–12% em todas as redes**, inclusive o Plus publicado. Ali o desvio é 1/8 do
  que a rede viu no treino e o período é 2,7 vezes maior.
- zona média e pacote brilhante (450–1150): cobertura de 0,33–0,47; a rede marca pedaços curtos e quase verticais, e o especialista traça
  falhas longas.
- o acerto (fração do que a rede marca que cai no traço) fica em ~0,15 em toda parte, em parte porque a anotação é parcial.

Geometria das falhas:

- **especialista** (inline anotada): mergulho aparente mediano de 65° na zona média e de 74° no pacote brilhante e no fundo (em amostras);
  traços de 190 a 600 amostras de altura (mediana 293), isto é, atravessam o tile de 128 de ponta a ponta; 0,3–0,55 falha anotada por
  128 traços em cada linha de z (a anotação é parcial).
- **detectores** (Plus publicado, dbrnet_v2, fseg-70 em 3D): mergulho de 64–77°; ~50% das falhas cortam a inline no mergulho
  verdadeiro (normal ao longo do xline) e o resto fica a ±45°. O gerador atual sorteia o azimute em 360° e põe 5–9 falhas por tile.

O `dataset_regions`, que piorou todas as redes, não era uma calibração no Marlim: tinha wavelet de período 4–6, cinco falhas por tile e
rejeito fixo de 26–28.

## 2. O método

```text
1. Perfil      tiles reais do bloco ─┐
               tiles sintéticos   ───┴─> mesmas 12 medidas por tile (Profile/index.py)
2. Gerador     cada tile é uma janela numa coluna do Marlim: a profundidade do centro é sorteada e as curvas do perfil
               (período, amplitude, ruído, caos, falhas) valem em cada z da janela (Generator/index.py)
3. Calibração  sem treino: distância entre as nuvens de perfis, faixa a faixa de profundidade, mais a resposta de um detector fixo
               nos dois lados; L-SHADE do Synthetic/SyntheticWU/Nature nos nós das curvas (Calibration/index.py)
4. Dataset     Dataset/dataset_marlim: synthetic.json + tiles + Format (percentil, que na escala do Marlim fica quase identidade)
5. Validação   treino com a receita do model_1 no mesmo número de passos, régua do REPORT (clDice nos 4 patches + F3),
               cobertura por faixa de profundidade e ruído; depois 4 redes × 3 sementes pelo Task
6. Iteração    se não passar, o erro por faixa e por tipo diz que mecanismo do gerador mudar; volta ao 3
```

### Por que assim

- **O perfil é medido, não chutado.** As curvas por profundidade saem dos tiles reais. A calibração casa a distribuição inteira (não só a
  média), e com folga: o `dataset_regions` mostrou que faixa estreita derruba as redes, então cada parâmetro sorteia em volta do Marlim, e não
  num ponto.
- **A janela numa coluna do Marlim.** Um tile real de 128 em z passa de um regime a outro (o caótico em cima do brilhante, o brilhante em
  cima do fundo fraco). Tile a tile, com regimes separados, essa passagem some. Com as curvas avaliadas em cada z da janela, ela vem junto.
- **A calibração não treina rede.** Cada candidato custa ~40 s (48 tiles no modo `fast` + perfil) contra ~20 min de treino. O ruído do
  treino no Marlim é do tamanho do efeito procurado: a simulação de 01/12 mostrou que a busca por treino quase não sai do lugar. Assim a busca
  avalia ~1 000 candidatos numa noite, e o treino fica só para validar.
- **A anotação do especialista não entra na calibração.** Ela só dá a geometria das falhas (mergulho, altura) e depois serve de régua. As
  medidas do sinal vêm dos tiles sem rótulo, então o ajuste não aprende a régua.
- **As falhas usam a rede boa nos dois lados.** O detector fixo (a `unet_wu_z` do model_1 e a `dbrnet_v2` do model_54) roda nos tiles reais
  e nos sintéticos, e a resposta dele mede se as falhas sintéticas parecem com as do Marlim sem o viés de comparar rótulo com predição. Ele
  ficou como **diagnóstico**. Como alvo da calibração do rejeito (testado em 04/12), levou a uma solução degenerada: o rejeito foi ao mínimo
  e a quantidade ao máximo, e a resposta não caiu. O excesso de resposta no sintético vem do que o detector confunde com falha (o suspeito
  são os arcos de migração, planos retos no gerador e sorrisos curvos no Marlim), não da visibilidade das falhas.
- **Rótulo em toda falha visível, nenhuma falha sem rótulo.** Falha sem rótulo ensinou a rede a calar (campanha de 10–11/2026); o rótulo só
  falta onde o rejeito é pequeno demais para se ver no período local.

### Critério de sucesso (fixado antes do primeiro treino)

- **Marlim** (média dos 4 patches): o `dataset_marlim` acima do `dataset_wu` em toda rede testada, com ganho médio de pelo menos 0,02 e
  maior que 2σ das sementes. Hoje o melhor é 0,206 (dbrnet_v2, 3 sementes); 1200/1300 e 1400/2600 aparecem separados.
- **Fundo (z > 1150):** cobertura acima de 0,20 (hoje 0,03–0,12).
- **Ruído:** marcação em refletor e em zona calma não pior que a da mesma rede no `dataset_wu`.
- **F3:** só reportado (o dataset é do Marlim), com alerta se cair mais de 0,10.

### Regra do V1 (fixada antes do treino)

O V1 é um dataset de 1 000 tiles com a `unet_wu_z` e a `dbrnet_v2` na semente 0. Ele passa para o V2 (5 redes × 3 sementes pelo `Task`)
se as duas redes superarem a mesma rede no `dataset_wu` por pelo menos 0,02 no Marlim (média dos 4 patches). As réguas são a model_1
(0,167) para a `unet_wu_z` e a média da model_54/57/58 (0,206) para a `dbrnet_v2`. Se não passar, o diagnóstico usa a cobertura e o acerto
por faixa e as figuras; o gerador muda e o ciclo se repete.

### Rodada final (pedido do usuário, 04/12)

Com o `dataset_marlim` fechado, a `dbrnet_v2` e a `unet_wu_z` treinam pelo `Task` (para o `Model/Backup`, com blocos e métricas) em três
conjuntos: o `dataset_marlim` sozinho, o mix com o Wu (`dataset_marlim` + `dataset_wu`) e os três juntos (`dataset_74` + `dataset_wu` +
`dataset_marlim`). Os mixes são pastas só com o `DataBase.csv` apontando para os tiles das fontes, como o `dataset_74_wu`. As outras redes
(Plus, Zu, `resaceunet_grva_v2`) entram no `dataset_marlim` para provar que o ganho não depende da rede.

### O que pode dar errado

- Perfil igual não garante falha igual: as 12 medidas são do sinal. A população de falhas vem do especialista (parcial) e do detector
  (enviesado), por isso a validação é por treino.
- São 4 patches, e a mesma régua serve para escolher e para medir. Mitigação: a calibração não vê a régua, e a escolha entre versões do
  dataset usa a média dos 4 patches com 1200/1300 contra 1400/2600 lado a lado.
- O fundo fraco pode virar ruído marcado. Mitigação: as medidas de silêncio e de refletor da fila (`silencio.py`, `orientacao.py`).

## 3. Estrutura

```text
Synthetic/SyntheticMarlim/
├── Profile/index.py       TileProfile (as 12 medidas), BlockTiles (os tiles reais de um bloco em cache: marlim, f3) e DatasetTiles, profileTiles (paralelo na CPU)
├── Generator/index.py     MarlimGenerator: subclasse do SyntheticGenerator; cada tile é uma janela numa coluna do Marlim, com 14 nós por curva
├── Calibration/index.py   Targets (as curvas do Marlim por profundidade), Calibration (casamento de medidas) e twoSample (o C2ST)
├── Detector/index.py      a resposta de uma rede pronta por tile, no Marlim (do predicted.npy) e no sintético
├── Train/index.py         treino pelo Model/1 - Format e pelo Model/2 - Model em cópias que gravam em files/runs, e a nota (BlockScore + cobertura por faixa)
├── Figures/index.py       caixas por faixa (Marlim × sintético × dataset_wu), tiles lado a lado, a comparação Marlim | sintético | Wu em
│                          cinco profundidades (comparison), um tile etapa por etapa (process, e em 3D: process3d), os 14 nós no Marlim (knots) e
│                          o erro de cada rodada da calibração (calibrationHistory), todas no README.html
├── Report/                o README.html desta pasta (template.html + index.py), montado pela seção RELATÓRIO do Analysis.ipynb
├── Analysis.ipynb         todas as etapas, de cima para baixo: perfil, calibração, realismo, dataset, figuras, relatório e o treino de teste
├── README.md
└── files/                 tudo o que as etapas gravam (fora do git): profile/, calibration/, figures/, runs/
```

### O gerador por profundidade

| curva (14 nós, um a cada 100 amostras) | o que faz | a medida que a calibra |
|---|---|---|
| `ampCurve` | desvio dos refletores na escala [0, 1], antes da dobra (o brilho acompanha a camada e a falha) | desvio do tile |
| `periodCurve` | período do Ricker não estacionário (cada amostra usa o da sua profundidade) | período RMS |
| `noiseCurve` | ruído aleatório em fração do desvio local | aspereza lateral |
| `arcCurve` | arcos de migração (a hachura do gerador original) em fração do desvio local | plano ou caótico |
| `foldCurve` | intensidade da dobra em cada profundidade | mergulho dos refletores |
| `tailCurve` | graus de liberdade da t de Student dos coeficientes (refletor raro e forte) | curtose |
| `faultCurve` | multiplicador da quantidade de falhas | falhas que cruzam a inline por 128 traços |

Testados e desligados (04/12), porque a medida piorou:
- as terminações de refletor (lentes), com 5–30% de corte por profundidade: C2ST 0,738 contra 0,687 sem elas, e 0,903 na zona caótica;
- o campo de ganho suave, que era para dar o contraste vertical forte dentro do tile: para chegar ao espalhamento da energia base/topo do
  Marlim ele dispara (0,3 → 0,93 em 4 rodadas) e o erro de "plano" dobra. Esse contraste vem das fronteiras secas entre regimes (topo e
  base do pacote brilhante), não de um ganho aleatório; fica como erro relatado.

Fixos, medidos no Marlim: o fundo do mar em z 170–420 (um pico de refletividade, que satura como no bloco), o mergulho das falhas por
profundidade (55–86°), o azimute (75% cortando a inline perto do mergulho verdadeiro), o rejeito em períodos do tile (0,25–1,5), o rótulo
onde o rejeito passa de 0,15 período, e o alcance do rejeito de 60–250 amostras (as falhas atravessam o tile).

## 4. Provas antes do treino (calibração da CPU, 04/12)

**Realismo (C2ST, 12 tiles por faixa com sementes que a calibração não viu; com mais tiles o teste tem mais poder e a AUC sobe para as mesmas
distribuições, então só se comparam números com o mesmo número de tiles):** a AUC de um classificador que tenta separar tiles do Marlim de
tiles sintéticos pelas 12 medidas e pela profundidade (0,5 é indistinguível).

| | geral | 0–450 | 450–650 | 650–850 | 850–1000 | 1000–1150 | 1150–1601 |
|---|---|---|---|---|---|---|---|
| `dataset_wu` | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| sintético, 1ª calibração | 0,69 | 0,48 | 0,72 | 0,74 | 0,72 | 0,78 | 0,58 |
| sintético, com lentes e campo de ganho (descartada) | 0,74 | 0,63 | 0,73 | 0,90 | 0,80 | 0,77 | 0,51 |
| **sintético, configuração final (arcos ≤ 1×, rejeito pelo detector)** | **0,63** | 0,38 | 0,51 | 0,50 | 0,76 | 0,90 | 0,61 |
| Marlim × Marlim (metades) | 0,47 | | | | | | |

**Resposta do detector** (fração do tile marcada no 0,5, mediana por faixa; a mesma rede no Marlim e no sintético):

| faixa | UNet do Wu: Marlim | sintético | dbrnet_v2: Marlim | sintético |
|---|---|---|---|---|
| 0–450 | 0,001 | 0,001 | 0,003 | 0,001 |
| 450–650 | 0,033 | 0,024 | 0,019 | 0,020 |
| 650–850 | 0,073 | 0,062 | 0,035 | 0,037 |
| 850–1000 | 0,087 | 0,089 | 0,032 | 0,023 |
| 1000–1150 | 0,064 | 0,147 | 0,019 | 0,077 |
| 1150–1601 | 0,012 | 0,021 | 0,001 | 0,008 |

**Fidelidade:** a `dbrnet_v2` do `dataset_wu` (model_54) nos tiles sintéticos rotulados tem o mesmo perfil de dificuldade que no Marlim. É
quase cega no fundo e acha a metade na zona média, então o sintético tem exatamente o que falta a ela.

| faixa | cobertura no sintético | cobertura no Marlim |
|---|---|---|
| 0–450 | 0,85 | 0,68 |
| 450–650 | 0,84 | 0,47 |
| 650–850 | 0,51 | 0,38 |
| 850–1000 | 0,59 | 0,36 |
| 1000–1150 | 0,57 | 0,42 |
| 1150–1601 | 0,16 | 0,05 |

**De onde vem o excesso de resposta no fundo** (UNet do Wu, mediana da fração marcada nos mesmos 12 tiles):

| faixa | com falhas | sem falhas | sem falhas nem arcos | Marlim |
|---|---|---|---|---|
| 1000–1150 | 0,134 | 0,082 | 0,003 | 0,064 |
| 1150–1601 | 0,095 | 0,089 | 0,010 | 0,012 |

Os arcos de migração do gerador (dois trens de planos retos que se cruzam, a hachura do gerador original) parecem falha para o detector; os do
Marlim, não tanto. Sem rótulo, eles ensinam a rede a rejeitá-los, mas são uma diferença de fidelidade. A troca candidata é por sorrisos de
migração (arcos curvos de concavidade para cima, a resposta ao impulso da migração), se o V1 marcar arcos no fundo do Marlim.

O ponto fraco que sobra é a faixa 1000–1150 (a base do pacote brilhante): clara e saturada demais, e o detector marca 2,3× mais que no
Marlim. A calibração da GPU (32 tiles por faixa) parte daqui.

## 5. Validação por treino

### V1 (04/12): 1 000 tiles, `unet_wu_z` na semente 0 — não passa

| | Marlim | F3 | cob 0–450 | 450–650 | 650–850 | 850–1000 | 1000–1150 | 1150–1601 |
|---|---|---|---|---|---|---|---|---|
| `dataset_marlim` V1 | 0,171 | 0,599 | **0,59** | **0,55** | 0,35 | 0,26 | 0,17 | 0,03 |
| `dataset_wu` (3 sementes) | 0,168 | 0,695 | 0,48 | 0,41 | 0,36 | 0,40 | 0,36 | 0,08 |

- No raso o ganho é grande: +0,11 e +0,14 de cobertura.
- No pacote brilhante e no fundo a cobertura cai. É exatamente onde os arcos sintéticos são fortes, e o diagnóstico do detector mostrou que
  eles parecem falha. Sem rótulo, eles ensinam a rede a rejeitar o que parece falha.
- A média do Marlim empata (+0,003) e o F3 cai 0,10.
- A `dbrnet_v2` do V1 foi interrompida (o dado tinha esse defeito). O teste da hipótese é o mesmo dataset sem os arcos.

**Teste sem arcos: a hipótese caiu.** Marlim 0,120 (pior), F3 0,570, e a cobertura de 650–850 caiu de 0,35 para 0,27. Os arcos servem de
exemplo negativo útil na zona média e só atrapalham no fundo (sem eles o fundo volta a 0,08). O pacote brilhante fica fraco com ou sem eles.

**Hipótese seguinte: a densidade de falhas.** O V1 casou a densidade com a do Marlim (~1 falha por 128 traços). O `dataset_wu`, que vai
melhor no pacote brilhante, tem 5–9 falhas por tile, cerca de 3× mais. Com poucos positivos a rede aprende menos a falha difícil (a campanha de
10–11/2026 viu a rede calar com poucas falhas). O "perfil igual" vale para o sinal; para as falhas, o treino pode pedir mais exemplos do que o
bloco tem. Teste: V2a (V1 com 2,5× mais falhas, arcos antigos) e V2b (o mesmo com os arcos irregulares novos).

| `unet_wu_z` t0 | Marlim | F3 | 0–450 | 450–650 | 650–850 | 850–1000 | 1000–1150 | 1150–1601 |
|---|---|---|---|---|---|---|---|---|
| V1 | 0,171 | 0,599 | 0,59 | 0,55 | 0,35 | 0,26 | 0,17 | 0,03 |
| V1 sem arcos | 0,120 | 0,570 | 0,59 | 0,47 | 0,27 | 0,19 | 0,17 | 0,08 |
| V2a: 2,5× falhas | 0,173 | 0,588 | 0,58 | 0,55 | **0,42** | 0,25 | 0,17 | 0,03 |
| V2b: 2,5× falhas, arcos novos | 0,170 | 0,599 | 0,55 | 0,52 | **0,42** | 0,30 | 0,15 | 0,05 |
| `dataset_wu` (3 sementes) | 0,168 | 0,695 | 0,48 | 0,41 | 0,36 | **0,40** | **0,36** | **0,08** |

- **A densidade ajuda a zona média:** 650–850 passa de 0,35 para 0,42, acima do `dataset_wu`.
- **O pacote brilhante (850–1150) segue fraco.** De perto (tiles lado a lado), o pacote brilhante sintético sai apagado em boa parte dos tiles,
  enquanto no Marlim ele é sempre forte e saturado. O espalhamento do desvio foi casado por um ganho aleatório global (σ 0,53 em log), puxado
  pelo fundo, e o deslocamento de ±80 jogava tiles do pacote na curva do fundo. A rede quase não vê falha em refletor forte, o caso típico do
  Marlim.
- **V3:** ganho aleatório por profundidade (14 nós, calibrado faixa a faixa), deslocamento de ±50, densidade 2,5× a do Marlim e os arcos novos.
  Deu Marlim 0,160: o pacote brilhante sintético ficou forte como o real, mas a cobertura dele não subiu (0,26/0,17).

**O ladrão do orçamento: falha demais no raso.** Em todas as versões a rede marca muito em z 400–650, onde o especialista quase não tem falha,
e com orçamento igual cada marca ali sai do pacote brilhante e do fundo. A causa estava na calibração: a densidade da faixa rasa era medida
com a água junto, então saía baixa, e a curva de falhas subia ao teto. Na rocha da faixa rasa o sintético tinha 2,1–2,9 falhas por 128
traços, contra 0,25 no Marlim (especialista 0,20; detectores 0,21–0,33), cerca de 10× mais. Desde a V4 a densidade é contada só na rocha,
nos dois lados.

**V4** (densidade só na rocha; o raso fixo em ~0,6 falha por 128 traços, 2,5× o Marlim): Marlim 0,166, F3 0,570. A rede continua marcando o
raso (cobertura 0,58) e o pacote brilhante não volta (0,28/0,17): o raso cheio de falhas não era o ladrão.

**A assinatura que resiste a tudo.** Em cinco versões o raso e a zona média sobem e o pacote brilhante e o fundo descem, com arcos ou sem,
com 1× ou 2,5× falhas, com ganho global ou por profundidade. O que nenhuma versão mudou foi o **borrão lateral**: a calibração casou a
continuidade alta do Marlim borrando a imagem (σ 1–4), e o borrão também amacia o corte da falha. A rede do `dataset_wu` (sem borrão) aprende
que falha é corte lateral nítido, e é isso que o pacote brilhante real mostra: refletor grosso cortado seco. **V5:** a V4 com o borrão fixo em
0,3–1,0, deixando a continuidade para o ruído.

**V5 passa a régua na `unet_wu_z`: Marlim 0,189 contra 0,168** (+0,021; 1200 0,187, 1300 0,143, 1400 0,138, 2600 0,289 contra 0,169, 0,142,
0,128, 0,229). O ganho vem da precisão, e não da cobertura: o acerto sobe em toda faixa (raso 0,15 → 0,31, zona média 0,13 → 0,18), porque a
falha de corte nítido ensina a rede a marcar fino e no lugar. O realismo piorou (C2ST 0,833), já que sem borrão a continuidade não casa.
Próximo: a `dbrnet_v2` na V5 (o ganho independe da rede?).

**V6 descartada sem treino.** Borrar só os arcos e o ruído deixaria o corte nítido e casaria a continuidade? Não: com os mesmos parâmetros, o tile
do pacote brilhante fica **mais** áspero (0,0385) que na V5 (0,0158), contra ~0,003 no Marlim. A aspereza vem do próprio sinal: 2,5× falhas de corte
nítido, com o plano rugoso, dominam a segunda diferença lateral. A continuidade do Marlim e falhas nítidas e densas não cabem juntas no gerador,
e o treino já disse o que pesa mais para a rede: o corte nítido. O realismo das medidas fica como diagnóstico, não como meta.

**A V5 não serve à `dbrnet_v2`:** Marlim 0,143, contra 0,207 no `dataset_wu` (F3 0,628). As duas redes têm o mesmo buraco no pacote
brilhante (cobertura 0,13–0,21 contra ~0,40), que concentra 27% do traço do especialista. Na UNet a precisão maior compensava, na `dbrnet_v2` não.

**Hipótese da V7: rejeito pequeno demais para o período.** O rejeito sorteado era de 0,25–1,5 período, com rótulo a partir de 0,15 período. Num
refletor grosso do pacote brilhante (período ~20) um rejeito de 3–5 amostras quase não se vê e ganha rótulo, e a rede aprende a disparar em
descontinuidade ambígua. No dado do Wu o rejeito é de 15–32 amostras para um período de 8–12 (1,5–3,5 períodos), e o especialista anota as
falhas principais, de rejeito claro. A V7 é a V5 com rejeito de 0,6–2,5 períodos e rótulo só a partir de 0,3, nas duas redes.

**V7, UNet do Wu:** Marlim 0,168, fundo 0,107 (o melhor), pacote brilhante 0,23/0,15. O rejeito maior não resolve.

**A rede é cega no pacote brilhante, não perde a disputa do orçamento.** p90 da probabilidade a até 3 amostras do traço do especialista
(patches 1200 e 2600):

| faixa | rede do `dataset_wu` | rede da V5 |
|---|---|---|
| 850–1000 | 0,93 | 0,54 |
| 1000–1150 | 0,91 | 0,22 |
| 1150–1601 | 0,04 | 0,18 |

A rede do `dataset_wu` vê essas falhas com mais de 0,9. Ela treinou com tiles de desvio ~0,19 (o do pacote brilhante real é 0,21) e falhas nítidas
de rejeito grande. Mecanismo provável do lado sintético: o pacote brilhante nasce de refletores densos (um a cada 1–4 amostras) convoluídos com
período 20, uma textura ondulada. No Marlim são poucos refletores muito fortes e grossos.

Testado e descartado: a rede da V5 acha as falhas sintéticas do pacote brilhante com refletores densos (cobertura 0,96) e esparsos (0,83), então a
esparsidade não separa o sintético do real.

**V7, `dbrnet_v2`:** Marlim 0,203, empate com o `dataset_wu` (0,198–0,216 nas três sementes); pacote brilhante 0,26/0,19.

**Hipótese da V8: os arcos sem rótulo cegam a rede.** Muitas falhas do especialista no pacote brilhante e no fundo coincidem com eventos lineares
íngremes (reflexão do plano de falha, difração), e não só com o degrau do refletor. A rede do `dataset_wu` dispara nesses eventos (o detector marca até
os arcos sintéticos); a nossa treinou com arcos sem rótulo e aprendeu a ignorá-los. O teste sem arcos da V1 não decide, porque a V1 tinha o
borrão forte. A V8 é a V5, com corte nítido e sem arcos.

**V8, UNet do Wu: Marlim 0,195, o melhor até aqui** (+0,027; 1200 0,197, 1300 0,164, 1400 0,147, 2600 0,273, os quatro acima da base). Sem arcos
o raso e a zona média sobem (0,63/0,58/0,42), mas o pacote brilhante fica igual (0,22/0,15): os arcos não eram a causa dele. O fundo cai para 0,01.

**O que sobra.** Em oito versões, nenhuma rede treinada só no sintético do Marlim vê as falhas do pacote brilhante real como a rede do
`dataset_wu` vê. A combinação natural é o mix com o Wu (o pedido da rodada final): o `dataset_wu` dá o pacote brilhante, e o sintético do
Marlim dá a precisão no raso e na zona média. Piloto: `dataset_marlim_wu` (a V8 mais os 220 do Wu) com as duas redes.

**V8, `dbrnet_v2`: 0,143**, o mesmo da V5. As duas redes pedem coisas diferentes:

| versão | rejeito / rótulo | arcos | UNet do Wu | `dbrnet_v2` |
|---|---|---|---|---|
| V5 | 0,25–1,5 / 0,15 período | sim | **0,189** | 0,143 |
| V7 | 0,6–2,5 / 0,3 período | sim | 0,168 | **0,203** |
| V8 | 0,25–1,5 / 0,15 período | não | **0,195** | 0,143 |
| `dataset_wu` | | | 0,168 | 0,207 |

Rejeito pequeno com rótulo sutil derruba a `dbrnet_v2` e ajuda a UNet; tirar os arcos ajuda a UNet. **V9** = rejeito grande e rótulo só visível
(da V7) e sem arcos (da V8), nas duas redes. O piloto do mix ficou para depois da escolha do `dataset_marlim`.

**V9:** UNet 0,147, `dbrnet_v2` 0,191. O quadro fechado (Marlim, semente 0):

| | UNet do Wu | `dbrnet_v2` | soma |
|---|---|---|---|
| V5: rejeito pequeno, com arcos | 0,189 | 0,143 | 0,332 |
| V7: rejeito grande, com arcos | 0,168 | **0,203** | **0,371** |
| V8: rejeito pequeno, sem arcos | **0,195** | 0,143 | 0,338 |
| V9: rejeito grande, sem arcos | 0,147 | 0,191 | 0,338 |
| `dataset_wu` (3 sementes) | 0,168 | 0,207 | 0,375 |

- Cada rede tem a sua melhor versão. A `dbrnet_v2` lê o volume também com metade das amostras no z, e um rejeito de 0,25 período some nessa
  resolução, mas continua rotulado. A UNet, de escala única, aproveita a falha sutil.
- Nenhuma versão do sintético sozinho passa o `dataset_wu` nas duas redes: todas são cegas no pacote brilhante real.
- Olhando as probabilidades tile a tile no pacote brilhante real, a rede da V8 não fica apagada (máximo 0,94–0,97). Ela marca outra coisa:
  eventos de 45–60°, enquanto a rede do Wu marca feições quase verticais e o especialista traça falhas de ~70–75°. O mergulho aparente dos
  rótulos sintéticos na inline tem a mesma mediana do especialista (61–76° contra 65–74°), só a cauda baixa é mais larga (10% abaixo de
  47–54°). Isso não explica tudo; o que separa as falhas reais do pacote brilhante das sintéticas segue em aberto.
- **Escolha para a rodada final: a V7**, a melhor para as duas juntas (empata com o `dataset_wu`). O mix com o Wu é a forma direta de juntar
  o que cada dado faz bem.

### Rodada final (05/12): o mix Marlim + Wu (semente 0)

Semente 0, os mesmos passos do model_1 em cada conjunto, pelo `rodada2.sh` (modelos 102–107 no `Model/Backup`). Nota no Marlim (4 patches):

| treinada em | `dbrnet_v2` Marlim | F3 | nota | UNet do Wu Marlim | F3 | nota |
|---|---|---|---|---|---|---|
| `dataset_wu` (3 sementes) | 0,206 | 0,684 | 0,445 | 0,168 | 0,695 | 0,432 |
| mix 74 + Wu | 0,203 | 0,670 | 0,437 | 0,184 | 0,647 | 0,415 |
| `dataset_marlim` sozinho | 0,174 | 0,616 | 0,395 | 0,168 | 0,579 | 0,373 |
| **Marlim + Wu** | **0,233** | 0,671 | **0,452** | **0,198** | 0,692 | **0,445** |
| 74 + Wu + Marlim | 0,225 | 0,677 | 0,451 | 0,182 | 0,668 | 0,425 |

- No Marlim + Wu a `dbrnet_v2` sobe +0,027 e a UNet +0,030 (mais de 2σ das sementes nas duas), com o F3 praticamente igual. Os 0,233 da
  `dbrnet_v2` são a maior nota no Marlim do projeto, acima do Plus publicado com TTA (0,218). Os maiores ganhos estão nos patches de prova:
  1400 0,182 contra 0,14–0,17, e 2600 0,324 contra 0,25–0,28.
- O ganho vem do raso e da zona média (cobertura de 0,38 para 0,48 na zona média da `dbrnet_v2`) e da precisão. O pacote brilhante continua
  com metade da cobertura do `dataset_wu` ou menos, mesmo com os 220 tiles do Wu, e o fundo segue quase sem cobertura.
- Uma semente só pode enganar: a `dbrnet_v2` no `dataset_marlim` sozinho deu 0,203 numa execução e 0,174 noutra. A rodada de confirmação
  (`aux/tasks/marlim_confirma.json`) treina as sementes 1 e 2 das duas redes no Marlim + Wu, mais a Zu, a `resaceunet_grva_v2` e o Plus nele.

### Confirmação (05/12): o mix leva todas as redes a ~0,20

Nota no Marlim, média ± desvio entre sementes (entre parênteses, quantas):

| rede | `dataset_wu` | Marlim + Wu | diferença |
|---|---|---|---|
| UNet do Wu | 0,168 ± 0,008 (3) | **0,202 ± 0,024 (3)** | **+0,034** |
| ResACEUnet do Zu | 0,128 ± 0,007 (3) | **0,196 (1)** | **+0,068** |
| Plus treinado | 0,203 ± 0,004 (3) | 0,207 (1) | +0,004 |
| `dbrnet_v2` | 0,206 ± 0,009 (3) | 0,199 ± 0,034 (3) | −0,007 |
| `resaceunet_grva_v2` | 0,206 ± 0,005 (3) | 0,194 (1) | −0,012 |

- O 0,233 da primeira semente da `dbrnet_v2` foi sorte (as outras deram 0,200 e 0,165). No mix ela varia quatro vezes mais que no `dataset_wu`.
- Ganham muito as redes fracas no `dataset_wu` (as três sementes da UNet do Wu ficam acima das três dela no Wu). As que já chegavam a ~0,20
  empatam ou perdem. O mix ensina o raso e a zona média; as redes fortes perdem o pacote brilhante que viam com o Wu, e o ganho no raso só
  empata essa perda.
- **V10**: o sintético só onde ele ajuda (centro dos tiles em z 64–850, 600 tiles) mais os 220 do Wu. A `dbrnet_v2` deu 0,181, 0,209 e
  0,180 (0,190 ± 0,017; F3 0,687): não melhora. A UNet do Wu deu 0,197 (F3 0,681), o mesmo do mix inteiro. Mesmo sem nenhum tile sintético no pacote brilhante, a cobertura lá cai de 0,40/0,42 para
  0,29/0,24. Dataset de experimento em `files/datasets/` (`gerar --root`, `juntar`).

### O pacote brilhante: cego, não só sem orçamento

A nota usa um limiar por seção (orçamento igual). Se a rede fica mais confiante no raso, o limiar sobe e o pacote brilhante poderia perder
só por isso. O `files/analysis/orcamento.py` separa as duas coisas na inline anotada dos 4 patches (faixas 850–1000 / 1000–1150, `dbrnet_v2`,
média das 3 sementes):

| medida | `dataset_wu` | Marlim + Wu |
|---|---|---|
| cobertura no limiar único (a nota) | 0,40 / 0,42 | 0,23 / 0,15 |
| cobertura com um limiar por faixa (o mesmo orçamento em cada faixa) | 0,31 / 0,36 | 0,23 / 0,21 |
| cobertura no limiar fixo 0,5 | 0,38 / 0,39 | 0,22 / 0,14 |
| fração do orçamento gasta na faixa | 20% / 14% | 10% / 5% |

- A perda é de sensibilidade, não de orçamento: com um limiar por faixa ou no 0,5 fixo o mix continua abaixo. Na UNet do Wu é igual
  (0,26/0,26 contra 0,21/0,20 por faixa); a Zu é a única que segura o pacote brilhante no limiar por faixa (0,28/0,27 contra 0,28/0,30).
- O mix gasta 18% do orçamento no fundo (1150–1601), onde o especialista quase não tem traço, contra 8% no `dataset_wu`.
- Hipótese: diluição. O pacote brilhante vem dos tiles do Wu, e com os mesmos passos o mix de 1 220 os mostra ~5× menos (18% dos lotes).

### A diluição: proporção e passos (06/12, `dbrnet_v2`)

| treinada em | passos | sementes | Marlim | F3 |
|---|---|---|---|---|
| `dataset_wu` | 1× | 0,206 / 0,215 / 0,198 | 0,206 | 0,683 |
| Marlim + Wu (1 220, 18% de Wu) | 1× | 0,233 / 0,200 / 0,165 | 0,199 | 0,683 |
| **330 do Marlim + 220 do Wu (40% de Wu)** | 1× | **0,220 / 0,223** | **0,222** | 0,669 |
| Marlim + Wu (1 220, 18% de Wu) | 3× | 0,241 / 0,222 / 0,143 | 0,202 | 0,672 |
| `dataset_wu` | 3× | 0,189 | 0,189 | 0,646 |

- Com os mesmos passos, 40% de Wu nos lotes leva a `dbrnet_v2` de volta ao nível do `dataset_wu` (a terceira semente, 0,190, puxa a média
  para 0,211).
- Treinar mais não resolve: no `dataset_wu` as 300 épocas pioram o Marlim (0,206 → 0,189) e o F3 (0,683 → 0,646), enquanto o val_iou
  sobe de 0,595 para 0,655 (a rede decora o sintético do Wu). No mix de 1 220, as duas primeiras sementes com 3× subiram (0,241 e 0,222) e
  a terceira caiu para 0,143.
- A UNet do Wu não ganha com 3× os passos (0,190 no mix de 1 220 com 54 épocas, contra 0,198 com 18 na mesma semente), e nos 40% de Wu
  com os mesmos passos dá 0,212 (`files/runs`). A terceira semente da `dbrnet_v2` nos 40% deu 0,190.

### Rodada oficial (06/12): `Dataset/dataset_marlim330_wu`

O mix com 40% de Wu virou dataset (`Format` com os 220 do Wu e os 330 primeiros do `dataset_marlim`) e as duas redes treinaram nele pelo
`Task` (3 sementes, 40 épocas, modelos 115–120):

| rede | `dataset_wu` | Marlim + Wu (1 220) | **Marlim 330 + Wu** | F3 (`dataset_wu` → 330 + Wu) |
|---|---|---|---|---|
| UNet do Wu | 0,168 ± 0,008 | 0,202 ± 0,024 | **0,221 ± 0,009** (0,212 / 0,230 / 0,221) | 0,695 → 0,685 |
| `dbrnet_v2` | 0,206 ± 0,009 | 0,199 ± 0,034 | 0,202 ± 0,031 (0,228 / 0,210 / 0,167) | 0,683 → 0,682 |

- A UNet do Wu sobe +0,053 com as três sementes acima de todas as do `dataset_wu` e passa a `dbrnet_v2` treinada no Wu.
- A `dbrnet_v2` empata: somando as 6 sementes nos 40% (`files/runs` e oficial), a média é 0,206, a mesma do `dataset_wu`. Em todo mix com o
  Marlim ela varia muito entre sementes, e a semente 2 é a fraca em todos (0,165, 0,190, 0,167 e 0,143 com 3× os passos).

### As sementes ruins gastam o orçamento no fundo

Por modelo (`files/analysis/orcamento.py`), os de nota baixa em cada grupo põem 30–38% do orçamento no fundo (z > 1150; 36–46% no patch 1300): a `dbrnet_v2` 109
e 117 (semente 2 nos dois mixes) e a UNet 110 (semente 1 no de 1 220). Os outros põem 3–12%, e os do `dataset_wu` 7–9%. Na inline anotada
(`files/figures/fundo_1300.png`, `files/analysis/fundo.py`), o fundo é fraco e cheio de eventos retos de ~45°, onde o especialista não traça
nada; essas execuções marcam esses eventos aos montes. O sintético tem tiles fundos, fracos e com falhas rotuladas.

- **V11** (`cadeia_v11.sh`): o V7 com o centro dos tiles em z 64–1150 (330 tiles, `files/datasets/marlim_sem_fundo`) mais os 220 do Wu.
  Piora: `dbrnet_v2` t2 0,151, t0 0,143 (no mix de 40% com o sintético inteiro, 0,190 e 0,220–0,228) e UNet t1 0,203 (0,230), e as duas
  `dbrnet_v2` passam a marcar o fundo (cobertura ~0,11 com acerto ~0,01). Os tiles fundos trazem os arcos de 30–60° sem rótulo
  (`arcCurve` 1,0 no fundo e ~0,02 no raso): são o negativo desses eventos.
- **V12** (`cadeia_v12.sh`, `cadeia_v12b.sh`): o contrário, os arcos mais fortes no fundo (`arcCurve` 1,6 de z 1150 para baixo e 1,0 em
  950–1050, `files/calibration/params_v12.json`), 330 tiles mais os 220 do Wu, mesmos passos:

| rede | semente | V7 (330 + Wu, oficial) | **V12 (330 + Wu, `files/runs`)** | `dataset_wu` |
|---|---|---|---|---|
| `dbrnet_v2` | 0 | 0,228 | **0,226** | 0,206 |
| `dbrnet_v2` | 1 | 0,210 | **0,241** | 0,215 |
| `dbrnet_v2` | 2 | 0,167 | **0,206** | 0,198 |
| `dbrnet_v2` | média | 0,202 ± 0,031 | **0,224 ± 0,018** | 0,206 ± 0,009 |
| UNet do Wu | 0 | 0,212 | 0,204 | 0,167 |
| UNet do Wu | 1 | 0,230 | 0,227 | 0,161 |

  No teste, as três sementes da `dbrnet_v2` marcaram pouco no fundo (cobertura 0,03–0,05) e a UNet ficou onde estava (0,216).

  **A rodada oficial não confirmou** (`cadeia_v12_oficial.sh`, modelos 121–130, mesmas sementes e mesmo dado, só com o Wu antes do Marlim
  nas linhas do mix, o que muda a divisão treino/validação):

| treinada em | `dbrnet_v2` V7 | `dbrnet_v2` V12 | UNet V7 | UNet V12 |
|---|---|---|---|---|
| 330 + Wu (3 sementes) | 0,202 ± 0,031 | 0,203 ± 0,033 (0,169 / 0,236 / 0,204) | **0,221 ± 0,009** | 0,207 ± 0,015 |
| só o `dataset_marlim` | **0,174** | 0,116 | 0,168 | 0,183 |
| 74 + Wu + Marlim | **0,225** | 0,205 | 0,182 | 0,211 |
| soma das seis | | | **1,172 (V7)** | 1,125 (V12) |

- O fundo não foi resolvido: a semente 0 da V12 gasta 38% do orçamento lá, e a `dbrnet_v2` só no sintético V12, 52%.
- O mesmo dado e as mesmas sementes deram 0,206 / 0,226 / 0,241 num treino e 0,169 / 0,236 / 0,204 no outro: com 3 sementes, diferenças
  de ~0,02 entre datasets são ruído.
- **O `dataset_marlim` voltou à V7** (regerado com a mesma semente; os 330 primeiros conferidos pelas estatísticas do experimento).

### V13 e o ruído (07–08/12)

- **V13** (`cadeia_v13.sh`): a V7 sem falhas no fundo (`faultCurve` 0,3 em z 1150 e 0 abaixo), com os tiles fundos e os arcos, 330 tiles e o
  Wu primeiro (a divisão dos modelos 115–120). `dbrnet_v2` 0,193 / 0,217 / 0,217 (V7 na mesma divisão: 0,228 / 0,210 / 0,167) e UNet
  0,157 / 0,238 / 0,229 (0,212 / 0,230 / 0,221). A semente fraca da `dbrnet_v2` se recupera, mas a média não sobe.
- **Repetição** (`cadeia_repeticao.sh`): o treino do `model_117` refeito dá 0,171 contra 0,167. O treino é determinístico; a variação de
  ±0,03 vem da semente e da divisão, e uma mudança pequena no dado reembaralha o resultado de cada semente. Só médias de várias sementes e
  efeitos grandes contam.
- **V14** (`cadeia_v14.sh`): sem tiles sintéticos centrados no pacote brilhante (o raso e a zona média, z 64–800, 230 tiles, e o fundo sem
  falhas, z 1200–1536, 100 tiles), mais o Wu primeiro. Na `dbrnet_v2`, o pacote brilhante cai igual com 18% ou 40% de Wu (0,22 / 0,15) e
  menos na V10, que não tinha sintético nele (0,29 / 0,24): a hipótese é que os tiles sintéticos do pacote brilhante ensinam a falha errada.

| rede | semente | `dataset_wu` | V7 (mesma divisão) | **V14** |
|---|---|---|---|---|
| `dbrnet_v2` | 0 / 1 / 2 | 0,206 / 0,215 / 0,198 | 0,228 / 0,210 / 0,167 | **0,228 / 0,228 / 0,212** |
| `dbrnet_v2` | média | 0,206 ± 0,009 | 0,202 ± 0,031 | **0,223 ± 0,009** |
| UNet do Wu | 0 / 1 / 2 | 0,167 / 0,161 / 0,177 | 0,212 / 0,230 / 0,221 | 0,209 / 0,223 / 0,221 |
| UNet do Wu | média | 0,168 ± 0,008 | 0,221 ± 0,009 | **0,218 ± 0,008** |

  - O pacote brilhante da `dbrnet_v2` sobe em todas as sementes (0,22–0,30 contra 0,22 / 0,15) e o fundo fica limpo (0,02–0,04), como o
    mecanismo previa. O F3 não cai (0,688).
  - É a primeira versão em que as duas redes passam o `dataset_wu` com variação pequena.

### Rodada oficial da V14 (08/12): adotada

`cadeia_v14_oficial.sh`: o `dataset_marlim` regerado com as duas regiões de `files/calibration/regions_v14.json` (`run.py gerar --regions`;
o raso é idêntico ao do teste, o fundo tem outra semente) e as duas redes pelo `Task` (modelos 131–140):

| treinada em | `dbrnet_v2` V7 | **`dbrnet_v2` V14** | UNet V7 | **UNet V14** |
|---|---|---|---|---|
| 330 + Wu (3 sementes) | 0,202 ± 0,031 | **0,223 ± 0,004** | 0,221 ± 0,009 | **0,235 ± 0,023** |
| só o `dataset_marlim` | 0,174 | 0,193 | 0,168 | **0,234** |
| 74 + Wu + Marlim | 0,225 | 0,218 | 0,182 | 0,218 |

- Confirma o teste: as seis sementes da `dbrnet_v2` na V14 (0,228 / 0,228 / 0,212 e 0,221 / 0,221 / 0,227) ficam acima da média do
  `dataset_wu` (0,206); a UNet do Wu sobe 0,067. O F3 fica igual (0,691 / 0,688).
- Soma das seis configurações oficiais: V14 1,321, V7 1,172, V12 1,125. **A V14 é o `dataset_marlim`.**
- O pacote brilhante continua abaixo da rede só no Wu (0,22–0,30 contra ~0,40): é o próximo alvo.

### V15 (08–10/12): falhas tipo Wu no pacote brilhante

A V14 mais uma região no pacote brilhante (centro em z 850–1150) com falhas como as do Wu: rejeito de 1,5–3,5 períodos, mergulho de
68–82°, todas cortando a inline perto do mergulho verdadeiro e o dobro de falhas (`files/calibration/params_v15_brilhante.json`).

**Teste** (`files/runs`, a V14 inteira + 60 tiles brilhantes + o Wu = 610, 36% de Wu, 3 sementes): `dbrnet_v2` 0,223 ± 0,026, UNet do Wu
0,204 ± 0,027, Plus 0,224 ± 0,006 (na V14, 0,204), `resaceunet_grva_v2` 0,250 ± 0,014. O pacote brilhante da `dbrnet_v2` sobe para até
0,35 / 0,32.

**Rodada oficial** (`cadeia_v15_oficial.sh`; `dataset_marlim` = `regions_v15.json`: 195 do raso + 85 do fundo + 50 do pacote brilhante =
330, para o `dataset_wu_marlim` ter 40% de Wu; modelos 141–157):

| rede | `dataset_wu` | `dataset_wu_marlim` | só o `dataset_marlim` | `dataset_74_wu_marlim` |
|---|---|---|---|---|
| `resaceunet_grva_v2` | 0,206 | **0,248** (0,258 / 0,230 / 0,258) | 0,220 | 0,241 |
| UNet do Wu | 0,168 | **0,224** (0,212 / 0,232 / 0,229) | 0,204 | 0,226 |
| Plus | 0,203 | 0,217 (1) | | |
| ResACEUnet do Zu | 0,128 | 0,198 (1) | | |
| `dbrnet_v2` | 0,206 | **0,188** (0,209 / 0,181 / 0,174) | 0,180 | 0,233 |

- Quatro redes passam o Wu; a `dbrnet_v2` cai no `dataset_wu_marlim` (V14: 0,223 ± 0,004), embora no mix dos três vá a 0,233.
- A `dbrnet_v2` é a rede mais sensível à composição do dado: a V14 é a melhor para ela, a V15 para as outras. Uma só versão boa para todas
  ainda não existe (`Synthetic/SyntheticMarlim/RESULTS.md`).

## 6. Como levar para outro bloco (F3, Iracema)

1. **Volume em cache:** os notebooks de `Blocks/<bloco>` gravam o volume montado em `files/cache/` (o F3 já tem `volume.npy`). Uma entrada no
   `BLOCKS` do `Profile/index.py` aponta para ele.
2. **Perfil:** a seção PERFIL DO MARLIM do `Analysis.ipynb`, com o bloco em `SOURCES`, mede as 12 medidas em todos os tiles (o F3 tem 390 tiles, ~2 min na CPU).
3. **Curvas do gerador:** `depthRange`, `depthKnots`, `seafloorRange` e as curvas de partida do `MarlimGenerator` vêm do perfil do bloco (a
   faixa de z dele e as medianas por profundidade). As do Marlim são o exemplo.
4. **Falhas:** mergulho e densidade por profundidade saem da anotação, se houver, ou dos detectores (`Detector/`). Use rejeito grande e rótulo
   só no visível (a lição da V7 para a `dbrnet_v2`) e o borrão lateral baixo (a lição da V5).
5. **Calibrar, ver o realismo, gerar e treinar:** as seções do `Analysis.ipynb`, e o mix com o `dataset_wu` pelo `data_filter` do `Task`,
   que foi o que ganhou no Marlim.

O primeiro passo já mostra a diferença entre os blocos. Mediana dos tiles (com o `dataset_wu` de régua):

| medida | F3 | Marlim | `dataset_wu` |
|---|---|---|---|
| desvio | 0,175 | 0,123 | 0,188 |
| período RMS no z | 7,6 | 18,5 | 8,7 |
| continuidade lateral | 0,868 | 0,988 | 0,932 |
| aspereza lateral | 0,62 | 0,008 | 0,085 |

O período do F3 é o do Wu, o que explica por que o `dataset_wu` vai bem no F3 e o sintético do Marlim o derruba. O F3 é muito mais áspero
na lateral que os dois, então um sintético do F3 vai pedir ruído lateral forte.

## 7. Estado

- 05/12, 16h: rodada final (102–107) e confirmação (108–114) concluídas; seção 8 do REPORT e os atalhos "dataset do Marlim" no `index.html`.
- 06/12, 20h: V10, o orçamento por faixa, os 3× passos com controle e a proporção concluídos; rodada oficial no `dataset_marlim330_wu`
  (115–120) no REPORT (tabela da proporção) e no `index.html`. A terceira semente com 3× os passos caiu (0,143). V11 piora; a V12 não se confirmou na rodada oficial.
- 07/12: rodada oficial da V12 (modelos 121–130; só Marlim e F3 nos blocos) não confirmou o teste; o `dataset_marlim` voltou à V7.
- 08/12: V13 (fundo sem falhas), repetição (o treino é determinístico) e V14 (sem tiles no pacote brilhante); a rodada oficial da V14 (131–140)
  confirmou.
- 09–10/12: V15 (falhas tipo Wu no pacote brilhante), testada nas cinco redes e na rodada oficial (141–157); é o `dataset_marlim` atual. O
  mix de 40% passou a se chamar `dataset_wu_marlim`. O `index.html` mostra a V15 (atalho "MELHOR ATÉ AGORA"). Estado e próximos passos no
  `Synthetic/SyntheticMarlim/RESULTS.md`.
- 10/12, noite: reestruturação. O `dataset_marlim` passou a ser o de 1000 tiles (`regions_v15_1000.json`); os tamanhos menores e os mixes são
  o `data_filter` do `Task`. A pasta virou `Synthetic/SyntheticMarlim`, o `run.py` deu lugar ao `Analysis.ipynb`, e o `README.html` ganhou o
  gerador em 3D, os nós no Marlim e a calibração passo a passo. O `Model/Backup` foi renumerado de 1 a 29.


- 03/12: perfil do Marlim (3 264 tiles), do `dataset_wu`, do `dataset_74` e do `dataset_74_wu` em `files/profile/`; cobertura por
  profundidade, geometria e densidade das falhas, resposta dos detectores no Marlim e o C2ST de referência (Marlim × `dataset_wu` 1,0;
  Marlim × Marlim 0,47). Gerador, calibração e cadeia testados na CPU; a calibração completa (32 tiles por faixa) e o V1 rodam na GPU
  depois da fila da `resaceunet_grva_v2` (`files/cadeia_v1.sh`).
