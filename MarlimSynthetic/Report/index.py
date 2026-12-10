import os, re, io, glob, json, html, base64, datetime
import numpy as np
import pandas as pd
from PIL import Image

HERE    = os.path.dirname(os.path.abspath(__file__))
ROOT    = os.path.abspath(f'{HERE}/../..')
FILES   = f'{ROOT}/MarlimSynthetic/files'
CLDICE  = f'{ROOT}/Documents/Reference/aux/logs/cldice_blocos.csv'
RECIPE  = ('bce_balanced', 1e-4, 'constant', 2)
SOURCES  = {'Backup': f'{ROOT}/Model/Backup', 'MarlimSynthetic': f'{ROOT}/Documents/Backups/MarlimSynthetic'}    # OS MODELOS DO Task E OS TESTES DE ANTES DA PADRONIZAÇÃO DE 10/12 (102–157), COM O GRUPO DELES NO cldice_blocos.csv
VERSIONS = {'V12': range(121, 131), 'V14': range(131, 141), 'V15': range(141, 158)}    # OS TESTES DE CADA VERSÃO DO dataset_marlim NO Documents/Backups/MarlimSynthetic; OS OUTROS SÃO DA V7; NO Model/Backup O MARLIM É O PADRONIZADO
RUNS     = {'marlim_arcos_wu': 'V12 teste', 'wu_marlim_v13': 'V13 teste', 'wu_marlim_v14': 'V14 teste', 'dataset_marlim330_wu': 'V14 teste', 'dataset_wu_marlim': 'V15 teste', 'wu_marlim_v15': 'V15 teste'}    # OS MIXES DE TESTE DO files/runs (O dataset_marlim330_wu DELES ERA A V14)
NETS    = {'dbrnet_v2': 'dbrnet_v2', 'unet_wu_z': 'UNet do Wu'}
ALL     = {**NETS, 'faultseg_plus': 'Plus treinado', 'resaceunet_grva_v2': 'resaceunet_grva_v2', 'resaceunet_zu': 'ResACEUnet do Zu'}    # A TABELA DE TODAS AS REDES
COLUMNS = [('dataset_wu', ('dataset_wu',)), ('V14', ('dataset_wu_marlim V14', 'V14 teste')), ('dataset_marlim_wu_40', ('dataset_marlim_wu_40', 'V15 teste'))]    # A RODADA OFICIAL QUANDO EXISTE, SENÃO O TESTE
ROWS    = [('só o dataset_wu (a régua)', 'dataset_wu'), ('V7: só o dataset_marlim', 'dataset_marlim V7'), ('V7: Marlim + Wu, 1 220 tiles (18% de Wu)', 'dataset_marlim_wu V7'), ('V7: Marlim 330 + Wu (40% de Wu)', 'dataset_wu_marlim V7'),
           ('V7: 74 + Wu + Marlim', 'dataset_74_wu_marlim V7'), ('V12: Marlim 330 + Wu, teste', 'V12 teste'), ('V12: Marlim 330 + Wu, rodada oficial', 'dataset_wu_marlim V12'), ('V12: só o dataset_marlim', 'dataset_marlim V12'), ('V12: 74 + Wu + Marlim', 'dataset_74_wu_marlim V12'),
           ('V13: Marlim 330 + Wu, teste', 'V13 teste'), ('V14: Marlim 330 + Wu, teste', 'V14 teste'), ('V15: V14 + falhas tipo Wu no pacote brilhante, teste', 'V15 teste'), ('V14: dataset_wu_marlim, rodada oficial', 'dataset_wu_marlim V14'), ('V14: só o dataset_marlim', 'dataset_marlim V14'), ('V14: 74 + Wu + Marlim', 'dataset_74_wu_marlim V14'),
           ('<b>V15: dataset_marlim_wu_40, rodada oficial</b>', 'dataset_marlim_wu_40'), ('V15: só o dataset_marlim', 'dataset_marlim V15'), ('V15: 74 + Wu + Marlim', 'dataset_74_wu_marlim V15')]
FINAL   = 'dataset_marlim_wu_40'    # O MIX DE 40% DE WU (MODELOS 141–151): O RESUMO, AS PREDIÇÕES E OS NÚMEROS DO TEXTO SÃO DELE
ALIASES = {'dataset_marlim_wu_40 V15': FINAL}    # O PLUS DESSE MIX (model_150) FICOU NO ARQUIVO: O MESMO DATASET
PROFILE = [('std', 'desvio do tile', 3), ('period', 'período no z (amostras)', 1), ('corr', 'continuidade lateral', 3), ('rough', 'aspereza lateral (ruído)', 3), ('kurt', 'curtose', 1)]
PARAMS  = {'ampCurve': 'força dos refletores (desvio na escala [0, 1])', 'periodCurve': 'período da wavelet de Ricker (amostras)', 'noiseCurve': 'ruído aleatório, em fração do sinal local', 'foldCurve': 'intensidade da dobra das camadas',
           'arcCurve': 'arcos de migração sem rótulo, em fração do sinal local', 'tailCurve': 'cauda dos refletores (t de Student): pequeno é poucos refletores muito fortes', 'faultCurve': 'multiplicador da quantidade de falhas',
           'throwCurve': 'multiplicador do rejeito', 'ampJitterCurve': 'quanto a força varia entre tiles (desvio do log)', 'periodJitter': 'quanto o período varia entre tiles (desvio do log)', 'noiseJitter': 'quanto o ruído varia entre tiles (desvio do log)',
           'lateralSigma': 'borrão lateral do sinal (σ em traços, sorteado na faixa)', 'throwRange': 'rejeito máximo das falhas, em períodos do tile', 'depthRange': 'profundidade do centro dos tiles (z): a região decide onde o tile cai', 'dipLowCurve': 'mergulho mínimo das falhas (graus)', 'dipHighCurve': 'mergulho máximo das falhas (graus)', 'strikeFocus': 'chance de a falha cortar a inline perto do mergulho verdadeiro', 'strikeSpread': 'abertura em torno da direção da inline (radianos)', 'faultVisible': 'rejeito mínimo para a falha ganhar rótulo, em períodos', 'fast': 'ruído sorteado na GPU em float32 (mesma distribuição, mais rápido)'}
MARKER  = re.compile(r'<!--\s*(figura|tabela|json|valor|predicao):\s*(.*?)\s*-->', re.S)

num   = lambda value, digits=3: f'{value:.{digits}f}'.replace('.', ',') if value == value else '–'
short = lambda value: f'{value:.3g}'.replace('.', ',')


# A NOTA (MARLIM NOS 4 PATCHES E F3_wu) DE CADA MODELO DA RECEITA DO model_1, POR (REDE, DATASET COM A VERSÃO DO SINTÉTICO): O Model/Backup PELO cldice_blocos.csv E O TESTE DA V12
# PELO files/runs (BlockScore, A MESMA CONTA ATÉ 0,001)
def groups():
    cl  = pd.read_csv(CLDICE)
    cl  = cl[cl.grupo.isin(SOURCES)].pivot_table(index=['grupo', 'modelo'], columns='bloco', values='cldice')
    cl['marlim'] = cl[[block for block in cl if block.startswith('marlim')]].mean(axis=1)
    out = {}

    for group, folder in SOURCES.items():
        for path in glob.glob(f'{folder}/model_*/info.json'):
            name = path.split('/')[-2]
            task = json.load(open(path))['processing']
            if task['network'] not in ALL or (task['loss'], task['lr'], task['scheduler'], task['batch_size']) != RECIPE or task.get('augmentations') or (group, name) not in cl.index or (task['dataset'] == 'dataset_wu' and task.get('epochs') != 100) or task.get('trial', 0):
                continue
            version = next((version for version, models in VERSIONS.items() if int(name.split('_')[1]) in models), 'V7')
            tag     = ALIASES.get(task['dataset'] + f' {version}', task['dataset'] + f' {version}') if group == 'MarlimSynthetic' else task['dataset']
            out.setdefault((task['network'], tag), []).append({'modelo': name, 'pasta': os.path.relpath(f'{folder}/{name}', ROOT), 'semente': task.get('trial', 0), 'marlim': float(cl.marlim[(group, name)]), 'f3': float(cl.f3_wu[(group, name)])})

    for path in glob.glob(f'{FILES}/runs/model_*/info.json'):
        info = json.load(open(path))
        if 'blocos' in info and info['processing']['network'] in ALL and os.path.basename(info['processing']['dataset']) in RUNS and info['processing']['epochs'] in (36, 40) and not info['processing']['trial']:
            blocks = info['blocos']
            out.setdefault((info['processing']['network'], RUNS[os.path.basename(info['processing']['dataset'])]), []).append({'modelo': None, 'semente': info['processing']['trial'], 'marlim': (blocks['marlim_ajuste'] + blocks['marlim_prova']) / 2, 'f3': blocks['f3_wu']['cldice']})

    return out


def table(header, rows, numeric=True):
    return '<div class="wrap"><table><tr>' + ''.join(f'<th>{cell}</th>' for cell in header) + '</tr>' + ''.join('<tr>' + ''.join(f'<td class="num">{cell}</td>' if k and numeric else f'<td>{cell}</td>' for k, cell in enumerate(row)) + '</tr>' for row in rows) + '</table></div>'


def score(entries):
    values = [entry['marlim'] for entry in entries]
    return f'{num(np.mean(values))} ± {num(np.std(values, ddof=1))} ({len(values)})' if len(values) > 1 else num(values[0])


def scoreboard(found):
    best = {net: max(np.mean([entry['marlim'] for entry in found[(net, tag)]]) for _, tag in ROWS if (net, tag) in found) for net in NETS}
    mark = lambda net, tag: f'<span class="best">{score(found[(net, tag)])}</span>' if np.mean([entry['marlim'] for entry in found[(net, tag)]]) == best[net] else score(found[(net, tag)])
    rows = [[label, *[cell for net in NETS for cell in ((mark(net, tag), num(np.mean([entry['f3'] for entry in found[(net, tag)]]))) if (net, tag) in found else ('–', '–'))]] for label, tag in ROWS if any((net, tag) in found for net in NETS)]
    return table(['treinada em', 'dbrnet_v2: Marlim', 'dbrnet_v2: F3', 'UNet do Wu: Marlim', 'UNet do Wu: F3'], rows) + '<p class="sub">Nota no Marlim: média ± desvio entre sementes (entre parênteses, quantas). Em verde, a melhor de cada rede. F3: a média.</p>'


# CADA REDE NO dataset_wu, NA V14 E NA V15: A NOTA NO MARLIM (MÉDIA ± DESVIO DAS SEMENTES) E A DIFERENÇA PARA O dataset_wu
def networksTable(found):
    pick = lambda net, tags: next((found[(net, tag)] for tag in tags if (net, tag) in found), None)
    cell = lambda entries, base: '–' if not entries else score(entries) + ('' if base is None else f" <b>({'+' if np.mean([e['marlim'] for e in entries]) >= np.mean([e['marlim'] for e in base]) else ''}{num(np.mean([e['marlim'] for e in entries]) - np.mean([e['marlim'] for e in base]))})</b>")
    rows = [[label, *[cell(pick(net, tags), None if name == 'dataset_wu' else pick(net, ('dataset_wu',))) for name, tags in COLUMNS]] for net, label in ALL.items()]
    return table(['rede', *[name for name, _ in COLUMNS]], rows) + '<p class="sub">Nota no Marlim (semente 0); entre parênteses, a diferença para a mesma rede no dataset_wu. V14: a rodada oficial, no arquivo; dataset_marlim_wu_40: os modelos 141–151.</p>'


def profileTable():
    frames = {name: pd.read_csv(f'{FILES}/profile/{name}.csv') for name in ('marlim', 'dataset_wu', 'sintetico_v7')}
    frames = {name: frame[frame['dead'] < 0.5] for name, frame in frames.items()}
    rows   = [[label, *[f"{num(frame[key].quantile(0.1), digits)} a {num(frame[key].quantile(0.9), digits)}" for frame in frames.values()]] for key, label, digits in PROFILE]
    return table(['medida (p10 a p90)', 'Marlim', 'dataset_wu', 'dataset_marlim'], rows)


# OS PARÂMETROS DE CADA REGIÃO DO synthetic.json: O QUE É IGUAL NAS REGIÕES APARECE UMA VEZ, O QUE MUDA APARECE POR REGIÃO
def paramsTable():
    regions = json.load(open(f'{ROOT}/Dataset/dataset_marlim/synthetic.json'))['regions']
    value   = lambda item: ' · '.join(short(v) for v in item) if isinstance(item, list) and len(item) == 14 else (' a '.join(short(v) for v in item) if isinstance(item, list) else str(item).lower() if isinstance(item, bool) else short(item))
    keys    = list(dict.fromkeys(key for cfg in regions.values() for key in cfg['params']))
    cell    = lambda key: '<br>'.join(f'<b>{name}</b>: {value(cfg["params"][key]) if key in cfg["params"] else "padrão do gerador"}' for name, cfg in regions.items()) if len({json.dumps(cfg['params'].get(key)) for cfg in regions.values()}) > 1 else value(next(iter(regions.values()))['params'][key])
    rows    = [['<code>n_images</code>', 'tiles de cada região', '<br>'.join(f'<b>{name}</b>: {cfg["n_images"]}' for name, cfg in regions.items())]] + [[f'<code>{key}</code>', PARAMS.get(key, ''), cell(key)] for key in keys]
    return table(['parâmetro', 'o que faz', 'valor (curvas: z 150 → 1500)'], rows, numeric=False)


# COMO CADA REGIÃO SORTEIA OS TILES: QUANTOS (FIXO NO regions_v15_*.json), ONDE (O CENTRO UNIFORME NA FAIXA), QUANTAS FALHAS O GERADOR SORTEIA (2000 SORTEIOS DO drawColumn E DO
# randint DO applyFaulting) E QUANTOS TILES DO dataset_marlim SAÍRAM COM RÓTULO (OS ARQUIVOS SEGUEM A ORDEM DAS REGIÕES)
def regionsTable():
    from Generator.index import MarlimGenerator
    regions = json.load(open(f'{ROOT}/Dataset/dataset_marlim/synthetic.json'))['regions']
    large   = json.load(open(f'{ROOT}/Dataset/dataset_marlim_1000/synthetic.json'))['regions']
    masks   = sorted(glob.glob(f'{ROOT}/Dataset/dataset_marlim/masks/*.npy'))
    bounds  = np.cumsum([0] + [cfg['n_images'] for cfg in regions.values()])
    rows    = []
    total   = []

    for (name, cfg), start, end in zip(regions.items(), bounds[:-1], bounds[1:]):
        generator = MarlimGenerator()
        generator.set(cfg['params'])
        np.random.seed(0)
        counts  = np.array([generator.drawColumn() or np.random.randint(*generator.faultCount) for _ in range(2000)])
        labeled = np.mean([np.load(path).any() for path in masks[start:end]])
        low, high = cfg['params']['depthRange']
        rows.append([f'<b>{name}</b>', f'{cfg["n_images"]} ({cfg["n_images"] / bounds[-1]:.0%})', large[name]['n_images'], f'z {low:g}–{high:g}', num(counts.mean(), 1), f'{np.mean(counts == 0):.0%}', f'{labeled:.0%}'])
        total.append((cfg['n_images'], counts.mean(), np.mean(counts == 0), labeled))

    n, faults, empty, labeled = np.array(total).T
    rows.append(['<b>total</b>', int(n.sum()), sum(cfg['n_images'] for cfg in large.values()), '', num(np.average(faults, weights=n), 1), f'{np.average(empty, weights=n):.0%}', f'{np.average(labeled, weights=n):.0%}'])
    return table(['região', 'tiles no dataset_marlim', 'no _1000', 'centro do tile (uniforme)', 'falhas sorteadas por tile (média)', 'tiles sem falha sorteada', 'tiles com rótulo'], rows)


def figure(path, caption):
    image = Image.open(f'{ROOT}/{path}').convert('RGB')
    if image.width > 1800:
        image = image.resize((1800, round(image.height * 1800 / image.width)))
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=82)
    return f'<figure><img src="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>'


# A MELHOR REDE TREINADA COM O MARLIM (O MODELO DE MAIOR NOTA NO MIX OFICIAL MAIS NOVO) E A MESMA REDE SÓ NO dataset_wu NA MESMA SEMENTE, NA INLINE ANOTADA DE UM PATCH
def prediction(found, net, patch):
    best    = max(found[(net, FINAL)], key=lambda entry: entry['marlim'])
    sticks  = lambda entry: f'{entry["pasta"]}/marlim/patch_{patch}/predicted_sticks.png'
    options = [entry for entry in found[(net, 'dataset_wu')] if os.path.exists(f'{ROOT}/{sticks(entry)}')]
    ref     = next((entry for entry in options if entry['semente'] == best['semente']), options[0])
    return (figure(sticks(best), f'{ALL[net]} treinada no dataset_wu_marlim ({best["modelo"]}, nota no Marlim {num(best["marlim"])}), patch {patch}: em azul o especialista, em vermelho a rede.')
            + figure(sticks(ref), f'A mesma rede só no dataset_wu ({ref["modelo"]}, nota {num(ref["marlim"])}), patch {patch}.'))


# O RELATÓRIO DO dataset_marlim (MarlimSynthetic/REPORT.html): O TEXTO MORA NO template.html E OS MARCADORES <!-- tipo: argumento --> VIRAM FIGURA EMBUTIDA, TABELA, JSON, NÚMERO OU PAR DE PREDIÇÕES
def build(outputs):
    found  = groups()
    mean   = lambda net, tag, key='marlim': float(np.mean([entry[key] for entry in found[(net, tag)]])) if (net, tag) in found else np.nan
    values = {'data': datetime.date.today().strftime('%d/%m/%Y'), 'dbrnet_wu': num(mean('dbrnet_v2', 'dataset_wu')), 'unet_wu': num(mean('unet_wu_z', 'dataset_wu')), 'dbrnet_final': num(mean('dbrnet_v2', FINAL)), 'unet_final': num(mean('unet_wu_z', FINAL)),
              'dbrnet_v12_teste': num(mean('dbrnet_v2', 'V12 teste')), 'dbrnet_v7': num(mean('dbrnet_v2', 'dataset_wu_marlim V7')), 'unet_v7': num(mean('unet_wu_z', 'dataset_wu_marlim V7')), 'dbrnet_v13': num(mean('dbrnet_v2', 'V13 teste')), 'dbrnet_v14_teste': num(mean('dbrnet_v2', 'V14 teste')), 'dbrnet_v14': num(mean('dbrnet_v2', 'dataset_wu_marlim V14')), 'unet_v14': num(mean('unet_wu_z', 'dataset_wu_marlim V14')), 'grva_wu': num(mean('resaceunet_grva_v2', 'dataset_wu')), 'grva_final': num(mean('resaceunet_grva_v2', FINAL)),
              'plus_wu': num(mean('faultseg_plus', 'dataset_wu')), 'plus_final': num(mean('faultseg_plus', FINAL)), 'zu_wu': num(mean('resaceunet_zu', 'dataset_wu')), 'zu_final': num(mean('resaceunet_zu', FINAL)), 'dbrnet_mix3': num(mean('dbrnet_v2', 'dataset_74_wu_marlim V15')), 'dbrnet_v12': num(mean('dbrnet_v2', 'dataset_wu_marlim V12')), 'unet_v12': num(mean('unet_wu_z', 'dataset_wu_marlim V12')), 'c2st': num(json.load(open(f'{FILES}/profile/sintetico_v7_c2st.json'))['auc'], 2)}
    tables = {'placar': lambda: scoreboard(found), 'redes': lambda: networksTable(found), 'perfil': profileTable, 'parametros': paramsTable, 'regioes': regionsTable}

    def replace(match):
        kind, arg = match.group(1), match.group(2)
        parts = [part.strip() for part in arg.split('|', 1)]
        if kind == 'figura':
            return figure(*parts)
        if kind == 'tabela':
            return tables[arg]()
        if kind == 'json':
            return f'<pre>{html.escape(json.dumps(json.load(open(f"{ROOT}/{arg}")), ensure_ascii=False, indent=4))}</pre>'
        if kind == 'valor':
            return values[arg]
        return prediction(found, *parts)

    page = MARKER.sub(replace, open(f'{HERE}/template.html', encoding='utf-8').read())
    for output in outputs:
        open(output, 'w', encoding='utf-8').write(page)
        print(output, f'{len(page) / 1e6:.1f} MB', flush=True)
