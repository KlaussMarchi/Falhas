import os, re, io, glob, json, html, base64, datetime
import numpy as np
import pandas as pd
from PIL import Image

HERE      = os.path.dirname(os.path.abspath(__file__))
ROOT      = os.path.abspath(f'{HERE}/../../..')
FILES     = f'{ROOT}/Synthetic/SyntheticMarlim/files'
CLDICE    = f'{ROOT}/Documents/Reference/aux/logs/cldice_blocos.csv'
RECIPE    = ('bce_balanced', 1e-4, 'constant', 2)
SOURCES   = {'Backup': f'{ROOT}/Model/Backup', 'MarlimSynthetic': f'{ROOT}/Documents/Backups/MarlimSynthetic'}    # OS MODELOS DO Task E OS TESTES DE ANTES DA PADRONIZAÇÃO DE 10/12 (102–157), COM O GRUPO DELES NO cldice_blocos.csv
VERSIONS  = {'V12': range(121, 131), 'V14': range(131, 141), 'V15': range(141, 158)}    # OS TESTES DE CADA VERSÃO DO dataset_marlim NO Documents/Backups/MarlimSynthetic; OS OUTROS SÃO DA V7; NO Model/Backup O MARLIM É O PADRONIZADO
RUNS      = {'marlim_arcos_wu': 'V12 teste', 'wu_marlim_v13': 'V13 teste', 'wu_marlim_v14': 'V14 teste', 'dataset_marlim330_wu': 'V14 teste', 'dataset_wu_marlim': 'V15 teste', 'wu_marlim_v15': 'V15 teste'}    # OS MIXES DE TESTE DO files/runs (O dataset_marlim330_wu DELES ERA A V14)
ALL       = {'dbrnet_v2': 'dbrnet_v2', 'unet_wu_z': 'UNet do Wu', 'faultseg_plus': 'Plus treinado', 'resaceunet_grva_v2': 'resaceunet_grva_v2', 'resaceunet_zu': 'ResACEUnet do Zu'}    # AS REDES DA TABELA, NA ORDEM DELA
COLUMNS   = [('dataset_wu', ('dataset_wu',)), ('V14', ('dataset_wu_marlim V14', 'V14 teste')), ('dataset_marlim_wu_40', ('dataset_marlim_wu_40', 'V15 teste'))]    # A RODADA OFICIAL QUANDO EXISTE, SENÃO O TESTE
FINAL     = 'dataset_marlim_wu_40'    # O MIX DE 40% DE WU (MODELOS 26–29 DO Model/Backup E O 150 DO ARQUIVO): O RESUMO, AS PREDIÇÕES E OS NÚMEROS DO TEXTO SÃO DELE
ALIASES   = {'dataset_marlim_wu_40 V15': FINAL}    # O PLUS DESSE MIX (model_150) FICOU NO ARQUIVO: O MESMO DATASET
PARAMS    = {
    'ampCurve': 'força dos refletores (desvio na escala [0, 1])',
    'periodCurve': 'período da wavelet de Ricker (amostras)',
    'noiseCurve': 'ruído aleatório, em fração do sinal local',
    'foldCurve': 'intensidade da dobra das camadas',
    'arcCurve': 'arcos de migração sem rótulo, em fração do sinal local',
    'tailCurve': 'cauda dos refletores (t de Student): pequeno é poucos refletores muito fortes',
    'faultCurve': 'multiplicador da quantidade de falhas',
    'throwCurve': 'multiplicador do rejeito',
    'ampJitterCurve': 'quanto a força varia entre tiles (desvio do log)',
    'periodJitter': 'quanto o período varia entre tiles (desvio do log)',
    'noiseJitter': 'quanto o ruído varia entre tiles (desvio do log)',
    'lateralSigma': 'borrão lateral do sinal (σ em traços, sorteado na faixa)',
    'throwRange': 'rejeito máximo das falhas, em períodos do tile',
    'depthRange': 'profundidade do centro dos tiles (z): a região decide onde o tile cai',
    'dipLowCurve': 'mergulho mínimo das falhas (graus)',
    'dipHighCurve': 'mergulho máximo das falhas (graus)',
    'strikeFocus': 'chance de a falha cortar a inline perto do mergulho verdadeiro',
    'strikeSpread': 'abertura em torno da direção da inline (radianos)',
    'faultVisible': 'rejeito mínimo para a falha ganhar rótulo, em períodos',
    'fast': 'ruído sorteado na GPU em float32 (mesma distribuição, mais rápido)'
}
VALUES    = {    # OS NÚMEROS DO TEXTO: A NOTA MÉDIA NO MARLIM DE (REDE, DATASET COM A VERSÃO)
    'dbrnet_wu': ('dbrnet_v2', 'dataset_wu'),
    'unet_wu': ('unet_wu_z', 'dataset_wu'),
    'dbrnet_final': ('dbrnet_v2', FINAL),
    'unet_final': ('unet_wu_z', FINAL),
    'dbrnet_v14': ('dbrnet_v2', 'dataset_wu_marlim V14'),
    'unet_v14': ('unet_wu_z', 'dataset_wu_marlim V14'),
    'grva_wu': ('resaceunet_grva_v2', 'dataset_wu'),
    'grva_final': ('resaceunet_grva_v2', FINAL),
    'plus_wu': ('faultseg_plus', 'dataset_wu'),
    'plus_final': ('faultseg_plus', FINAL),
    'zu_wu': ('resaceunet_zu', 'dataset_wu'),
    'zu_final': ('resaceunet_zu', FINAL)
}
SYNTHETIC = f'{ROOT}/Dataset/dataset_marlim/synthetic.json'
MARKER    = re.compile(r'<!--\s*(figura|tabela|json|valor|predicao):\s*(.*?)\s*-->', re.S)

num     = lambda value, digits=3: f'{value:.{digits}f}'.replace('.', ',') if value == value else '–'
short   = lambda value: f'{value:.3g}'.replace('.', ',')
average = lambda entries: float(np.mean([entry['marlim'] for entry in entries]))


# A NOTA (MARLIM NOS 4 PATCHES E F3) DE CADA MODELO DA RECEITA DO model_1, POR (REDE, DATASET COM A VERSÃO DO SINTÉTICO): O Model/Backup PELO cldice_blocos.csv E O TESTE DA V12 PELO files/runs (BlockScore, A MESMA CONTA ATÉ 0,001)
def groups():
    cl  = pd.read_csv(CLDICE)
    cl  = cl[cl.grupo.isin(SOURCES)].pivot_table(index=['grupo', 'modelo'], columns='bloco', values='cldice')
    cl['marlim'] = cl[[block for block in cl if block.startswith('marlim')]].mean(axis=1)
    out = {}

    for group, folder in SOURCES.items():
        for path in glob.glob(f'{folder}/model_*/info.json'):
            name   = path.split('/')[-2]
            task   = json.load(open(path))['processing']
            recipe = (task['loss'], task['lr'], task['scheduler'], task['batch_size']) == RECIPE

            if task['network'] not in ALL or not recipe or task.get('augmentations') or (group, name) not in cl.index or (task['dataset'] == 'dataset_wu' and task.get('epochs') != 100) or task.get('trial', 0):
                continue

            version = next((version for version, models in VERSIONS.items() if int(name.split('_')[1]) in models), 'V7')
            tag     = ALIASES.get(task['dataset'] + f' {version}', task['dataset'] + f' {version}') if group == 'MarlimSynthetic' else task['dataset']
            out.setdefault((task['network'], tag), []).append({'modelo': name, 'pasta': os.path.relpath(f'{folder}/{name}', ROOT), 'semente': task.get('trial', 0), 'marlim': float(cl.marlim[(group, name)]), 'f3': float(cl.f3[(group, name)])})

    for path in glob.glob(f'{FILES}/runs/model_*/info.json'):
        info = json.load(open(path))

        if 'blocos' in info and info['processing']['network'] in ALL and os.path.basename(info['processing']['dataset']) in RUNS and info['processing']['epochs'] in (36, 40) and not info['processing']['trial']:
            blocks = info['blocos']
            out.setdefault((info['processing']['network'], RUNS[os.path.basename(info['processing']['dataset'])]), []).append({'modelo': None, 'semente': info['processing']['trial'], 'marlim': (blocks['marlim_ajuste'] + blocks['marlim_prova']) / 2, 'f3': blocks['f3']['cldice']})

    return out


def table(header, rows, numeric=True):
    return '<div class="wrap"><table><tr>' + ''.join(f'<th>{cell}</th>' for cell in header) + '</tr>' + ''.join('<tr>' + ''.join(f'<td class="num">{cell}</td>' if k and numeric else f'<td>{cell}</td>' for k, cell in enumerate(row)) + '</tr>' for row in rows) + '</table></div>'


def score(entries):
    values = [entry['marlim'] for entry in entries]
    return f'{num(np.mean(values))} ± {num(np.std(values, ddof=1))} ({len(values)})' if len(values) > 1 else num(values[0])


# CADA REDE NO dataset_wu, NA V14 E NA V15: A NOTA NO MARLIM (MÉDIA ± DESVIO DAS SEMENTES) E A DIFERENÇA PARA O dataset_wu
def networksTable(found):
    pick = lambda net, tags: next((found[(net, tag)] for tag in tags if (net, tag) in found), None)
    cell = lambda entries, base: '–' if not entries else score(entries) + ('' if base is None else f" <b>({'+' if average(entries) >= average(base) else ''}{num(average(entries) - average(base))})</b>")
    rows = [[label, *[cell(pick(net, tags), None if name == 'dataset_wu' else pick(net, ('dataset_wu',))) for name, tags in COLUMNS]] for net, label in ALL.items()]
    return table(['rede', *[name for name, _ in COLUMNS]], rows) + '<p class="sub">Nota no Marlim (semente 0); entre parênteses, a diferença para a mesma rede no dataset_wu. V14: a rodada oficial, no arquivo; dataset_marlim_wu_40: os modelos 26–29 e o Plus (model_150, no arquivo).</p>'


# OS PARÂMETROS DE CADA REGIÃO DO synthetic.json: O QUE É IGUAL NAS REGIÕES APARECE UMA VEZ, O QUE MUDA APARECE POR REGIÃO
def paramsTable():
    regions = json.load(open(SYNTHETIC))['regions']
    value   = lambda item: ' · '.join(short(v) for v in item) if isinstance(item, list) and len(item) == 14 else (' a '.join(short(v) for v in item) if isinstance(item, list) else str(item).lower() if isinstance(item, bool) else short(item))
    keys    = list(dict.fromkeys(key for cfg in regions.values() for key in cfg['params']))
    cell    = lambda key: '<br>'.join(f'<b>{name}</b>: {value(cfg["params"][key]) if key in cfg["params"] else "padrão do gerador"}' for name, cfg in regions.items()) if len({json.dumps(cfg['params'].get(key)) for cfg in regions.values()}) > 1 else value(next(iter(regions.values()))['params'][key])
    rows    = [['<code>n_images</code>', 'tiles de cada região', '<br>'.join(f'<b>{name}</b>: {cfg["n_images"]}' for name, cfg in regions.items())]] + [[f'<code>{key}</code>', PARAMS.get(key, ''), cell(key)] for key in keys]
    return table(['parâmetro', 'o que faz', 'valor (curvas: z 150 → 1500)'], rows, numeric=False)


# COMO CADA REGIÃO SORTEIA OS TILES: QUANTOS (O regions_v15_1000.json E O data_filter 220, UM A CADA len/220), ONDE (CENTRO UNIFORME NA FAIXA), QUANTAS FALHAS (2000 SORTEIOS DO drawColumn E DO applyFaulting) E QUANTOS TILES DO dataset_marlim TÊM RÓTULO
def regionsTable():
    from Generator.index import MarlimGenerator
    regions = json.load(open(SYNTHETIC))['regions']
    masks   = sorted(glob.glob(f'{ROOT}/Dataset/dataset_marlim/masks/*.npy'))
    bounds  = np.cumsum([0] + [cfg['n_images'] for cfg in regions.values()])
    picked  = np.histogram(np.linspace(0, bounds[-1], 220, endpoint=False).astype(int), bounds)[0]
    rows    = []
    total   = []

    for (name, cfg), start, end, small in zip(regions.items(), bounds[:-1], bounds[1:], picked):
        generator = MarlimGenerator()
        generator.set(cfg['params'])
        np.random.seed(0)
        counts  = np.array([generator.drawColumn() or np.random.randint(*generator.faultCount) for _ in range(2000)])
        labeled = np.mean([np.load(path).any() for path in masks[start:end]])
        low, high = cfg['params']['depthRange']
        rows.append([f'<b>{name}</b>', f'{cfg["n_images"]} ({cfg["n_images"] / bounds[-1]:.0%})', small, f'z {low:g}–{high:g}', num(counts.mean(), 1), f'{np.mean(counts == 0):.0%}', f'{labeled:.0%}'])
        total.append((cfg['n_images'], counts.mean(), np.mean(counts == 0), labeled))

    n, faults, empty, labeled = np.array(total).T
    rows.append(['<b>total</b>', int(n.sum()), int(picked.sum()), '', num(np.average(faults, weights=n), 1), f'{np.average(empty, weights=n):.0%}', f'{np.average(labeled, weights=n):.0%}'])
    return table(['região', 'tiles no dataset_marlim', 'no data_filter 220', 'centro do tile (uniforme)', 'falhas sorteadas por tile (média)', 'tiles sem falha sorteada', 'tiles com rótulo'], rows)


# UM PASSO DA CALIBRAÇÃO NA ampCurve, NÓ A NÓ (files/figures/exemplo_calibracao.json, GRAVADO PELO Analysis.ipynb)
def exampleTable():
    rows = json.load(open(f'{FILES}/figures/exemplo_calibracao.json'))
    body = [[str(row['z']), num(row['peso'], 1), num(row['marlim']), num(row['sintetico']), num(row['residuo']), num(row['suavizado']), num(row['fator']), f"{num(row['antes'])} → {num(row['depois'])}"] for row in rows]
    return table(['nó (z)', 'peso (tiles)', 'desvio do Marlim', 'desvio do sintético', 'r̄ = log(Marlim/sint.)', 'suavizado', 'fator', 'ampCurve antes → depois'], body)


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
    mine    = figure(sticks(best), f'{ALL[net]} treinada no dataset_marlim_wu_40 ({best["modelo"]}, nota no Marlim {num(best["marlim"])}), patch {patch}: em azul o especialista, em vermelho a rede.')
    return mine + figure(sticks(ref), f'A mesma rede só no dataset_wu ({ref["modelo"]}, nota {num(ref["marlim"])}), patch {patch}.')


# O RELATÓRIO DO dataset_marlim (Synthetic/SyntheticMarlim/README.html): O TEXTO MORA NO template.html E OS MARCADORES <!-- tipo: argumento --> VIRAM FIGURA EMBUTIDA, TABELA, JSON, NÚMERO OU PAR DE PREDIÇÕES
def build(outputs):
    found    = groups()
    mean     = lambda net, tag: average(found[(net, tag)]) if (net, tag) in found else np.nan
    parts    = lambda arg: [part.strip() for part in arg.split('|', 1)]
    values   = {'data': datetime.date.today().strftime('%d/%m/%Y'), **{key: num(mean(*pair)) for key, pair in VALUES.items()}, 'c2st': num(json.load(open(f'{FILES}/profile/sintetico_v7_c2st.json'))['auc'], 2)}
    tables   = {'redes': lambda: networksTable(found), 'parametros': paramsTable, 'regioes': regionsTable, 'exemplo': exampleTable}
    handlers = {
        'figura': lambda arg: figure(*parts(arg)),
        'tabela': lambda arg: tables[arg](),
        'json': lambda arg: f'<pre>{html.escape(json.dumps(json.load(open(f"{ROOT}/{arg}")), ensure_ascii=False, indent=4))}</pre>',
        'valor': lambda arg: values[arg],
        'predicao': lambda arg: prediction(found, *parts(arg))
    }

    page = MARKER.sub(lambda match: handlers[match.group(1)](match.group(2)), open(f'{HERE}/template.html', encoding='utf-8').read())

    for output in outputs:
        open(output, 'w', encoding='utf-8').write(page)
        print(output, f'{len(page) / 1e6:.1f} MB', flush=True)
