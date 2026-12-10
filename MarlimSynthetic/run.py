import os, sys, glob, json, shutil, argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.append(HERE)
sys.path.append(f'{ROOT}/Synthetic')

# AS ETAPAS DO MarlimSynthetic PELA LINHA DE COMANDO, PARA A FILA DA GPU: perfil, calibrar, gerar, treinar (com a nota) e nota
# USO: python run.py calibrar --rounds 12 --per-band 24 | gerar --name dataset_marlim --n 1000 | treinar --dataset dataset_marlim --network dbrnet_v2 --trial 0
FILES  = f'{HERE}/files'
RECIPE = {'img_size': None, 'scaling': 'percentile', 'lr': 0.0001, 'loss': 'bce_balanced', 'batch_size': 2, 'scheduler': 'constant', 'dropout': 0.0, 'num_filters': 16}    # A RECEITA DO model_1


def profile(args):
    from Profile.index import BLOCKS, BlockTiles, DatasetTiles, profileTiles
    os.makedirs(f'{FILES}/profile', exist_ok=True)

    for name in args.sources:
        frame = profileTiles(BlockTiles(name) if name in BLOCKS else DatasetTiles(name), args.workers)
        frame.to_csv(f'{FILES}/profile/{name}.csv', index=False)
        print(name, len(frame), flush=True)


def calibrate(args):
    from Calibration.index import Targets, Calibration
    os.makedirs(f'{FILES}/calibration', exist_ok=True)
    start    = json.load(open(args.start)) if args.start else None
    response = pd.read_csv(f'{FILES}/profile/detector_marlim_{os.path.basename(args.detector)}.csv') if args.detector else None
    cal      = Calibration(Targets(pd.read_csv(f'{FILES}/profile/marlim.csv'), response), start, args.per_band, workers=args.workers, detector=args.detector, density=args.densidade, blur=args.borrao)
    cal.run(args.rounds, f'{FILES}/calibration/{args.out}_historico.json')
    json.dump(cal.average(args.average) if args.average > 1 else cal.params(), open(f'{FILES}/calibration/{args.out}.json', 'w'), indent=1)


# O REALISMO DE UM CONJUNTO DE PARÂMETROS, COM SEMENTES QUE A CALIBRAÇÃO NÃO VIU: PERFIL DE per-band TILES POR FAIXA, C2ST CONTRA O MARLIM (E O dataset_wu COMO RÉGUA),
# CAIXAS POR FAIXA E TILES LADO A LADO EM files/figures
def realism(args):
    import copy
    from Calibration.index import Targets, Calibration, twoSample
    from Figures.index import profileBoxes, sideBySide
    os.makedirs(f'{FILES}/figures', exist_ok=True)
    real  = pd.read_csv(f'{FILES}/profile/marlim.csv')
    wu    = pd.read_csv(f'{FILES}/profile/dataset_wu.csv')
    cal   = Calibration(Targets(real), json.load(open(args.params)), args.per_band, seed=args.seed, workers=args.workers)
    tiles, rows = cal.generate()
    frame = cal.profile(tiles, rows)
    frame.to_csv(f'{FILES}/profile/{args.out}.csv', index=False)
    result = twoSample(real, frame)
    json.dump(result, open(f'{FILES}/profile/{args.out}_c2st.json', 'w'), indent=1)
    print(args.out, json.dumps(result), flush=True)
    detectors(tiles, rows)
    profileBoxes(real, {args.out: frame, 'dataset_wu': wu}, f'{FILES}/figures/{args.out}_perfil.png')
    tiles = []

    for b, (low, high) in enumerate(Targets.BANDS):
        for k in range(3):
            generator = copy.copy(cal.generator)
            generator.depthRange = (max(low, 64), min(high, 1536))
            np.random.seed(args.seed + 100000 + 10 * b + k)
            image, mask = generator.get()
            tiles.append({'depth': generator.zBlock[generator.nz // 2], 'image': np.transpose(image, (0, 2, 1)), 'mask': np.transpose(mask, (0, 2, 1))})

    sideBySide(tiles, f'{FILES}/figures/{args.out}_tiles.png')


# A RESPOSTA DOS DETECTORES PRONTOS (UNet DO Wu E dbrnet_v2 DO dataset_wu) NOS TILES SINTÉTICOS CONTRA A RESPOSTA NO MARLIM, FAIXA A FAIXA (MEDIANA DA FRAÇÃO MARCADA NO 0,5)
def detectors(tiles, rows):
    from Detector.index import syntheticResponse
    from Calibration.index import Targets
    tiles = [np.transpose(tile, (0, 2, 1)) for tile in tiles]

    for model in ('model_1', 'model_54'):
        real  = pd.read_csv(f'{FILES}/profile/detector_marlim_{model}.csv')
        synth = syntheticResponse(f'{ROOT}/Model/Backup/{model}', tiles, rows['depth'])
        table = pd.DataFrame({name: frame.groupby(Targets.band(frame['depth'].to_numpy()))['marcado'].median() for name, frame in (('marlim', real), ('sintetico', synth))})
        print(model, 'fração marcada no 0,5 por faixa:', table.round(4).to_dict(), flush=True)


# A FIDELIDADE ANTES DO TREINO: AS REDES PRONTAS DO dataset_wu NOS TILES SINTÉTICOS ROTULADOS, COBERTURA E ACERTO POR FAIXA (COMPARAR COM A COBERTURA DELAS NO MARLIM)
def fidelity(args):
    import copy
    from Calibration.index import Targets
    from Generator.index import MarlimGenerator
    from Detector.index import syntheticScore
    generator = MarlimGenerator()
    generator.set({**json.load(open(args.params)), 'fast': True})
    tiles, masks, bands = [], [], []

    for b, (low, high) in enumerate(Targets.BANDS):
        for k in range(args.per_band):
            copyOf = copy.copy(generator)
            copyOf.depthRange = (max(low, 64), min(high, 1536))
            np.random.seed(args.seed + 100 * b + k)
            image, mask = copyOf.get()
            tiles.append(np.transpose(image, (0, 2, 1)))
            masks.append(np.transpose(mask, (0, 2, 1)) > 0)
            bands.append(f'{low}-{high}')

    for model in args.models:
        print(model, syntheticScore(f'{ROOT}/Model/Backup/{model}', tiles, masks, bands).to_string(index=False), sep='\n', flush=True)


# O DATASET EM Dataset/<name>: synthetic.json (O options DO dataset() DO GERADOR), original/ PELO MarlimGenerator E O Format (CÓPIA DO DO dataset_74 COM O PERCENTIL POR
# HISTOGRAMA, PARA CABER NA MEMÓRIA) RODADO NUMA CÓPIA QUE LÊ UM info PRÓPRIO: O Task/info.json NÃO MUDA
def generate(args):
    from Generator.index import MarlimGenerator
    from Utils.index import runNotebook
    folder  = os.path.abspath(f'{args.root}/{args.name}')
    spec    = json.load(open(args.regions)) if args.regions else {'marlim': {'n_images': args.n, 'params': args.params, **({'depthRange': args.depth} if args.depth else {})}}
    regions = {name: {'n_images': cfg['n_images'], 'output': f'original/{name}', 'params': {**json.load(open(cfg['params'])), 'fast': args.fast, **({'depthRange': tuple(cfg['depthRange'])} if 'depthRange' in cfg else {})}} for name, cfg in spec.items()}
    options = {'directory': folder, 'seed': args.seed, 'regions': regions}

    for old in ('original', 'images', 'masks'):
        shutil.rmtree(f'{folder}/{old}', ignore_errors=True)

    os.makedirs(folder, exist_ok=True)
    json.dump({**options, 'directory': '.'}, open(f'{folder}/synthetic.json', 'w'), indent=4)
    MarlimGenerator().dataset(options)

    # CADA REGIÃO SAI EM original/<região>, COM O ÍNDICE DOS ARQUIVOS CORRENDO ENTRE ELAS, E O Format LÊ original/images: JUNTA TUDO LÁ, NA ORDEM DAS REGIÕES
    for kind in ('images', 'masks'):
        os.makedirs(f'{folder}/original/{kind}')
        for name in regions:
            for path in sorted(glob.glob(f'{folder}/original/{name}/{kind}/*.npy')):
                shutil.move(path, f'{folder}/original/{kind}/')

    for name in regions:
        shutil.rmtree(f'{folder}/original/{name}')

    if not os.path.exists(f'{folder}/Format.ipynb'):
        writeFormat(f'{folder}/Format.ipynb')

    info = f'{FILES}/format_{args.name}.json'
    json.dump({'dataset': args.name, 'scaling': 'percentile', 'img_size': None}, open(info, 'w'))
    runNotebook(f'{folder}/Format.ipynb', f'{FILES}/Format_{args.name}_out.ipynb', {'../../Task/info.json': info, "sys.path.append('../..')": f"sys.path.append('{ROOT}')"})
    print(pd.read_csv(f'{folder}/DataBase.csv')[['img_min', 'img_max', 'img_mean', 'img_std']].describe().round(4).to_string())


# O Format DO dataset_74 COM O CORTE DO BLOCO: O MarlimGenerator JÁ GRAVA NA ESCALA [0, 1] DO p01/p99 DO MARLIM, ENTÃO O CORTE É (0, 1); O p01/p99 DO PRÓPRIO CONJUNTO
# (POR HISTOGRAMA DE 100 000 CAIXAS, SEM CARREGAR MIL TILES DE UMA VEZ) SÓ É MOSTRADO PARA CONFERIR
def writeFormat(path):
    import nbformat
    nb   = nbformat.read(f'{ROOT}/Dataset/dataset_74/Format.ipynb', as_version=4)
    cell = next(cell for cell in nb.cells if 'normalize = Normalization(SCALING).fit(images, getImage)' in cell.source)
    fit  = ["# O GERADOR DO MarlimSynthetic JÁ GRAVA NA ESCALA [0, 1] DO p01/p99 DO MARLIM: O CORTE É O DO BLOCO, (0, 1); O p01/p99 DO CONJUNTO SÓ É MOSTRADO PARA CONFERIR", "def fitBlock(normalize, paths, load):", "    edges = np.linspace(0, 1, 100001)", "    hist  = sum(np.histogram(load(path), edges)[0] for path in paths)", "    cum   = np.cumsum(hist) / hist.sum()", "    print('p01/p99 do conjunto:', edges[np.searchsorted(cum, 0.01)], edges[min(np.searchsorted(cum, 0.99) + 1, len(edges) - 1)])", "    normalize.low, normalize.high = 0.0, 1.0", "    return normalize", "", ""]
    cell.source = '\n'.join(fit) + cell.source.replace('normalize = Normalization(SCALING).fit(images, getImage)', 'normalize = fitBlock(Normalization(SCALING), images, getImage)')
    nbformat.write(nb, path)


# O DataBase.csv DE UM MIX (Dataset/<name>/Format.ipynb JUNTA OS DataBase.csv DAS FONTES) NUMA CÓPIA QUE LÊ UM info PRÓPRIO: O Task/info.json NÃO MUDA
def mix(args):
    from Utils.index import runNotebook
    info = f'{FILES}/format_{args.name}.json'
    json.dump({'dataset': args.name, 'scaling': 'percentile', 'img_size': None}, open(info, 'w'))
    runNotebook(f'{ROOT}/Dataset/{args.name}/Format.ipynb', f'{FILES}/Format_{args.name}_out.ipynb', {'../../Task/info.json': info})
    print(args.name, len(pd.read_csv(f'{ROOT}/Dataset/{args.name}/DataBase.csv')), 'tiles', flush=True)


# UM MIX DE EXPERIMENTO EM files/datasets/<name>: O DataBase.csv É A JUNÇÃO DOS DataBase.csv DAS FONTES, NA ORDEM DADA (O SPLIT DO 1 - Model SORTEIA PELA POSIÇÃO DA LINHA);
# O TREINO APONTA PARA ELE COM --dataset ../MarlimSynthetic/files/datasets/<name>
def join(args):
    folder = f'{FILES}/datasets/{args.name}'
    os.makedirs(folder, exist_ok=True)
    frame  = pd.concat([pd.read_csv(source) for source in args.sources], ignore_index=True)
    frame.to_csv(f'{folder}/DataBase.csv', index=False)
    print(args.name, len(frame), 'tiles', frame.scaling.unique().tolist(), flush=True)


# O TREINO NA RECEITA DO model_1 COM O MESMO NÚMERO DE PASSOS (100 ÉPOCAS DE 200 TILES), E A NOTA NOS BLOCOS
def train(args):
    from Train.index import train as fit, score
    n      = len(pd.read_csv(f'{ROOT}/Dataset/{args.dataset}/DataBase.csv'))
    epochs = args.epochs or max(10, int(round(100 * 200 / (0.909 * n))))
    info   = {'network': args.network, 'dataset': args.dataset, **RECIPE, 'epochs': epochs, 'patience': epochs, 'trial': args.trial, **({'amp': True} if args.amp else {})}
    path   = fit(info, f'{os.path.basename(args.dataset)}_{args.network}_t{args.trial}')
    print(path, json.dumps(score(path)), flush=True)


# OS MODELOS DE files/runs (COM A NOTA EM blocos) LADO A LADO COM A MESMA REDE NO dataset_wu (files/profile/base_dataset_wu.json, MÉDIA DAS SEMENTES): MARLIM, F3_wu E COBERTURA POR FAIXA
def compare(args):
    import glob
    base  = json.load(open(f'{FILES}/profile/base_dataset_wu.json'))
    seeds = {'unet_wu_z': ['model_1', 'model_34', 'model_35'], 'dbrnet_v2': ['model_54', 'model_57', 'model_58']}
    rows  = []

    for path in sorted(glob.glob(f'{FILES}/runs/model_*/info.json'), key=lambda path: int(path.split('model_')[-1].split('/')[0])):
        info = json.load(open(path))

        if 'blocos' not in info:
            continue

        net, blocks = info['processing']['network'], info['blocos']
        rows.append({'modelo': path.split('/')[-2], 'rede': net, 'dataset': info['processing']['dataset'], 'marlim': (blocks['marlim_ajuste'] + blocks['marlim_prova']) / 2, 'f3_wu': blocks['f3_wu']['cldice'], **{f'cob {band}': value['cobertura'] for band, value in blocks['faixas'].items()}})
        wu = [base[name] for name in seeds.get(net, []) if name in base]

        if wu:
            rows.append({'modelo': 'dataset_wu (média)', 'rede': net, 'dataset': 'dataset_wu', 'marlim': np.mean([b['marlim'] for b in wu]), 'f3_wu': np.mean([b['f3_wu'] for b in wu]), **{f'cob {band}': np.mean([b['faixas'][band]['cobertura'] for b in wu]) for band in wu[0]['faixas']}})

    print(pd.DataFrame(rows).round(3).to_string(index=False))


def evaluate(args):
    from Train.index import score
    print(json.dumps(score(args.model)), flush=True)


# O RELATÓRIO DO dataset_marlim (O Report/template.html COM AS FIGURAS, O synthetic.json E AS TABELAS DOS RESULTADOS EMBUTIDOS, NUM ARQUIVO SÓ), EM MarlimSynthetic/REPORT.html
# E NO README.html DO DATASET
def readme(args):
    from Report.index import build
    build([f'{HERE}/REPORT.html'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    steps  = parser.add_subparsers(dest='step', required=True)
    step   = steps.add_parser('perfil')
    step.add_argument('--sources', nargs='+', default=['marlim', 'dataset_wu'])
    step.add_argument('--workers', type=int, default=8)
    step   = steps.add_parser('calibrar')
    step.add_argument('--rounds', type=int, default=12)
    step.add_argument('--per-band', type=int, default=24)
    step.add_argument('--start')
    step.add_argument('--out', default='params')
    step.add_argument('--average', type=int, default=6)
    step.add_argument('--borrao', type=float, nargs=2)    # σ MÍNIMO E MÁXIMO DO BORRÃO LATERAL, FIXOS (SEM ELE A CALIBRAÇÃO CASA A CONTINUIDADE PELO BORRÃO, QUE AMACIA O CORTE DA FALHA)
    step.add_argument('--densidade', type=float, default=1.0)    # MÚLTIPLO DA DENSIDADE DE FALHAS DO MARLIM NO ALVO: COM 2,5 (A DO dataset_wu) A ZONA MÉDIA SOBE (V2a, 04/12)
    step.add_argument('--detector', default='')    # PASTA DE UMA REDE PRONTA PARA CALIBRAR O REJEITO PELA RESPOSTA DELA; DESLIGADO: NO MARLIM O EXCESSO DE RESPOSTA VEM DO QUE O DETECTOR CONFUNDE COM FALHA, NÃO DA VISIBILIDADE (04/12)
    step.add_argument('--workers', type=int, default=8)
    step   = steps.add_parser('realismo')
    step.add_argument('--params', default=f'{FILES}/calibration/params.json')
    step.add_argument('--per-band', type=int, default=32)
    step.add_argument('--seed', type=int, default=777000)
    step.add_argument('--out', default='sintetico')
    step.add_argument('--workers', type=int, default=8)
    step   = steps.add_parser('fidelidade')
    step.add_argument('--params', default=f'{FILES}/calibration/params.json')
    step.add_argument('--per-band', type=int, default=16)
    step.add_argument('--seed', type=int, default=555000)
    step.add_argument('--models', nargs='+', default=['model_1', 'model_54'])
    step   = steps.add_parser('gerar')
    step.add_argument('--name', default='dataset_marlim')
    step.add_argument('--params', default=f'{FILES}/calibration/params.json')
    step.add_argument('--n', type=int, default=1000)
    step.add_argument('--seed', type=int, default=20261205)
    step.add_argument('--fast', action='store_true')
    step.add_argument('--root', default=f'{ROOT}/Dataset')    # files/datasets PARA UM DATASET DE EXPERIMENTO, FORA DO Dataset/
    step.add_argument('--depth', type=float, nargs=2)    # FAIXA DA PROFUNDIDADE DO CENTRO DOS TILES (O depthRange), NO LUGAR DA DO ARQUIVO
    step.add_argument('--regions')    # JSON {região: {n_images, params, depthRange}}: VÁRIAS REGIÕES NUM DATASET SÓ, NO LUGAR DE --params/--n/--depth
    step   = steps.add_parser('mix')
    step.add_argument('--name', default='dataset_marlim_wu')
    step   = steps.add_parser('juntar')
    step.add_argument('--name', required=True)
    step.add_argument('--sources', nargs='+', required=True)
    step   = steps.add_parser('treinar')
    step.add_argument('--dataset', default='dataset_marlim')
    step.add_argument('--network', default='dbrnet_v2')
    step.add_argument('--trial', type=int, default=0)
    step.add_argument('--epochs', type=int)
    step.add_argument('--amp', action='store_true')
    step   = steps.add_parser('comparar')
    step   = steps.add_parser('readme')
    step   = steps.add_parser('nota')
    step.add_argument('--model', required=True)
    args = parser.parse_args()
    {'perfil': profile, 'calibrar': calibrate, 'realismo': realism, 'fidelidade': fidelity, 'gerar': generate, 'mix': mix, 'juntar': join, 'treinar': train, 'nota': evaluate, 'comparar': compare, 'readme': readme}[args.step](args)
