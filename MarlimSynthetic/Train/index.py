import os, sys, re, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
sys.path.append(f'{ROOT}/Synthetic')
from Utils.index import runNotebook, BlockScore, ClDice

RUNS  = os.path.abspath(f'{HERE}/../files/runs')
BANDS = ((0, 450), (450, 650), (650, 850), (850, 1000), (1000, 1150), (1150, 1601))


# TREINO PELO Model/1 - Model.ipynb NUMA CÓPIA QUE LÊ O info DE files/runs E GRAVA O MODELO LÁ (O Task/info.json E O Model/Backup NÃO MUDAM); DEVOLVE A PASTA DO MODELO
def train(info, name, runs=RUNS):
    os.makedirs(runs, exist_ok=True)
    path    = f'{runs}/{name}.json'
    before  = set(getModels(runs))
    replace = {"open('../Task/info.json', 'r')": f"open('{path}', 'r')", "'Backup/'": f"'{runs}/'", "f'Backup/model_": f"f'{runs}/model_", "f'progress.json'": f"f'{runs}/progress.json'"}
    json.dump(info, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=4)
    runNotebook(f'{ROOT}/Model/1 - Model.ipynb', f'{runs}/{name}_out.ipynb', replace)
    trained = sorted(set(getModels(runs)) - before, key=lambda model: int(model.split('_')[1]))

    if not trained:
        raise RuntimeError(f'o treino não gravou modelo: ver {runs}/{name}_out.ipynb')

    return f'{runs}/{trained[-1]}'


def getModels(runs):
    return [name for name in os.listdir(runs) if re.fullmatch(r'model_\d+', name)]


# A NOTA DO REPORT (clDice NO ORÇAMENTO IGUAL NO F3_wu E NOS 4 PATCHES DO MARLIM) E, NO MARLIM, A COBERTURA E O ACERTO POR FAIXA DE PROFUNDIDADE; GRAVA EM blocos DO info.json
def score(modelPath, cache=f'{ROOT}/Synthetic/files/blocks'):
    blocks = BlockScore(cache)
    blocks.setup()
    blocks.update(modelPath)
    result = {**blocks.info(), 'faixas': bands(blocks)}
    info   = json.load(open(f'{modelPath}/info.json', encoding='utf-8'))
    json.dump({**info, 'blocos': result}, open(f'{modelPath}/info.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=4)
    return result


# COBERTURA (FRAÇÃO DO TRAÇO DO ESPECIALISTA ACHADA) E ACERTO (FRAÇÃO DO ESQUELETO PREDITO QUE CAI NO TRAÇO) POR FAIXA, SOMANDO OS 4 PATCHES
def bands(blocks):
    metric = ClDice(blocks.TOL)
    sums   = np.zeros((len(BANDS), 4))

    for patch in blocks.TUNING + blocks.TEST:
        block           = f'marlim_{patch}'
        probs           = np.asarray(blocks.sections[block], np.float32)
        pred            = probs >= blocks.scores[block]['limiar']
        pred[:, :blocks.BORDER] = False
        skelRef, nearRef = blocks.refs[block]
        skelPred, near   = metric.skeleton(pred), metric.near(pred)

        for k, (low, high) in enumerate(BANDS):
            cut      = slice(low, high)
            sums[k] += (near[cut][skelRef[cut]].sum(), skelRef[cut].sum(), nearRef[cut][skelPred[cut]].sum(), skelPred[cut].sum())

    return {f'{low}-{high}': {'cobertura': round(float(s[0] / max(s[1], 1)), 4), 'acerto': round(float(s[2] / max(s[3], 1)), 4)} for (low, high), s in zip(BANDS, sums)}
