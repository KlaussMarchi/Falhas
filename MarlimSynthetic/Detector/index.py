import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
sys.path.append(ROOT)
sys.path.append(f'{ROOT}/Model')
from Blocks.index import BlockPredictor, SlidingWindow

MARLIM = f'{ROOT}/Blocks/Marlim/files'


# A RESPOSTA DE UMA REDE PRONTA (O DETECTOR) NUM TILE: A FRAÇÃO MARCADA NO 0,5 E O p99 DA PROBABILIDADE; SE AS FALHAS SINTÉTICAS PARECEM COM AS DO MARLIM, O MESMO DETECTOR
# RESPONDE IGUAL NOS DOIS, SEM O VIÉS DE COMPARAR RÓTULO COM PREDIÇÃO
def respond(probs):
    return {'marcado': float((probs >= 0.5).mean()), 'p99': float(np.percentile(probs, 99))}


# NO MARLIM, A RESPOSTA SAI DO predicted.npy QUE OS NOTEBOOKS DE Blocks/ JÁ GRAVARAM (64 INLINES DO NÚCLEO DE CADA PATCH), NA MESMA GRADE DE TILES DO MarlimTiles
def marlimResponse(modelFolder, step=64, size=128):
    rows = []

    for patch in ('1200', '1300', '1400', '2600'):
        probs = np.load(f'{modelFolder}/marlim/patch_{patch}/predicted.npy', mmap_mode='r')

        for z0 in range(0, probs.shape[1] - size + 1, step):
            for x0 in range(0, probs.shape[2] - size + 1, step):
                rows.append({'fonte': f'marlim_{patch}', 'depth': z0 + size // 2, **respond(np.asarray(probs[:, z0:z0 + size, x0:x0 + size]))})

    return pd.DataFrame(rows)


# NO SINTÉTICO, A REDE RODA EM CADA TILE (inline, z, xline) PELA JANELA DESLIZANTE DOS BLOCOS
def syntheticResponse(modelFolder, tiles, depths):
    predictor = BlockPredictor(modelFolder, 0.25, skipDone=False)
    predictor.load()
    sliding   = SlidingWindow(predictor.window, tiles[0].shape, 0.25)
    rows      = [{'depth': depth, **respond(sliding.process(predictor.network, tile))} for tile, depth in zip(tiles, depths)]
    predictor.reset()
    return pd.DataFrame(rows)


# A FIDELIDADE DO SINTÉTICO ANTES DO TREINO: COBERTURA E ACERTO DE UMA REDE PRONTA NOS TILES ROTULADOS, POR FAIXA, NO ORÇAMENTO IGUAL À FRAÇÃO DO RÓTULO (A RÉGUA DO
# MARLIM); SE O PERFIL DE DIFICULDADE REPETE O DO BLOCO REAL, O SINTÉTICO TEM O QUE FALTA À REDE
def syntheticScore(modelFolder, tiles, masks, bands):
    from Metrics.ClDice.index import ClDice
    predictor = BlockPredictor(modelFolder, 0.25, skipDone=False)
    predictor.load()
    sliding   = SlidingWindow(predictor.window, tiles[0].shape, 0.25)
    probs     = [sliding.process(predictor.network, tile) for tile in tiles]
    predictor.reset()
    rows      = []

    for band in sorted(set(bands)):
        pick   = [i for i, b in enumerate(bands) if b == band and masks[i].any()]
        limit  = ClDice.threshold(sum(ClDice.histogram(probs[i]) for i in pick), np.mean([masks[i].mean() for i in pick]))
        metric = ClDice(3.0)

        for i in pick:
            metric.update(probs[i] >= limit, masks[i])

        rows.append({'faixa': band, **{key: round(value, 3) for key, value in metric.metrics().items()}})

    return pd.DataFrame(rows)
