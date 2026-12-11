import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../../..')
sys.path.append(ROOT)
sys.path.append(f'{ROOT}/Model')
from Blocks.index import BlockPredictor, SlidingWindow
from Metrics.ClDice.index import ClDice

OVERLAP = 0.25    # SOBREPOSIÇÃO DA JANELA DESLIZANTE, A DOS NOTEBOOKS DE Blocks/
TOL     = 3.0     # TOLERÂNCIA DO clDice EM AMOSTRAS, A DA NOTA GERAL


# A RESPOSTA DE UMA REDE PRONTA (O DETECTOR) NUM TILE: A FRAÇÃO MARCADA NO 0,5 E O p99 DA PROBABILIDADE; SE AS FALHAS SINTÉTICAS PARECEM COM AS DO MARLIM, O MESMO DETECTOR RESPONDE IGUAL NOS DOIS, SEM O VIÉS DE COMPARAR RÓTULO COM PREDIÇÃO
def respond(probs):
    return {'marcado': float((probs >= 0.5).mean()), 'p99': float(np.percentile(probs, 99))}


# NO MARLIM, A RESPOSTA SAI DO predicted.npy QUE OS NOTEBOOKS DE Blocks/ JÁ GRAVARAM (64 INLINES DO NÚCLEO DE CADA PATCH), NA MESMA GRADE DE TILES DO BlockTiles
def marlimResponse(modelFolder, step=64, size=128):
    rows = []

    for patch in ('1200', '1300', '1400', '2600'):
        probs = np.load(f'{modelFolder}/marlim/patch_{patch}/predicted.npy', mmap_mode='r')

        for z0 in range(0, probs.shape[1] - size + 1, step):
            for x0 in range(0, probs.shape[2] - size + 1, step):
                rows.append({'fonte': f'marlim_{patch}', 'depth': z0 + size // 2, **respond(np.asarray(probs[:, z0:z0 + size, x0:x0 + size]))})

    return pd.DataFrame(rows)


# A PROBABILIDADE DE UMA REDE PRONTA EM CADA TILE (inline, z, xline), PELA JANELA DESLIZANTE DOS BLOCOS; A REDE É SOLTA DEPOIS DO ÚLTIMO
def predictTiles(modelFolder, tiles):
    predictor = BlockPredictor(modelFolder, OVERLAP, skipDone=False)
    predictor.load()
    sliding   = SlidingWindow(predictor.window, tiles[0].shape, OVERLAP)

    for tile in tiles:
        yield sliding.process(predictor.network, tile)

    predictor.reset()


def syntheticResponse(modelFolder, tiles, depths):
    return pd.DataFrame([{'depth': depth, **respond(probs)} for probs, depth in zip(predictTiles(modelFolder, tiles), depths)])


# A FIDELIDADE DO SINTÉTICO ANTES DO TREINO: COBERTURA E ACERTO DE UMA REDE PRONTA NOS TILES ROTULADOS, POR FAIXA, NO ORÇAMENTO IGUAL À FRAÇÃO DO RÓTULO (A RÉGUA DO MARLIM); SE O PERFIL DE DIFICULDADE REPETE O DO BLOCO REAL, O SINTÉTICO TEM O QUE FALTA À REDE
def syntheticScore(modelFolder, tiles, masks, bands):
    probs = list(predictTiles(modelFolder, tiles))
    rows  = []

    for band in sorted(set(bands)):
        pick   = [i for i, b in enumerate(bands) if b == band and masks[i].any()]
        limit  = ClDice.threshold(sum(ClDice.histogram(probs[i]) for i in pick), np.mean([masks[i].mean() for i in pick]))
        metric = ClDice(TOL)

        for i in pick:
            metric.update(probs[i] >= limit, masks[i])

        rows.append({'faixa': band, **{key: round(value, 3) for key, value in metric.metrics().items()}})

    return pd.DataFrame(rows)
