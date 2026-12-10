import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))
from Calibration.index import Targets
from Profile.index import BlockTiles, ROOT

NAMES = {'std': 'desvio (log)', 'period': 'período RMS (log)', 'rough': 'aspereza lateral (log)', 'kurt': 'curtose (log)', 'sat': 'saturação', 'trend': 'energia base/topo (log)', 'dip': 'mergulho dos refletores (°)', 'plane': 'plano (1) ou caótico (0)', 'corr': 'continuidade lateral'}


# CAIXAS POR FAIXA DE PROFUNDIDADE, UMA POR MEDIDA: MARLIM, CADA DATASET SINTÉTICO E O dataset_wu (QUE NÃO TEM PROFUNDIDADE: A MESMA CAIXA EM TODAS AS FAIXAS)
def profileBoxes(real, others, path):
    real   = Targets.transform(real[real['dead'] < 0.5].assign(depth=real['z0'] + 64))
    others = {name: Targets.transform(frame[frame['dead'] < 0.5]) for name, frame in others.items()}
    colors = ['#1f77b4', '#d62728', '#7f7f7f', '#2ca02c']
    fig, axes = plt.subplots(3, 3, figsize=(24, 15))

    for ax, (key, title) in zip(axes.ravel(), NAMES.items()):
        groups = [('Marlim', real)] + list(others.items())

        for k, (name, frame) in enumerate(groups):
            bands = Targets.band(frame['depth'].to_numpy()) if 'depth' in frame else None
            data  = [frame[key][bands == b].dropna() if bands is not None else frame[key].dropna() for b in range(len(Targets.BANDS))]
            box   = ax.boxplot(data, positions=np.arange(len(Targets.BANDS)) + (k - (len(groups) - 1) / 2) * 0.2, widths=0.17, patch_artist=True, showfliers=False)

            for patch in box['boxes']:
                patch.set_facecolor(colors[k])
                patch.set_alpha(0.6)

            ax.plot([], [], color=colors[k], lw=8, alpha=0.6, label=name)

        ax.set_xticks(range(len(Targets.BANDS)), [f'{low}-{high}' for low, high in Targets.BANDS])
        ax.set_title(title)
        ax.set_xlabel('profundidade do centro do tile (z)')

    axes[0, 0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)


# A INLINE CENTRAL DE TILES REAIS E SINTÉTICOS NA MESMA FAIXA, LADO A LADO, COM O RÓTULO DO SINTÉTICO EM VERMELHO EMBAIXO
def sideBySide(synthetic, path, perBand=3, seed=0):
    rng   = np.random.RandomState(seed)
    real  = BlockTiles('marlim')
    items = list(real)
    fig, axes = plt.subplots(len(Targets.BANDS), 2 * perBand, figsize=(4 * 2 * perBand, 4 * len(Targets.BANDS)))

    for b, (low, high) in enumerate(Targets.BANDS):
        options = [(meta, key) for meta, key in items if low <= meta['z0'] + 64 < high]
        picks   = [options[i] for i in rng.choice(len(options), perBand, replace=False)]
        mine    = [tile for tile in synthetic if low <= tile['depth'] < high][:perBand]

        for k, (meta, key) in enumerate(picks):
            axes[b, k].imshow(real.load(key)[64], cmap='gray', vmin=0, vmax=1)
            axes[b, k].set_title(f"{meta['fonte']} z {meta['z0']}–{meta['z0'] + 128}")

        for k, tile in enumerate(mine):
            ax = axes[b, perBand + k]
            ax.imshow(tile['image'][64], cmap='gray', vmin=0, vmax=1)
            yy, xx = np.nonzero(tile['mask'][64])
            ax.scatter(xx, yy, s=0.3, c='red', alpha=0.35)
            ax.set_title(f'sintético z {tile["depth"]:.0f}')

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(path, dpi=55)
    plt.close(fig)


# O GERADOR COM OS PARÂMETROS DA REGIÃO DO dataset_marlim ATUAL QUE COBRE A PROFUNDIDADE depth, COM O CENTRO DO TILE CRAVADO NELA
def regionGenerator(depth):
    from Generator.index import MarlimGenerator
    regions = json.load(open(f'{ROOT}/Dataset/dataset_marlim/synthetic.json'))['regions']
    name    = min(regions, key=lambda key: 0 if regions[key]['params']['depthRange'][0] <= depth <= regions[key]['params']['depthRange'][1] else min(abs(depth - v) for v in regions[key]['params']['depthRange']))
    g       = MarlimGenerator()
    g.set({**regions[name]['params'], 'depthRange': (depth, depth), 'depthJitter': 0.0})
    return g, name


# A INLINE CENTRAL COM O z NA VERTICAL: OS TILES DO GERADOR SAEM (x, y, z), OS DO DATASET (x, z, y) E OS DO BLOCO (inline, z, xline)
def overlay(ax, image, mask=None):
    ax.imshow(image, cmap='gray', vmin=0, vmax=1)
    if mask is not None and mask.any():
        ax.imshow(np.ma.masked_where(mask < 0.5, mask), cmap=matplotlib.colors.ListedColormap(['red']), alpha=0.55, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])


# MARLIM REAL, SINTÉTICO DO dataset_marlim ATUAL E dataset_wu LADO A LADO EM CINCO PROFUNDIDADES (z, xline DO TILE REAL NO PATCH 1200). O SINTÉTICO É GERADO NA PROFUNDIDADE DA
# LINHA, COM OS PARÂMETROS DA REGIÃO DELA, E COM O FUNDO DO MAR NA PROFUNDIDADE DO DO TILE REAL (O GERADOR SORTEIA ENTRE z 170 E 420)
def comparison(path, rows=((384, 1792), (576, 1024), (768, 1024), (1024, 1024), (1344, 1024)), seed=7):
    real  = BlockTiles('marlim')
    wu    = pd.read_csv(f'{ROOT}/Dataset/dataset_wu/DataBase.csv')
    picks = np.random.RandomState(seed).choice(len(wu), len(rows), replace=False)
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 4.6 * len(rows)))

    for row, (depth, x0) in enumerate(rows):
        tile  = real.load(next(key for meta, key in real if meta['fonte'] == 'marlim_1200' and meta['z0'] == depth - 64 and meta['x0'] == x0))[64]
        water = int(np.argmax(tile.std(axis=1) > 0.01))    # LINHAS DE ÁGUA NO TOPO DO TILE REAL (A ÁGUA TEM DESVIO ~2e-4 NA LATERAL)
        overlay(axes[row, 0], tile)
        axes[row, 0].set_ylabel(f'z {depth - 64}–{depth + 64}', fontsize=14)
        g, name = regionGenerator(depth)
        g.seafloorRange = (depth - 64 + water,) * 2 if water else (170, 200)
        np.random.seed(seed + row)
        image, mask = g.get()
        overlay(axes[row, 1], image[64].T, mask[64].T)
        overlay(axes[row, 2], np.load(wu.img_path[picks[row]])[64], np.load(wu.mask_path[picks[row]])[64])
        axes[row, 1].set_xlabel(f'região {name}', fontsize=12)

    for ax, title in zip(axes[0], ('Marlim real', 'sintético do Marlim', 'dataset_wu (FaultSeg3D)')):
        ax.set_title(title, fontsize=16)

    plt.tight_layout()
    plt.savefig(path, dpi=55)
    plt.close(fig)


# UM TILE ETAPA POR ETAPA, NA ORDEM DO get() DO MarlimGenerator (MESMA SEMENTE, MESMOS SORTEIOS): REFLETIVIDADE, DOBRA, FALHAS, WAVELET E O TILE FINAL
def process(path, depth=640, seed=15):
    g, _ = regionGenerator(depth)
    np.random.seed(seed)
    g.drawColumn()
    frequency         = 1 / (g.period[g.nz // 2] * g.waveletDt)
    column            = g.tensor(g.genReflectivity())
    folded            = g.applyGainField(g.applyShearing(g.applyFolding(g.applyLenses(column))))
    model, mask       = g.applyFaulting(g.applyBodies(folded), frequency)
    model, mask, rock = g.applyColumn(model, mask)
    wave              = g.applyWavelet(model)
    image             = g.applyNoise(g.applyLateral(g.applyArcs(wave)))
    final             = (g.CENTER + g.crop(image * rock)).clamp(0, 1)
    label             = g.crop(g.applyLabelEnergy(wave, mask))
    show              = lambda volume: g.crop(volume)[64].T.cpu().numpy()
    spread            = lambda array: array / (np.abs(array).max() + 1e-9) * 0.5 + 0.5
    steps = [(np.tile(column.cpu().numpy()[g.margin:g.margin + 128, None], (1, 128)), '1. refletividade: camadas com a força\nda curva de amplitude daquele z'),
             (show(folded), '2. dobra e cisalhamento,\ncom a intensidade daquele z'),
             (show(model), '3. falhas: deslocam as camadas;\nrejeito e mergulho daquele z'),
             (show(wave), '4. wavelet de Ricker com o\nperíodo de cada z (camadas grossas embaixo)'),
             (final[64].T.cpu().numpy(), '5. arcos de migração, borrão lateral\ne ruído, na escala [0, 1] do Marlim')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.6))
    axes      = axes.ravel()

    for ax, (array, title) in zip(axes, steps):
        overlay(ax, array if array is steps[-1][0] else spread(array))
        ax.set_title(title, fontsize=14)

    overlay(axes[-1], final[64].T.cpu().numpy(), label[64].T.cpu().numpy())
    axes[-1].set_title('6. o tile pronto, com o rótulo\ndas falhas visíveis (vermelho)', fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=55)
    plt.close(fig)
