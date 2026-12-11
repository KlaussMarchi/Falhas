import os, sys, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))
from Calibration.index import Targets
from Profile.index import BlockTiles, ROOT
from Generator.index import MarlimGenerator

BLUE   = '#2f6f9f'    # O MARLIM REAL, NA COR DO RELATÓRIO
ORANGE = '#b4441f'    # O SINTÉTICO
NAMES  = {'std': 'desvio (log)', 'period': 'período RMS (log)', 'rough': 'aspereza lateral (log)', 'kurt': 'curtose (log)', 'sat': 'saturação', 'trend': 'energia base/topo (log)', 'dip': 'mergulho dos refletores (°)', 'plane': 'plano (1) ou caótico (0)', 'corr': 'continuidade lateral'}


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


# MARLIM REAL, SINTÉTICO DO dataset_marlim ATUAL E dataset_wu LADO A LADO EM CINCO PROFUNDIDADES (z, xline DO TILE REAL NO PATCH 1200). O SINTÉTICO É GERADO NA PROFUNDIDADE DA LINHA, COM OS PARÂMETROS DA REGIÃO DELA, E COM O FUNDO DO MAR NA PROFUNDIDADE DO DO TILE REAL (O GERADOR SORTEIA ENTRE z 170 E 420)
def comparison(path, rows=((384, 1792), (576, 1024), (768, 1024), (1024, 1024), (1344, 1024)), seed=7):
    real  = BlockTiles('marlim')
    wu    = {kind: sorted(glob.glob(f'{ROOT}/Dataset/dataset_wu/{kind}/*.npy')) for kind in ('images', 'masks')}
    picks = np.random.RandomState(seed).choice(len(wu['images']), len(rows), replace=False)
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
        overlay(axes[row, 2], np.load(wu['images'][picks[row]])[64], np.load(wu['masks'][picks[row]])[64])
        axes[row, 1].set_xlabel(f'região {name}', fontsize=12)

    for ax, title in zip(axes[0], ('Marlim real', 'sintético do Marlim', 'dataset_wu (FaultSeg3D)')):
        ax.set_title(title, fontsize=16)

    plt.tight_layout()
    plt.savefig(path, dpi=55)
    plt.close(fig)


# UM TILE ETAPA POR ETAPA, NA ORDEM DO get() DO MarlimGenerator (MESMA SEMENTE, MESMOS SORTEIOS): CADA ETAPA EM (x, y, z) NO TAMANHO DO TILE, A MÁSCARA DAS FALHAS E O RÓTULO
def processSteps(depth=640, seed=15):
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
    volume            = lambda tensor: g.crop(tensor).cpu().numpy()
    return {'column': column.cpu().numpy()[g.margin:g.margin + 128], 'folded': volume(folded), 'model': volume(model), 'mask': volume(mask), 'wave': volume(wave), 'final': final.cpu().numpy(), 'label': label.cpu().numpy()}


# AS ETAPAS NA INLINE CENTRAL (x = 64), COM O z NA VERTICAL; AS QUATRO PRIMEIRAS EM ESCALA PRÓPRIA, A ÚLTIMA NA ESCALA [0, 1] DO MARLIM E COM O RÓTULO EM VERMELHO
def process(path, depth=640, seed=15):
    tile   = processSteps(depth, seed)
    spread = lambda array: array / (np.abs(array).max() + 1e-9) * 0.5 + 0.5
    steps  = [
        (np.tile(tile['column'][:, None], (1, 128)), '1. refletividade: camadas com a força\nda curva de amplitude daquele z'),
        (tile['folded'][64].T, '2. dobra e cisalhamento,\ncom a intensidade daquele z'),
        (tile['model'][64].T, '3. falhas: deslocam as camadas;\nrejeito e mergulho daquele z'),
        (tile['wave'][64].T, '4. wavelet de Ricker com o\nperíodo de cada z (camadas grossas embaixo)'),
        (tile['final'][64].T, '5. arcos de migração, borrão lateral\ne ruído, na escala [0, 1] do Marlim')
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.6))
    axes      = axes.ravel()

    for ax, (array, title) in zip(axes, steps):
        overlay(ax, array if array is steps[-1][0] else spread(array))
        ax.set_title(title, fontsize=14)

    overlay(axes[-1], tile['final'][64].T, tile['label'][64].T)
    axes[-1].set_title('6. o tile pronto, com o rótulo\ndas falhas visíveis (vermelho)', fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=55)
    plt.close(fig)


# AS TRÊS FACES VISÍVEIS DE UM CUBO (x, y, z) COM O z PARA BAIXO, COMO A FIGURA 3D DO WU: O TOPO (z = 0), A FRENTE (y = 0) E O LADO (x NO FIM), COM A MÁSCARA EM VERMELHO
def cube(ax, volume, mask=None, step=2):
    v         = np.asarray(volume, np.float32)[::step, ::step, ::step]
    m         = np.zeros(v.shape, bool) if mask is None else np.asarray(mask)[::step, ::step, ::step] > 0.5
    low, high = np.percentile(v, [1, 99])
    paint     = lambda face, hit: np.where(hit[..., None], (0.85, 0.1, 0.1, 1.0), plt.cm.gray(np.clip((face - low) / (high - low + 1e-9), 0, 1)))
    nx, ny, nz = v.shape
    a, b      = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    c, d      = np.meshgrid(np.arange(nx), np.arange(nz), indexing='ij')
    e, f      = np.meshgrid(np.arange(ny), np.arange(nz), indexing='ij')
    faces     = [(a, b, np.zeros_like(a), paint(v[:, :, 0], m[:, :, 0])), (c, np.zeros_like(c), d, paint(v[:, 0, :], m[:, 0, :])), (np.full_like(e, nx - 1), e, f, paint(v[-1], m[-1]))]

    for x, y, z, colors in faces:
        ax.plot_surface(x, y, z, facecolors=colors, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)

    ax.set_zlim(nz, 0)
    ax.view_init(elev=22, azim=-58)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('x (inline)'); ax.set_ylabel('y (crossline)'); ax.set_zlabel('z')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


# O MESMO TILE DO process EM 3D: AS SEIS ETAPAS DO GERADOR, CADA UMA NUM CUBO DE 128³ (AS FALHAS DA ETAPA 3 E O RÓTULO DA 6 EM VERMELHO)
def process3d(path, depth=640, seed=15):
    tile  = processSteps(depth, seed)
    n     = tile['final'].shape[0]
    steps = [
        (np.broadcast_to(tile['column'][None, None, :], (n, n, n)), None, '1. refletividade: camadas planas,\ncom a força da curva de cada z'),
        (tile['folded'], None, '2. dobra e cisalhamento,\ncom a intensidade de cada z'),
        (tile['model'], tile['mask'], '3. falhas (vermelho): deslocam as\ncamadas; rejeito e mergulho do z'),
        (tile['wave'], None, '4. wavelet de Ricker com o\nperíodo de cada z'),
        (tile['final'], None, '5. arcos, borrão lateral e ruído,\nna escala [0, 1] do Marlim'),
        (tile['final'], tile['label'], '6. o tile pronto, com o rótulo\ndas falhas visíveis')
    ]
    fig = plt.figure(figsize=(18, 11))

    for k, (volume, mask, title) in enumerate(steps, 1):
        ax = fig.add_subplot(2, 3, k, projection='3d')
        cube(ax, volume, mask)
        ax.set_title(title, fontsize=13)

    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)


# OS 14 NÓS NO MARLIM: A INLINE REAL COM A PROFUNDIDADE DE CADA NÓ; O DESVIO E O PERÍODO DOS TILES REAIS E DOS SINTÉTICOS NA PROFUNDIDADE DE CADA UM (O ALVO É A MEDIANA MÓVEL DO MARLIM); E A CURVA DE AMPLITUDE DO GERADOR NOS NÓS, ANTES E DEPOIS DA CALIBRAÇÃO, COM RETA ENTRE DOIS NÓS (O VALOR QUE CADA z DO TILE RECEBE)
def knots(path, real, synthetic, start, params, inline):
    targets = Targets(real)
    marlim  = Targets.transform(real[real['dead'] < 0.5].assign(depth=real['z0'] + 64))
    mine    = Targets.transform(synthetic[synthetic['dead'] < 0.5])
    depths  = MarlimGenerator().depthKnots
    plt.figure(figsize=(20, 8))
    first   = plt.subplot(1, 4, 1)
    plt.imshow(inline, cmap='gray', vmin=0, vmax=1, aspect='auto', extent=(0, inline.shape[1], inline.shape[0], 0))

    for z in depths:
        plt.axhline(z, color=ORANGE, ls='--', lw=1)

    plt.yticks(depths)
    plt.title('Marlim real (patch 1200) e os 14 nós'); plt.xlabel('crossline'); plt.ylabel('profundidade z dos nós (amostra do bloco)')

    for k, (key, label) in enumerate((('std', 'desvio do tile'), ('period', 'período no z (amostras)')), 2):
        plt.subplot(1, 4, k, sharey=first)
        plt.scatter(np.exp(marlim[key]), marlim['depth'], s=4, alpha=0.2, color=BLUE, label='tiles do Marlim')
        plt.plot(np.exp(targets.curves[key]), targets.GRID, color=BLUE, lw=2.5, label='alvo: mediana do Marlim')
        plt.scatter(np.exp(mine[key]), mine['effective'], s=14, color=ORANGE, label='tiles sintéticos (V7)')

        for z in depths:
            plt.axhline(z, color='gray', ls=':', lw=0.6)

        plt.title(f'{label}: Marlim × sintético'); plt.xlabel(label); plt.grid(alpha=0.3); plt.legend(loc='lower right', fontsize=9)

    plt.subplot(1, 4, 4, sharey=first)
    plt.plot(start['ampCurve'], depths, 'o--', color='gray', label='partida (V4)')
    plt.plot(params['ampCurve'], depths, 'o-', color=ORANGE, lw=2, label='calibrada (V5 = V7)')
    plt.title('ampCurve: o valor do parâmetro em cada nó'); plt.xlabel('força dos refletores (antes da wavelet)'); plt.grid(alpha=0.3); plt.legend(loc='lower right', fontsize=9)
    plt.ylim(inline.shape[0], 0)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()


# O ERRO DE CADA RODADA DA CALIBRAÇÃO: A MÉDIA DAS MEDIDAS E CADA UMA (|MEDIANA SINTÉTICA − MEDIANA DO MARLIM| EM IQR DO MARLIM, MÉDIA DAS 6 FAIXAS)
def calibrationHistory(path, history):
    errors = pd.DataFrame([{key[5:]: value for key, value in row.items() if key.startswith('erro_')} for row in history])
    plt.figure(figsize=(17, 5))
    plt.subplot(1, 2, 1)
    plt.plot([row['erro'] for row in history], 'o-', color=ORANGE, lw=2)
    plt.title('erro médio de cada rodada'); plt.xlabel('rodada'); plt.ylabel('erro (IQR do Marlim)'); plt.grid(alpha=0.3)
    plt.subplot(1, 2, 2)

    for key in ('std', 'period', 'rough', 'dip', 'plane', 'kurt', 'density'):
        plt.plot(errors[key], marker='.', label=NAMES.get(key, 'densidade de falhas (log da razão)'))

    plt.title('erro de cada medida'); plt.xlabel('rodada'); plt.ylabel('erro'); plt.grid(alpha=0.3); plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()
