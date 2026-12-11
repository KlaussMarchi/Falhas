import os, glob
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))


# O PERFIL DE UM TILE (inline, z, xline) NA ESCALA [0, 1] QUE A REDE RECEBE: AS MESMAS CONTAS PARA O MARLIM E PARA QUALQUER DATASET
class TileProfile:
    SIGMA   = 3.0     # SUAVIZAÇÃO DO TENSOR DE ESTRUTURA E DA ENERGIA LOCAL
    LIVE    = 1e-6    # VARIÂNCIA LOCAL (ESCALA [0, 1]) ABAIXO DA QUAL O VOXEL É ÁGUA: NO MARLIM ELA VALE 0,5026 CRAVADO, E O FUNDO MAIS FRACO TEM ~1e-5
    STEP    = 4       # PASSO DA AMOSTRA DE VOXELS ONDE O TENSOR É DECOMPOSTO
    KEYS    = ('std', 'sat', 'kurt', 'dead', 'period', 'peak', 'trend', 'dip', 'dip90', 'plane', 'corr', 'rough')

    # O CENTRO É A MÉDIA DA PARTE VIVA (A ÁGUA FICA FORA DELA); UM TILE QUASE TODO ÁGUA SÓ TEM A FRAÇÃO MORTA, O RESTO FICA nan
    def __call__(self, tile):
        tile  = np.asarray(tile, np.float32)
        mean  = ndi.gaussian_filter(tile, self.SIGMA)
        live  = ndi.gaussian_filter(tile ** 2, self.SIGMA) - mean ** 2 > self.LIVE
        dead  = float(1 - live.mean())

        if live.mean() < 0.01:
            return {**dict.fromkeys(self.KEYS, np.nan), 'dead': dead}

        a     = tile - tile[live].mean()
        power = (a ** 2).mean() + 1e-12
        return {'std': float(a.std()), 'sat': float(((tile <= 0.002) | (tile >= 0.998)).mean()), 'kurt': float((a ** 4).mean() / power ** 2), 'dead': dead, **self.spectrum(a, live), **self.structure(a, live), **self.lateral(a, power)}

    # PERÍODO RMS NO z (RAZÃO DE ENERGIA ENTRE A DERIVADA E O SINAL, COMO O LocalPeriod DA dbrnet_v2), PERÍODO DE PICO DO ESPECTRO MÉDIO E A TENDÊNCIA DE ENERGIA DO TOPO PARA A BASE
    def spectrum(self, a, live):
        slope  = np.zeros_like(a)
        slope[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2
        rms    = 2 * np.pi / np.sqrt((slope[live] ** 2).sum() / ((a[live] ** 2).sum() + 1e-12) + 1e-12)
        traces = a.transpose(0, 2, 1).reshape(-1, a.shape[1])[live.transpose(0, 2, 1).reshape(-1, a.shape[1]).mean(1) > 0.5]
        traces = traces - traces.mean(1, keepdims=True)
        power  = (np.abs(np.fft.rfft(traces * np.hanning(a.shape[1]), n=512)) ** 2).mean(0) if len(traces) else np.ones(257)
        freq   = np.fft.rfftfreq(512)
        band   = (freq >= 1 / 64) & (freq <= 1 / 4)
        half   = a.shape[1] // 2
        trend  = np.log(((a[:, half:] ** 2).mean() + 1e-9) / ((a[:, :half] ** 2).mean() + 1e-9))
        return {'period': float(rms), 'peak': float(1 / freq[band][np.argmax(power[band])]), 'trend': float(trend)}

    # TENSOR DE ESTRUTURA 3D: A NORMAL DO REFLETOR DÁ O MERGULHO (GRAUS, EM AMOSTRAS) E A DIFERENÇA DOS AUTOVALORES DÁ O QUANTO ELE É PLANO (1) OU CAÓTICO (0)
    def structure(self, a, live):
        grads  = np.gradient(a)
        pick   = (slice(None, None, self.STEP),) * 3
        tensor = np.stack([np.stack([ndi.gaussian_filter(gi * gj, self.SIGMA)[pick] for gj in grads], -1) for gi in grads], -2)
        keep   = live[pick]

        if keep.sum() < 16:
            return {'dip': 0.0, 'dip90': 0.0, 'plane': 0.0}

        values, vectors = np.linalg.eigh(tensor[keep])
        normal = vectors[:, :, -1]
        dip    = np.degrees(np.arccos(np.clip(np.abs(normal[:, 1]), 0, 1)))
        plane  = (values[:, -1] - values[:, -2]) / (values[:, -1] + 1e-12)
        return {'dip': float(np.median(dip)), 'dip90': float(np.percentile(dip, 90)), 'plane': float(np.mean(plane))}

    # CONTINUIDADE LATERAL (CORRELAÇÃO ENTRE TRAÇOS VIZINHOS NOS DOIS EIXOS) E A ASPEREZA (ENERGIA DA SEGUNDA DIFERENÇA LATERAL SOBRE A DO SINAL)
    def lateral(self, a, power):
        corr  = [(a[s1] * a[s2]).sum() / np.sqrt((a[s1] ** 2).sum() * (a[s2] ** 2).sum() + 1e-12) for s1, s2 in (((slice(1, None),), (slice(None, -1),)), ((Ellipsis, slice(1, None)), (Ellipsis, slice(None, -1))))]
        rough = ((a[2:] - 2 * a[1:-1] + a[:-2]) ** 2).mean() + ((a[..., 2:] - 2 * a[..., 1:-1] + a[..., :-2]) ** 2).mean()
        return {'corr': float(np.mean(corr)), 'rough': float(rough / (2 * power))}


# OS VOLUMES EM CACHE DE CADA BLOCO, (inline, z, xline) NA ESCALA [0, 1] DO p01/p99 DO BLOCO: OS 4 PATCHES DO MARLIM (128 INLINES REAIS CADA) E O F3 (O RECORTE DO ARTIGO DO WU, 512 × 128 × 384)
BLOCKS = {'marlim': {f'marlim_{patch}': f'{ROOT}/Blocks/Marlim/files/cache/volume_{patch}_ctx32.npy' for patch in ('1200', '1300', '1400', '2600')}, 'f3': {'f3': f'{ROOT}/Blocks/f3/files/cache/volume.npy'}}


# OS TILES DE size³ DE UM BLOCO, CORTADOS DOS VOLUMES EM CACHE NUMA GRADE DE PASSO step NO z E NO xline E SEM SOBREPOSIÇÃO NAS INLINES; CADA UM COM A FONTE E A ORIGEM
class BlockTiles:
    def __init__(self, block, step=64, size=128):
        self.volumes = BLOCKS[block]
        self.step    = step
        self.size    = size

    def __iter__(self):
        for name, path in self.volumes.items():
            shape = np.load(path, mmap_mode='r').shape

            for i0 in range(0, shape[0] - self.size + 1, self.size):
                for z0 in range(0, shape[1] - self.size + 1, self.step):
                    for x0 in range(0, shape[2] - self.size + 1, self.step):
                        yield {'fonte': name, 'i0': i0, 'z0': z0, 'x0': x0}, (path, i0, z0, x0)

    def load(self, key):
        path, i0, z0, x0 = key
        return np.asarray(np.load(path, mmap_mode='r')[i0:i0 + self.size, z0:z0 + self.size, x0:x0 + self.size])


# OS TILES DE UM DATASET (images/ DO Format, JÁ NA ESCALA QUE A REDE RECEBE), NA ORDEM DOS ARQUIVOS; limit PEGA SÓ OS PRIMEIROS
class DatasetTiles:
    def __init__(self, dataset, limit=None):
        self.dataset = dataset
        self.paths   = sorted(glob.glob(f'{ROOT}/Dataset/{dataset}/images/*.npy'))[:limit]

    def __iter__(self):
        for path in self.paths:
            yield {'fonte': self.dataset, 'z0': -1, 'x0': -1, 'arquivo': os.path.basename(path)}, path

    def load(self, key):
        return np.load(key)


def profileOne(job):
    tiles, (meta, key) = job
    return {**meta, **TileProfile()(tiles.load(key))}


# O PERFIL DE TODOS OS TILES DE UMA FONTE, EM PARALELO NA CPU
def profileTiles(tiles, workers=8):
    with Pool(workers) as pool:
        return pd.DataFrame(pool.map(profileOne, [(tiles, item) for item in tiles], chunksize=4))
