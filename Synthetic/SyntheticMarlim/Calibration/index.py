import os, sys, json, copy
import numpy as np
import pandas as pd
import multiprocessing as mp
import scipy.ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))
from Profile.index import TileProfile
from Generator.index import MarlimGenerator


# O ALVO DA CALIBRAÇÃO: A MEDIANA DE CADA MEDIDA DOS TILES DO MARLIM (MENOS DE METADE EM ÁGUA) EM FUNÇÃO DA PROFUNDIDADE (JANELA DE ±64 EM VOLTA DE CADA PONTO DA GRADE) E, PARA O ERRO RELATADO, A MEDIANA E O IQR POR FAIXA; AS MEDIDAS DE ESCALA ENTRAM EM LOG
class Targets:
    DEPTH   = (64, 1536)    # ONDE O CENTRO DE UM TILE DE 128 CABE NO BLOCO
    BANDS   = ((0, 450), (450, 650), (650, 850), (850, 1000), (1000, 1150), (1150, 1601))
    LOG     = ('std', 'period', 'rough', 'kurt')
    FLOOR   = {'std': 0.1, 'period': 0.1, 'rough': 0.1, 'kurt': 0.1, 'sat': 0.01, 'trend': 0.2, 'dip': 2.0, 'dip90': 2.0, 'plane': 0.02, 'corr': 0.003}    # MENOR IQR NO ERRO: NA FAIXA RASA O PERÍODO QUASE NÃO VARIA E O ERRO EXPLODIRIA
    DENSITY = (0.25, 0.57, 1.27, 0.92, 0.46, 0.14)    # FALHAS QUE CRUZAM CADA LINHA z DA INLINE, POR 128 TRAÇOS DE ROCHA: O MAIOR ENTRE O ESPECIALISTA E A MÉDIA DOS DETECTORES (03/12; NA FAIXA RASA SÓ ABAIXO DO FUNDO DO MAR, 04/12); NO FUNDO O ESPECIALISTA, PORQUE OS DETECTORES SÃO CEGOS LÁ
    GRID    = np.arange(64, 1537, 16)

    def __init__(self, profile, response=None):
        real        = self.transform(profile[profile.dead < 0.5].assign(depth=profile.z0 + 64))
        self.median = self.table(real, 'median')
        self.spread = self.table(real, 'iqr')
        self.curves = {key: np.array([real[key][np.abs(real.depth - z) <= 64].median() for z in self.GRID]) for key in TileProfile.KEYS}

        if response is not None:
            self.curves['marcado'] = np.array([response['marcado'][np.abs(response['depth'] - z) <= 64].median() for z in self.GRID])
            self.response = response.assign(faixa=self.band(response['depth'].to_numpy())).groupby('faixa')['marcado'].median()

    @classmethod
    def transform(cls, frame):
        return frame.assign(**{key: np.log(frame[key]) for key in cls.LOG})

    def at(self, key, depth):
        return np.interp(depth, self.GRID, self.curves[key])

    def density(self, depth):
        return np.interp(depth, [(low + high) / 2 for low, high in self.BANDS], self.DENSITY)

    @classmethod
    def band(cls, depth):
        return np.searchsorted([high for _, high in cls.BANDS], depth, side='right').clip(0, len(cls.BANDS) - 1)

    # UMA LINHA POR FAIXA, UMA COLUNA POR MEDIDA, DE UM frame JÁ TRANSFORMADO
    def table(self, frame, kind):
        groups = frame.assign(faixa=self.band(frame.depth.to_numpy())).groupby('faixa')[list(TileProfile.KEYS)]
        return groups.median() if kind == 'median' else groups.quantile(0.75) - groups.quantile(0.25)


def profileArray(tile):
    return TileProfile()(np.transpose(tile, (0, 2, 1)))


# UM TILE DO GERADOR COM O CENTRO SORTEADO NA FAIXA band (CORTADA AO QUE CABE NO BLOCO), NA SEMENTE seed; DEVOLVE A CÓPIA DO GERADOR, QUE GUARDA A COLUNA SORTEADA
def bandTile(generator, band, seed):
    copyOf = copy.copy(generator)
    copyOf.depthRange = (max(band[0], Targets.DEPTH[0]), min(band[1], Targets.DEPTH[1]))
    np.random.seed(seed)
    image, mask = copyOf.get()
    return copyOf, image, mask


# FALHAS DO RÓTULO QUE CRUZAM CADA LINHA z DAS SEÇÕES DE x CONSTANTE (A INLINE), POR 128 TRAÇOS DE ROCHA: SÓ CONTAM OS TRAÇOS ABAIXO DO FUNDO DO MAR (A IMAGEM SAI DO CENTRO 0,5026), PORQUE NA FAIXA RASA A ÁGUA BAIXAVA A MEDIDA E A CALIBRAÇÃO ENCHIA O RASO DE FALHAS; UMA LINHA A CADA 4 E UMA SEÇÃO A CADA 16
def crossings(mask, image):
    rows = []

    for i in range(0, mask.shape[0], 16):
        live  = np.abs(image[i] - MarlimGenerator.CENTER) > 1e-3
        below = np.arange(mask.shape[2])[None, :] >= np.argmax(live, axis=1)[:, None] + 5
        rows += [ndi.label(mask[i, :, z] & below[:, z])[1] * 128 / below[:, z].sum() for z in range(0, mask.shape[2], 4) if below[:, z].sum() >= 32]

    return float(np.mean(rows)) if rows else np.nan    # TILE SEM ROCHA (SÓ ÁGUA) NÃO TEM MEDIDA: SAI DA CONTA EM VEZ DE PUXAR A CURVA PARA CIMA


# CASAMENTO DE MEDIDAS POR PROFUNDIDADE: TILES COM AS MESMAS SEMENTES EM TODA RODADA, CADA UM COMPARADO COM O MARLIM NA PROFUNDIDADE EFETIVA DELE (CENTRO + DESLOCAMENTO); CADA NÓ ANDA PELA MÉDIA DOS RESÍDUOS PONDERADA PELO PESO DELE NO TILE
class Calibration:
    STEP   = (0.67, 1.5)    # MAIOR CORREÇÃO MULTIPLICATIVA POR RODADA
    DAMP   = 0.7            # FRAÇÃO DO RESÍDUO MÉDIO (EM LOG) APLICADA POR RODADA
    RULES  = {'ampCurve': 'std', 'periodCurve': 'period', 'noiseCurve': 'rough', 'foldCurve': 'dip', 'arcCurve': 'plane', 'tailCurve': 'kurt', 'faultCurve': 'density', 'throwCurve': 'marcado'}
    LIMITS = {'ampCurve': (0.003, 1.0), 'periodCurve': (3.0, 60.0), 'noiseCurve': (0.005, 1.0), 'foldCurve': (0.05, 2.0), 'arcCurve': (0.02, 1.0), 'tailCurve': (2.5, 60.0), 'faultCurve': (0.05, 2.0), 'throwCurve': (0.2, 3.0)}    # ARCOS ATÉ O DESVIO DO REFLETOR (ACIMA DISSO A FALHA ROTULADA FICARIA INVISÍVEL NO FUNDO); DOBRA ATÉ 2× (ACIMA DISSO O FUNDO GANHAVA DOBRAS EM GANCHO, 04/12)

    def __init__(self, targets, params=None, perBand=16, seed=20261204, device=None, workers=8, detector=None, density=1.0, blur=None):
        self.targets   = targets
        self.perBand   = perBand
        self.seed      = seed
        self.workers   = workers
        self.detector  = detector
        self.density   = density
        self.blur      = blur
        self.generator = MarlimGenerator()
        self.generator.set({**(params or {}), 'fast': True, **({'device': device} if device else {}), **({'lateralSigma': tuple(blur)} if blur else {})})
        self.history   = []

    def params(self):
        keys = (*self.RULES, 'ampJitterCurve', 'periodJitter', 'noiseJitter', 'lateralSigma')
        return {key: [round(float(v), 4) for v in getattr(self.generator, key)] if np.ndim(getattr(self.generator, key)) else round(float(getattr(self.generator, key)), 4) for key in keys}

    # perBand TILES POR FAIXA, COM O CENTRO SORTEADO DENTRO DELA; O TILE i TEM SEMPRE A MESMA SEMENTE
    def generate(self):
        tiles, rows = [], []

        for i in range(self.perBand * len(Targets.BANDS)):
            generator, image, mask = bandTile(self.generator, Targets.BANDS[i % len(Targets.BANDS)], self.seed + i)
            center = generator.zBlock[generator.nz // 2]
            tiles.append(image)
            rows.append({'depth': center, 'effective': center + generator.shift, 'density': crossings(mask, image)})

        return tiles, pd.DataFrame(rows)

    # O PERFIL EM PARALELO: CADA PROCESSO DO POOL COM UMA THREAD DE BLAS (AS VARIÁVEIS VALEM PARA OS FILHOS, O GERADOR SEGUE COM AS DELE)
    def profile(self, tiles, rows):
        os.environ.update({name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})

        with mp.get_context('spawn').Pool(self.workers) as pool:
            frame = pd.DataFrame(pool.map(profileArray, tiles, chunksize=2))

        if self.detector:
            from Detector.index import syntheticResponse
            rows = rows.assign(marcado=syntheticResponse(self.detector, [np.transpose(tile, (0, 2, 1)) for tile in tiles], rows['depth'])['marcado'].to_numpy())

        return pd.concat([frame, rows], axis=1)

    # UMA RODADA: MEDE, GUARDA O ERRO (|DIFERENÇA| DAS MEDIANAS POR FAIXA EM IQR DO MARLIM, E O LOG DA RAZÃO NA DENSIDADE) E CORRIGE
    def step(self):
        frame  = self.profile(*self.generate())
        live   = Targets.transform(frame[frame['dead'] < 0.5])
        keys   = list(Targets.FLOOR)
        median = self.targets.table(live, 'median')
        error  = ((median[keys] - self.targets.median[keys]).abs() / self.targets.spread[keys].clip(lower=pd.Series(Targets.FLOOR), axis=1)).mean()
        dense  = frame.assign(faixa=self.targets.band(frame['depth'].to_numpy())).groupby('faixa')['density'].mean()
        error['density'] = float(np.abs(np.log((dense + 0.02) / (self.density * np.array(self.targets.DENSITY)[dense.index] + 0.02))).mean())

        if self.detector:
            response          = frame.assign(faixa=self.targets.band(frame['depth'].to_numpy())).groupby('faixa')['marcado'].median()
            error['resposta'] = float(np.abs(np.log((response + 0.002) / (self.targets.response[response.index] + 0.002))).mean())

        self.history.append({'erro': round(float(error.mean()), 4), **{f'erro_{key}': round(float(value), 3) for key, value in error.items()}, 'params': self.params()})
        self.correct(frame, live)
        return frame

    # O PESO DE CADA NÓ EM CADA TILE: A MÉDIA DA INTERPOLAÇÃO LINEAR NAS 128 AMOSTRAS DA JANELA (EM PASSOS DE 8), NA PROFUNDIDADE EFETIVA
    def weights(self, effective):
        knots = np.array(self.generator.depthKnots, float)
        z     = np.asarray(effective)[:, None] + np.arange(-64, 64, 8)[None, :]
        return np.stack([np.interp(z, knots, np.eye(len(knots))[k]).mean(1) for k in range(len(knots))], 1)

    # O RESÍDUO (EM LOG) DE CADA TILE NA MEDIDA QUE GOVERNA A CURVA: POSITIVO QUANDO O NÓ TEM DE SUBIR
    def residual(self, name, frame, live):
        t, key = self.targets, self.RULES[name]

        if name == 'faultCurve':
            return np.log(self.density * t.density(frame['effective']) + 0.02) - np.log(frame['density'] + 0.02)

        if name == 'throwCurve':
            return np.log(t.at('marcado', frame['effective']) + 0.002) - np.log(frame['marcado'] + 0.002)

        target = t.at(key, live['effective'])

        if name == 'foldCurve':
            return np.log(target) - np.log(live['dip'])

        if name == 'arcCurve':
            return np.log(1 - target) - np.log(1 - live['plane'])

        if name == 'tailCurve':
            return np.log(np.maximum(np.exp(live['kurt']) - 3, 0.05)) - np.log(np.maximum(np.exp(target) - 3, 0.05))

        return target - live[key]

    # O PASSO DE UMA CURVA, NÓ A NÓ: O PESO DO NÓ NOS TILES, O RESÍDUO MÉDIO PONDERADO POR ESSE PESO, ELE SUAVIZADO COM OS VIZINHOS, O FATOR LIMITADO E O VALOR ANTES E DEPOIS
    def move(self, name, frame, live):
        g      = self.generator
        rows   = frame if name in ('faultCurve', 'throwCurve') else live
        r      = np.asarray(self.residual(name, frame, live), float)
        w      = self.weights(rows['effective'])
        ok     = np.isfinite(r)
        total  = w[ok].sum(0)
        mean   = np.where(total > 0.5, (w[ok] * r[ok, None]).sum(0) / np.maximum(total, 1e-9), 0.0)
        smooth = np.convolve(np.pad(mean, 1, mode='edge'), (0.25, 0.5, 0.25), 'valid')    # A CORREÇÃO DE CADA NÓ PUXA A DOS VIZINHOS: O RUÍDO DA MEDIDA NÃO FAZ A CURVA ZIGUEZAGUEAR
        smooth = np.where(np.array(g.depthKnots) < 450, 0.0, smooth) if name == 'faultCurve' else smooth    # A DENSIDADE RASA FICA FIXA: OS TILES DA FAIXA RASA SÃO QUASE SÓ ÁGUA E A MEDIDA SAI DAS POUCAS LINHAS JUNTO AO FUNDO DO MAR, ONDE O RÓTULO É CORTADO
        factor = np.clip(np.exp(self.DAMP * smooth), *self.STEP)
        before = np.array(getattr(g, name), float)
        after  = np.clip(np.maximum(before, self.LIMITS[name][0]) * factor, *self.LIMITS[name])
        return pd.DataFrame({'z': g.depthKnots, 'peso': total, 'residuo': mean, 'suavizado': smooth, 'fator': factor, 'antes': before, 'depois': after})

    def correct(self, frame, live):
        g = self.generator

        for name in self.RULES:
            if name == 'throwCurve' and not self.detector:
                continue

            setattr(g, name, tuple(float(v) for v in self.move(name, frame, live)['depois']))

        if not self.blur:    # COM O BORRÃO FIXO A CONTINUIDADE FICA COM O RUÍDO: O BORRÃO TAMBÉM AMACIA O CORTE DA FALHA, QUE NO MARLIM É NÍTIDO
            blur           = np.nanmean(np.log(1 - live['corr']) - np.log(1 - self.targets.at('corr', live['effective'])))
            g.lateralSigma = tuple(float(np.clip(s * np.clip(np.exp(0.5 * self.DAMP * blur), *self.STEP), 0.1, 6.0)) for s in g.lateralSigma)

        spread = self.targets.table(live, 'iqr')

        for name, key in (('periodJitter', 'period'), ('noiseJitter', 'rough')):
            ratio = np.nanmedian(self.targets.spread[key] / spread[key].replace(0, np.nan))
            setattr(g, name, float(np.clip(getattr(g, name) * np.clip(ratio ** self.DAMP, *self.STEP), 0.02, 1.5)))

        ratio  = (self.targets.spread['std'] / spread['std'].replace(0, np.nan)).reindex(range(len(Targets.BANDS))).fillna(1.0).to_numpy()    # O ESPALHAMENTO DO DESVIO FAIXA A FAIXA: CADA NÓ SEGUE A FAIXA DELE
        factor = np.clip(ratio[Targets.band(np.array(g.depthKnots))] ** self.DAMP, *self.STEP)
        factor = np.exp(np.convolve(np.pad(np.log(factor), 1, mode='edge'), (0.25, 0.5, 0.25), 'valid'))
        g.ampJitterCurve = tuple(float(v) for v in np.clip(np.array(g.ampJitterCurve) * factor, 0.02, 1.5))

    # O PASSO CAI COM AS RODADAS (DAMP / (1 + k/4)), COMO NUMA APROXIMAÇÃO ESTOCÁSTICA, PARA O RUÍDO DA MEDIDA NÃO FAZER OS NÓS OSCILAREM
    def start(self, rounds, log=None):
        damp = self.DAMP

        for k in range(rounds):
            self.DAMP = damp / (1 + k / 4)
            self.step()
            print(json.dumps({'rodada': k, **{key: value for key, value in self.history[-1].items() if key != 'params'}}, ensure_ascii=False), flush=True)

            if log:
                json.dump(self.history, open(log, 'w'), ensure_ascii=False, indent=1)

        self.DAMP = damp
        return self.history

    # A MÉDIA GEOMÉTRICA DOS PARÂMETROS DAS ÚLTIMAS last RODADAS (MÉDIA DE POLYAK): O PONTO FINAL DA CALIBRAÇÃO, MENOS RUIDOSO QUE A ÚLTIMA RODADA
    def average(self, last):
        rows = [row['params'] for row in self.history[-last:]]
        return {key: [round(float(np.exp(np.mean(np.log(np.maximum([row[key][i] for row in rows], 1e-6))))), 4) for i in range(len(rows[0][key]))] if isinstance(rows[0][key], list) else round(float(np.exp(np.mean(np.log(np.maximum([row[key] for row in rows], 1e-6))))), 4) for key in rows[0]}


# TESTE DE DUAS AMOSTRAS POR CLASSIFICADOR (C2ST): A AUC FORA DA AMOSTRA (5 DOBRAS) DE UM GRADIENT BOOSTING QUE TENTA SEPARAR TILES REAIS DE SINTÉTICOS PELAS MEDIDAS E PELA PROFUNDIDADE; 0,5 É INDISTINGUÍVEL. EM CADA FAIXA ENTRA O MESMO NÚMERO DE TILES DOS DOIS LADOS
def twoSample(real, synth, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    keys  = [*Targets.FLOOR, 'depth']
    real  = Targets.transform(real[real['dead'] < 0.5].assign(depth=real['z0'] + 64))
    synth = Targets.transform(synth[synth['dead'] < 0.5])
    parts = []

    for band in range(len(Targets.BANDS)):
        a, b = real[Targets.band(real['depth'].to_numpy()) == band], synth[Targets.band(synth['depth'].to_numpy()) == band]
        n    = min(len(a), len(b))
        parts += [a.sample(n, random_state=seed).assign(real=1, faixa=band), b.sample(n, random_state=seed).assign(real=0, faixa=band)]

    frame = pd.concat(parts, ignore_index=True)
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, random_state=seed)
    prob  = cross_val_predict(model, frame[keys].to_numpy(), frame['real'].to_numpy(), cv=StratifiedKFold(5, shuffle=True, random_state=seed), method='predict_proba')[:, 1]
    frame = frame.assign(prob=prob)
    return {'auc': round(float(roc_auc_score(frame['real'], prob)), 3), **{f'auc_{low}-{high}': round(float(roc_auc_score(group['real'], group['prob'])), 3) for (low, high), (_, group) in zip(Targets.BANDS, frame.groupby('faixa'))}}
