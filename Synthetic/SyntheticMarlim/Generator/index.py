import os, sys
import numpy as np
import torch
from scipy.special import ndtri

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.append(ROOT)
from Synthetic.SyntheticWU.Generator.index import SyntheticGenerator


# GERADOR DO MARLIM: CADA TILE É UMA JANELA NUMA COLUNA DO BLOCO, COM AS CURVAS DOS 14 NÓS VALENDO EM CADA z DELA E A SAÍDA NA ESCALA [0, 1] DO BLOCO (ÁGUA NO 0,5026)
class MarlimGenerator(SyntheticGenerator):
    CENTER = 0.5026

    def __init__(self, shape=(128, 128, 128), seed=None):
        super().__init__(shape, seed)
        self.depthRange      = (64, 1536)                                # PROFUNDIDADE (AMOSTRA DO BLOCO) DO CENTRO DO TILE
        self.depthJitter     = 50.0                                      # AS CURVAS SOBEM OU DESCEM ATÉ ISSO POR TILE: O PACOTE BRILHANTE MUDA DE PROFUNDIDADE NA LATERAL (COM 80 MUITO TILE DO PACOTE CAÍA NA CURVA DO FUNDO)
        self.depthKnots      = (150, 250, 350, 450, 550, 650, 750, 850, 950, 1050, 1150, 1250, 1350, 1500)                      # NÓS DAS CURVAS: UM A CADA 100 AMOSTRAS, PARA A QUEDA DO PACOTE BRILHANTE PARA O FUNDO (z ~1150) SAIR SECA
        self.periodCurve     = (7.9, 7.9, 7.9, 8.4, 10.3, 13.8, 17.5, 21.9, 21.5, 22.9, 24.5, 25.2, 26.8, 26.9)                # PERÍODO DO RICKER EM AMOSTRAS (PARTIDA: O PERÍODO RMS DO MARLIM ÷ 0,9)
        self.periodJitter    = 0.15                                                                                          # DESVIO DO LOG-PERÍODO ENTRE TILES
        self.ampCurve        = (0.173, 0.186, 0.178, 0.171, 0.158, 0.099, 0.092, 0.159, 0.212, 0.212, 0.106, 0.031, 0.02, 0.016)  # DESVIO DO SINAL NA ESCALA [0, 1] (PARTIDA: O DESVIO DOS TILES DO MARLIM)
        self.ampJitterCurve  = (0.35,) * 14                            # DESVIO DO LOG-GANHO ENTRE TILES EM CADA PROFUNDIDADE: O PACOTE BRILHANTE É FORTE EM TODO O MARLIM, O FUNDO VARIA MAIS
        self.arcCurve        = (0.02, 0.02, 0.02, 0.02, 0.02, 0.24, 0.47, 0.45, 0.44, 0.44, 0.72, 1.09, 1.47, 1.56)            # ARCOS DE MIGRAÇÃO EM FRAÇÃO DO DESVIO LOCAL DO SINAL
        self.noiseCurve      = (0.15, 0.15, 0.15, 0.12, 0.1, 0.09, 0.07, 0.06, 0.04, 0.03, 0.05, 0.07, 0.09, 0.1)              # RUÍDO ALEATÓRIO EM FRAÇÃO DO DESVIO LOCAL DO SINAL
        self.noiseJitter     = 0.5                                                                                           # DESVIO DO LOG-RUÍDO ENTRE TILES
        self.foldCurve       = (0.36, 0.36, 0.36, 0.37, 0.38, 0.81, 1.24, 1.36, 1.43, 1.33, 1.53, 1.84, 2.14, 2.22)            # INTENSIDADE DA DOBRA EM CADA PROFUNDIDADE (A CLINOFORMA DO MEIO E O FUNDO MERGULHAM MAIS)
        self.dipLowCurve     = (55, 55, 55, 55, 55, 56.5, 58, 60.3, 62, 62, 63, 64.3, 65.7, 66)                              # MERGULHO MÍNIMO DAS FALHAS (GRAUS, EM AMOSTRAS) NA PROFUNDIDADE DO TILE
        self.dipHighCurve    = (78, 78, 78, 78, 78, 79, 80, 82.3, 84, 84, 84.5, 85.2, 85.8, 86)                              # MERGULHO MÁXIMO
        self.tailCurve       = (5.0,) * 14                               # GRAUS DE LIBERDADE DA t DE STUDENT DOS COEFICIENTES: PEQUENO É REFLETOR RARO E FORTE (CURTOSE ALTA)
        self.layerMean       = (1, 4)                                    # ESPAÇAMENTO MÉDIO ENTRE REFLETORES EM AMOSTRAS (EXPONENCIAL)
        self.seafloorRange   = (170, 420)                               # FUNDO DO MAR NA PROFUNDIDADE DO BLOCO
        self.seafloorJump    = (1.0, 2.0)                               # PICO DE REFLETIVIDADE DO FUNDO DO MAR, NA ESCALA DA SAÍDA
        self.strikeFocus     = 0.75                                      # CHANCE DE A FALHA CORTAR A INLINE PERTO DO MERGULHO VERDADEIRO (NORMAL PERTO DO xline)
        self.strikeSpread    = np.pi / 4                                 # ABERTURA EM TORNO DO xline
        self.faultRange      = (1.0, 5.0)                            # FALHAS POR TILE ANTES DA CURVA (TETO EXCLUSIVO)
        self.faultCurve      = (0.8, 0.8, 0.8, 0.8, 0.8, 1.0, 1.2, 1.2, 1.0, 0.8, 0.6, 0.6, 0.6, 0.6)    # MULTIPLICADOR DA QUANTIDADE DE FALHAS EM CADA PROFUNDIDADE
        self.throwRange      = (0.25, 1.5)                           # REJEITO MÁXIMO EM PERÍODOS DO TILE, ANTES DA CURVA
        self.throwCurve      = (1.0,) * 14                           # MULTIPLICADOR DO REJEITO EM CADA PROFUNDIDADE: A VISIBILIDADE DA FALHA, CALIBRADA PELA RESPOSTA DE UM DETECTOR PRONTO
        self.faultVisible    = 0.15
        self.faultDecaySigma = (60, 250)
        self.lateralSigma    = (0.5, 2.0)
        self.hatchDip        = (30, 60)
        self.blurSignal      = True                                  # True BORRA O SINAL INTEIRO NA LATERAL (V1–V5); False SÓ OS ARCOS E O RUÍDO: O CORTE DA FALHA FICA NÍTIDO, COMO NO PACOTE BRILHANTE DO MARLIM
        self.arcHatch        = False                                 # True USA A HACHURA DO GERADOR ORIGINAL (DOIS TRENS RETOS DE MERGULHO ±θ): OS ARCOS DO V1
        self.arcFamilies     = 3                                     # TRENS DE ARCOS, CADA UM COM MERGULHO, AZIMUTE E PERÍODO PRÓPRIOS
        self.arcBand         = 0.5                                   # LARGURA DA BANDA DO ARCO EM FRAÇÃO DO NÚMERO DE ONDA (A HACHURA DO ORIGINAL USA 0,3: XADREZ REGULAR DEMAIS)
        self.arcPatch        = (20, 20, 12)                          # CORRELAÇÃO DO ENVELOPE QUE QUEBRA CADA TREM EM SEGMENTOS
        self.lensCurve       = (0.0,) * 14                           # FRAÇÃO DE CADA REFLETOR QUE SOME NA LATERAL; DESLIGADA: COM 0,05–0,3 NA ZONA CAÓTICA O C2ST PIOROU DE 0,687 PARA 0,738 (04/12)
        self.lensSigma       = (8, 30)
        self.lensEdge        = (0.3, 1.5)

    # AS CURVAS DO TILE: PROFUNDIDADE DO CENTRO, DESLOCAMENTO E GANHOS SORTEADOS, E O VALOR DE CADA CURVA EM CADA z DO CUBO (MARGEM INCLUSA)
    def drawColumn(self):
        center                = np.random.uniform(*self.depthRange)
        self.zBlock           = center - self.finalShape[2] / 2 - self.margin + np.arange(self.nz)
        self.shift            = np.random.uniform(-self.depthJitter, self.depthJitter)
        self.period           = self.curve(self.periodCurve) * np.exp(np.random.normal(0, self.periodJitter))
        self.amp              = self.curve(self.ampCurve) * np.exp(np.random.normal(0, 1) * self.curve(self.ampJitterCurve)[self.nz // 2])
        self.arcs             = self.curve(self.arcCurve)
        self.noise            = self.curve(self.noiseCurve) * np.exp(np.random.normal(0, self.noiseJitter))
        self.fold             = self.curve(self.foldCurve)
        self.tail             = self.curve(self.tailCurve)
        self.lens             = self.curve(self.lensCurve)
        middle                = self.nz // 2
        count                 = float(self.curve(self.faultCurve)[middle])
        self.faultCount       = (int(round(self.faultRange[0] * count)), max(int(round(self.faultRange[1] * count)), int(round(self.faultRange[0] * count)) + 1))
        self.faultDipAngle    = (float(self.curve(self.dipLowCurve)[middle]), float(self.curve(self.dipHighCurve)[middle]))
        self.faultThrowPeriod = tuple(float(value * self.curve(self.throwCurve)[middle]) for value in self.throwRange)
        self.hatchPeriod      = tuple(float(self.period[middle] * k) for k in (0.8, 1.4))

    def curve(self, values):
        return np.interp(self.zBlock + self.shift, self.depthKnots, values)

    def get(self):
        self.drawColumn()
        frequency         = 1 / (self.period[self.nz // 2] * self.waveletDt)
        model, mask       = self.applyFaulting(self.applyBodies(self.applyGainField(self.applyShearing(self.applyFolding(self.applyLenses(self.tensor(self.genReflectivity())))))), frequency)
        model, mask, rock = self.applyColumn(model, mask)
        wave              = self.applyWavelet(model)
        image             = self.applyNoise(self.applyLateral(self.applyArcs(wave))) if self.blurSignal else wave + self.applyLateral(self.getClutter(wave))
        image, mask       = self.crop(image * rock), self.crop(self.applyLabelEnergy(wave, mask))
        return torch.clamp(self.CENTER + image, 0, 1).float().cpu().numpy(), mask.cpu().numpy()

    # REFLETORES ESPARSOS COM COEFICIENTE DE CAUDA PESADA, RMS 1 NA COLUNA E MULTIPLICADOS PELA CURVA DE AMPLITUDE (ANTES DA DOBRA: O BRILHO ACOMPANHA A CAMADA)
    def genReflectivity(self):
        spacing      = np.random.uniform(*self.layerMean)
        edges        = np.cumsum(np.random.exponential(spacing, int(3 * self.nz / spacing) + 8)).astype(int)
        edges        = edges[edges < self.nz]
        reflectivity = np.zeros(self.nz)
        reflectivity[edges] = np.random.standard_t(self.tail[edges])
        return reflectivity / (np.sqrt((reflectivity ** 2).mean()) + 1e-12) * self.amp

    # AS LENTES DO GERADOR ORIGINAL COM A FRAÇÃO CORTADA DA PROFUNDIDADE DE CADA z
    def applyLenses(self, reflectivity):
        if not self.lens.any():
            return reflectivity

        sigma = np.random.uniform(*self.lensSigma)
        edge  = np.random.uniform(*self.lensEdge)
        field = self.gaussian(self.getField(self.shape), (sigma, sigma, self.lensThick)).double()
        field = field / (field.std(correction=0) + 1e-8)
        gate  = torch.clamp((field - self.tensor(ndtri(np.clip(self.lens, 1e-4, 0.99)))) / edge, 0, 1)
        return self.tensor(reflectivity) * gate

    # A DOBRA DO GERADOR ORIGINAL COM A INTENSIDADE DA PROFUNDIDADE DE CADA z
    def applyFolding(self, reflectivity):
        xx, yy = torch.meshgrid(self.tensor(np.arange(self.nx)), self.tensor(np.arange(self.ny)), indexing='ij')
        a0     = np.random.uniform(*self.foldBaseShift)
        shift  = torch.zeros_like(xx)

        for _ in range(np.random.randint(*self.foldCount)):
            x0     = np.random.uniform(-self.nx * 0.3, self.nx * 1.3)
            y0     = np.random.uniform(-self.ny * 0.3, self.ny * 1.3)
            sigmaX = np.random.uniform(*self.foldSigma)
            sigmaY = np.random.uniform(*self.foldSigma)
            theta  = np.random.uniform(0, np.pi)
            amp    = np.random.uniform(*self.foldAmplitude)
            dx, dy = (xx - x0) * self.foldAspect, yy - y0
            u      = np.cos(theta) * dx + np.sin(theta) * dy
            v      = -np.sin(theta) * dx + np.cos(theta) * dy
            shift += amp * torch.exp(-(u ** 2 / (2 * sigmaX ** 2) + v ** 2 / (2 * sigmaY ** 2)))

        z       = self.tensor(np.arange(self.nz))
        zTarget = z + (a0 + shift[:, :, None] * (self.foldDamping * z / (self.nz - 1)) * self.tensor(self.fold))
        floor   = zTarget.floor()
        return self.output(self.evaluate(self.getCoefficients(self.tensor(reflectivity)).expand(self.nx, self.ny, -1), floor.long(), zTarget - floor), reflectivity)

    # O PLANO DO GERADOR ORIGINAL COM O AZIMUTE DO MARLIM: NA MAIORIA A NORMAL FICA PERTO DO xline (π/2 NOS EIXOS (x, y) DO CUBO), O RESTO EM 360°
    def getPlane(self, grid):
        p0        = np.random.uniform(0.15, 0.85, 3) * np.array(self.shape)
        dipRad    = np.deg2rad(np.random.uniform(*self.faultDipAngle))
        strikeRad = np.pi / 2 + np.random.uniform(-self.strikeSpread, self.strikeSpread) if np.random.random() < self.strikeFocus else np.random.uniform(0, 2 * np.pi)
        sense     = np.random.choice([-1.0, 1.0])
        normal    = np.array([np.sin(dipRad) * np.cos(strikeRad), np.sin(dipRad) * np.sin(strikeRad), np.cos(dipRad) * sense])
        strike    = np.array([-normal[1], normal[0], 0.0])
        strike    = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(strike) < 1e-6 else strike / np.linalg.norm(strike)
        dip       = np.cross(normal, strike)
        dip      /= np.linalg.norm(dip)

        normal, strike, dip = normal.tolist(), strike.tolist(), dip.tolist()
        dx, dy, dz          = [points - origin for points, origin in zip(grid, p0)]
        return sense, dip, strike[0] * dx + strike[1] * dy + strike[2] * dz, dip[0] * dx + dip[1] * dy + dip[2] * dz, normal[0] * dx + normal[1] * dy + normal[2] * dz

    # ÁGUA ACIMA DO FUNDO DO MAR QUANDO A JANELA O ALCANÇA: REFLETIVIDADE ZERO, UM PICO NO FUNDO (O REFLETOR FORTE, COM O PERÍODO LOCAL) E IMAGEM ZERADA, SEM RÓTULO
    def applyColumn(self, model, mask):
        depth  = np.random.uniform(*self.seafloorRange)
        jump   = np.random.uniform(*self.seafloorJump)
        gx, gy = np.random.uniform(-self.surfaceDip, self.surfaceDip, 2)
        wave   = self.gaussian(self.getField((self.nx, self.ny, 1)), 25).double()[:, :, 0]
        wave   = wave * (np.random.uniform(0, 8) / (wave.std(correction=0) + 1e-8))

        if depth <= self.zBlock[0]:
            return model, mask, 1.0

        x, y  = self.tensor(np.arange(self.nx) - self.nx / 2), self.tensor(np.arange(self.ny) - self.ny / 2)
        floor = (depth - self.zBlock[0] + gx * x[:, None] + gy * y[None, :] + wave)[:, :, None]
        z     = self.tensor(np.arange(self.nz))
        model = torch.where(z < floor, 0.0, model) + jump * torch.exp(-0.5 * ((z - floor) / 0.7) ** 2)
        return model, mask * (z >= floor + 4), (z >= floor - 4).double()

    # RICKER NÃO ESTACIONÁRIO: CADA AMOSTRA DE SAÍDA USA O PERÍODO DA SUA PROFUNDIDADE, COM A COLUNA DE NORMA 1 PARA A AMPLITUDE FICAR COM A CURVA
    def applyWavelet(self, model, frequency=None):
        lag     = np.arange(self.nz)[None, :] - np.arange(self.nz)[:, None]
        f       = 1 / self.period[None, :]
        matrix  = (1 - 2 * (np.pi * f * lag) ** 2) * np.exp(-((np.pi * f * lag) ** 2)) * (np.abs(lag) <= 3 * self.period[None, :])
        matrix /= np.sqrt((matrix ** 2).sum(0, keepdims=True)) + 1e-12
        return self.output(self.tensor(model) @ self.tensor(matrix), model)

    # DESVIO LOCAL DO SINAL EM CADA z (MÉDIA EM (x, y), SUAVIZADA): A ESCALA DOS ARCOS E DO RUÍDO
    def localRms(self, volume):
        return torch.sqrt(self.gaussian((volume ** 2).mean((0, 1)), 8.0) + 1e-12)

    # ARCOS DE MIGRAÇÃO SOMADOS AO SINAL NA FRAÇÃO DA CURVA DO DESVIO LOCAL: FORTES NO FUNDO FRACO
    def applyArcs(self, wave):
        if not self.arcs.any():
            return wave

        volume = self.tensor(wave)
        return self.output(volume + (self.getHatch() if self.arcHatch else self.getArcs()) * (self.tensor(self.arcs) * self.localRms(volume)), wave)

    # O CRUZADO IRREGULAR DO FUNDO DO MARLIM: arcFamilies TRENS DE PLANOS (RUÍDO FILTRADO NO ESPECTRO PERTO DA NORMAL DE UM PLANO, COMO A HACHURA DO ORIGINAL, COM BANDA MAIS LARGA), CADA UM COM MERGULHO, AZIMUTE E PERÍODO PRÓPRIOS E QUEBRADO EM SEGMENTOS POR UM ENVELOPE LOG-NORMAL SUAVE
    def getArcs(self):
        k      = [self.tensor(f).reshape(shape) for f, shape in zip((np.fft.fftfreq(self.nx), np.fft.fftfreq(self.ny), np.fft.rfftfreq(self.nz)), self.AXES)]
        radius = torch.sqrt(k[0] ** 2 + k[1] ** 2 + k[2] ** 2) + 1e-12
        total  = 0.0

        for _ in range(self.arcFamilies):
            theta    = np.radians(np.random.uniform(*self.hatchDip))
            phi      = np.random.uniform(0, 2 * np.pi)
            period   = np.random.uniform(*self.hatchPeriod)
            cone     = torch.exp(-(1 - ((np.sin(theta) * (np.cos(phi) * k[0] + np.sin(phi) * k[1]) + np.cos(theta) * k[2]) / radius) ** 2) / (2 * 0.15 ** 2))
            band     = torch.exp(-((radius - 1 / period) ** 2) / (2 * (self.arcBand / period) ** 2))
            family   = torch.fft.irfftn(torch.fft.rfftn(self.getField(self.shape).double()) * cone * band, s=self.shape)
            envelope = self.gaussian(self.getField(self.shape), self.arcPatch).double()
            total    = total + family / (family.std(correction=0) + 1e-8) * torch.exp(envelope / (envelope.std(correction=0) + 1e-8))

        return total / (total.std(correction=0) + 1e-8)

    # A SUJEIRA DA IMAGEM SEM O SINAL: OS ARCOS E O RUÍDO DE GRÃO noiseSigma, CADA UM NA FRAÇÃO DA SUA CURVA DO DESVIO LOCAL DO SINAL (O BORRÃO LATERAL VEM DEPOIS, SÓ NELA)
    def getClutter(self, wave):
        rms   = self.localRms(self.tensor(wave))
        arcs  = self.getArcs() * (self.tensor(self.arcs) * rms) if self.arcs.any() else 0.0
        noise = self.gaussian(self.getField(self.shape), self.noiseSigma).double()
        return arcs + noise / (noise.std(correction=0) + 1e-8) * (self.tensor(self.noise) * rms)

    # RUÍDO DE GRÃO noiseSigma NA FRAÇÃO DA CURVA DO DESVIO LOCAL, E O BORRÃO LATERAL FINO DO GERADOR ORIGINAL
    def applyNoise(self, image):
        volume = self.tensor(image)
        noise  = self.gaussian(self.getField(volume.shape), self.noiseSigma).double()
        noise  = noise / (noise.std(correction=0) + 1e-8) * (self.tensor(self.noise) * self.localRms(volume))
        return self.output(self.gaussian(volume + noise, (0.5, 0.5, 0)), image)
