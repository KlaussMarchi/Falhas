import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def unit(in_channels, out_channels, dilation=1):
    return nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=dilation, dilation=dilation), nn.LeakyReLU(0.1, inplace=True))


# PAR DE CONVOLUÇÕES DA dbrnet
class ConvPair(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.body = nn.Sequential(unit(in_channels, out_channels), unit(out_channels, out_channels))

    def forward(self, x):
        return self.body(x)


# GARGALO DILATADO DA dbrnet, ISOTRÓPICO: CONVOLUÇÕES DE DILATAÇÃO 2 E 4, CADA UMA SOMADA À ENTRADA
class DilatedResidual(nn.Module):
    def __init__(self, channels, rates=(2, 4)):
        super().__init__()
        self.blocks = nn.ModuleList([unit(channels, channels, rate) for rate in rates])

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)

        return x


# SUBIDA DA dbrnet: VIZINHO MAIS PRÓXIMO, CONVOLUÇÃO DE REFINO, SALTO CONCATENADO E O PAR DE CONVOLUÇÕES
class UpStage(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up   = unit(in_channels, out_channels)
        self.pair = ConvPair(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(F.interpolate(x, scale_factor=2, mode='nearest'))
        return self.pair(torch.cat([x, skip], 1))


# A dbrnet COM POOLING ISOTRÓPICO, SEM GroupNorm (QUE CUSTAVA ~0,10 NOS BLOCOS) E COM A INICIALIZAÇÃO E A ENTRADA EM z DA UNET DO WU
class DBRNetCore(nn.Module):
    def __init__(self, in_channels, num_classes, base_filters, dropout, center, scale):
        super().__init__()
        self.center, self.scale = center, scale
        f = [base_filters * 2 ** k for k in range(5)]

        self.encoder = nn.ModuleList([ConvPair(i, o) for i, o in zip([in_channels] + f[:3], f[:4])])
        self.drop    = nn.Dropout3d(dropout)
        self.bottom  = ConvPair(f[-2], f[-1])
        self.context = DilatedResidual(f[-1])
        self.decoder = nn.ModuleList([UpStage(f[k + 1], f[k], f[k]) for k in reversed(range(4))])
        self.out     = nn.Conv3d(f[0], num_classes, 1)

        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x     = (x - self.center) / self.scale
        skips = []

        for block in self.encoder:
            skips.append(block(x))
            x = self.drop(F.max_pool3d(skips[-1], 2))

        x = self.context(self.drop(self.bottom(x)))

        for block in self.decoder:
            x = block(x, skips.pop())

        return self.out(x)


# PERÍODO LOCAL DO REFLETOR NO z, SEM PARÂMETROS (RAZÃO DE ENERGIA ENTRE A DERIVADA E O SINAL), E A CONFIANÇA NELE; EIXOS (B, 1, inline, z, xline)
class LocalPeriod(nn.Module):
    WINDOW = (9, 17, 9)
    FLOOR  = 4e-3    # ENERGIA DE UM DESVIO DE ~0,06 NO [0, 1] DOS TILES: ABAIXO DELA O PERÍODO NÃO VALE NADA

    def average(self, x):
        return F.avg_pool3d(x, self.WINDOW, 1, tuple(k // 2 for k in self.WINDOW), count_include_pad=False)

    @torch.no_grad()
    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            x      = x.float()
            signal = x - self.average(x)
            energy = self.average(signal ** 2)
            slope  = F.pad((signal[:, :, :, 2:] - signal[:, :, :, :-2]) / 2, (0, 0, 1, 1, 0, 0), mode='replicate')
            period = 2 * math.pi / torch.sqrt(self.average(slope ** 2) / (energy + 1e-6) + 1e-9)
            return period, energy / (energy + self.FLOOR)


# dbrnet_v2: O NÚCLEO LÊ O VOLUME EM DUAS ESCALAS NO z E O PERÍODO LOCAL MEDIDO DÁ O PESO DE CADA UMA (GRVA; PRÓXIMAS: CHEN ET AL. 2016, WORRALL E WELLING 2019 E A FADC, CHEN ET AL. 2024)
class DBRNetV2(nn.Module):
    def __init__(self, in_channels=1, num_classes=1, base_filters=16, dropout=0.0, center=0.0, scale=1.0, core=None):
        super().__init__()
        self.core   = core if core is not None else DBRNetCore(in_channels, num_classes, base_filters, dropout, center, scale)
        self.period = LocalPeriod()
        self.middle = nn.Parameter(torch.tensor(math.log(11.0)))
        self.slope  = nn.Parameter(torch.tensor(4.0))

    def weight(self, x):
        period, confidence = self.period(x[:, :1])
        return torch.sigmoid(self.slope * (torch.log(period) - self.middle)) * confidence

    # A REDE SOBRE O VOLUME COM METADE DAS AMOSTRAS NO z, DE VOLTA À GRADE ORIGINAL; NO TREINO O RAMO É REFEITO NA VOLTA (checkpoint) PARA CABER NA PLACA
    def far(self, x):
        small = F.avg_pool3d(x, (1, 2, 1))
        small = checkpoint(self.core, small, use_reentrant=False) if self.training and torch.is_grad_enabled() else self.core(small)
        return F.interpolate(small, size=x.shape[2:], mode='trilinear', align_corners=False)

    # NO TREINO, PARTE DAS PASSADAS USA UMA LEITURA SÓ (ORIGINAL OU MEIA ESCALA), PARA CADA UMA APRENDER A PREVER SOZINHA
    def forward(self, x):
        draw = torch.rand(()).item() if self.training else 1.0

        if draw < 0.25:
            return self.core(x)

        if draw < 0.5:
            return self.far(x)

        weight = self.weight(x)
        return (1 - weight) * self.core(x) + weight * self.far(x)
