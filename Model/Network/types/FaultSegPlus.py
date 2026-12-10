import torch
import torch.nn as nn
import torch.nn.functional as F


# UNET DO FAULTSEG3D PLUS (LI, WU ET AL. 2024, GEOPHYSICS 89(5) N77–N91; unetsig.py EM projeto_wu_plus/code/tensorflow/net): A UNET DO FAULTSEG3D COM UM
# NÍVEL A MAIS (QUATRO POOLINGS: O FUNDO VÊ 1/16 DA ENTRADA, CONTRA 1/8 NA DO WU DE 2019) E O DOBRO DE CANAIS. 18 CONVOLUÇÕES 3x3x3 COM ReLU, SEM NORMALIZAÇÃO
# NEM DROPOUT, MAX POOLING 2, SUBIDA POR VIZINHO MAIS PRÓXIMO CONCATENADA AO SALTO ([SUBIDA, SALTO]) E CONV 1x1 NO FIM. COM base_filters = 16 SÃO OS CANAIS
# 32-64-128-256-512 (O nf1 = 32 DOS AUTORES) E 23,5 MILHÕES DE PARÂMETROS. DEVOLVE LOGITS; (x - center) / scale LEVA A ENTRADA AO z-SCORE DO TREINO DELES
class FaultSegPlus(nn.Module):
    WIDTHS = (2, 4, 8, 16, 32)    # CANAIS POR NÍVEL EM MÚLTIPLOS DE base_filters

    def __init__(self, in_channels=1, num_classes=1, base_filters=16, center=0.0, scale=1.0):
        super().__init__()
        self.center, self.scale = center, scale
        f = [base_filters * m for m in self.WIDTHS]

        self.encoder = nn.ModuleList([self.pair(i, o) for i, o in zip([in_channels] + f[:-1], f)])
        self.decoder = nn.ModuleList([self.pair(f[k + 1] + f[k], f[k]) for k in (3, 2, 1, 0)])
        self.out     = nn.Conv3d(f[0], num_classes, 1)

        # INICIALIZAÇÃO DO Conv3D DO KERAS (glorot_uniform NO NÚCLEO, BIAS ZERO): SEM NORMALIZAÇÃO NA REDE, É ELA QUE FIXA A ESCALA DO SINAL
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def pair(in_channels, out_channels):
        return nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(out_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        x     = (x - self.center) / self.scale
        skips = []

        for k, block in enumerate(self.encoder):
            x = block(x if k == 0 else F.max_pool3d(x, 2))
            skips.append(x)

        x = skips.pop()

        for block in self.decoder:
            x = block(torch.cat([F.interpolate(x, scale_factor=2, mode='nearest'), skips.pop()], 1))

        return self.out(x)
