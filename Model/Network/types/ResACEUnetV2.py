import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .DBRNetV2 import DBRNetV2, DilatedResidual


def unit(in_channels, out_channels):
    return nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=1), nn.LeakyReLU(0.1, inplace=True))


# ATENÇÃO DE CANAL E ESPACIAL DA RESACEUNET (ACE, ORDEM CBAM), COM AS PORTAS ABERTAS NO INÍCIO (sigmoid(2) ~ 0,88)
class ACE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        middle       = max(channels // 4, 4)
        self.mlp     = nn.Sequential(nn.Linear(channels, middle), nn.ReLU(inplace=True), nn.Linear(middle, channels))
        self.spatial = nn.Conv3d(2, 1, 7, padding=3)

    def forward(self, x):
        gate  = torch.sigmoid(self.mlp(x.mean((2, 3, 4))) + self.mlp(x.amax((2, 3, 4))) + 2.0)
        x     = x * gate[:, :, None, None, None]
        stats = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(stats) + 2.0)


# BLOCO RESIDUAL DA RESACEUNET SEM GroupNorm: DUAS CONVOLUÇÕES, A ACE E O ATALHO (1×1 QUANDO MUDA O NÚMERO DE CANAIS)
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.body = nn.Sequential(unit(in_channels, out_channels), nn.Conv3d(out_channels, out_channels, 3, padding=1), ACE(out_channels))
        self.skip = nn.Conv3d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return F.leaky_relu(self.skip(x) + self.body(x), 0.1)


# ATENÇÃO GLOBAL SEM LayerNorm: q E k NORMALIZADOS (POR COSSENO, LIU ET AL. 2022) ESCOLHEM PARA ONDE OLHAR SEM DEPENDER DA FORÇA DO SINAL, E O v GUARDA A AMPLITUDE
class CosineAttention(nn.Module):
    def __init__(self, channels, heads=8):
        super().__init__()
        self.heads       = heads
        self.qkv         = nn.Linear(channels, 3 * channels)
        self.proj        = nn.Linear(channels, channels)
        self.temperature = nn.Parameter(torch.full((heads, 1, 1), math.log(10.0)))

    def forward(self, tokens):
        b, n, c = tokens.shape
        q, k, v = self.qkv(tokens).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        weights = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1) * self.temperature.clamp(max=math.log(100.0)).exp()
        return self.proj((weights.softmax(-1) @ v).transpose(1, 2).reshape(b, n, c))


# BLOCO TRANSFORMER DA RESACEUNET SEM AS LayerNorm: ATENÇÃO E MLP SOMADAS AO FLUXO, CADA UMA COM LayerScale (1e-2) COMO NA ORIGINAL
class TransformerBlock(nn.Module):
    def __init__(self, channels, ratio=2):
        super().__init__()
        self.attention = CosineAttention(channels)
        self.mlp       = nn.Sequential(nn.Linear(channels, ratio * channels), nn.GELU(), nn.Linear(ratio * channels, channels))
        self.gamma     = nn.Parameter(torch.full((2, channels), 1e-2))

    def forward(self, tokens):
        tokens = tokens + self.gamma[0] * self.attention(tokens)
        return tokens + self.gamma[1] * self.mlp(tokens)


# GARGALO DA RESACEUNET SEM NORMALIZAÇÃO: O BLOCO RESIDUAL QUE DOBRA OS CANAIS, AS CONVOLUÇÕES DILATADAS (2 E 4) SOMADAS À ENTRADA E DOIS BLOCOS DE ATENÇÃO COM POSIÇÃO APRENDIDA
class Bottleneck(nn.Module):
    def __init__(self, in_channels, channels, grid, depth=2):
        super().__init__()
        self.enter    = ResBlock(in_channels, channels)
        self.context  = DilatedResidual(channels)
        self.position = nn.Parameter(nn.init.trunc_normal_(torch.zeros(1, channels, *grid), std=0.02))
        self.blocks   = nn.ModuleList([TransformerBlock(channels) for _ in range(depth)])

    def forward(self, x):
        x        = self.context(self.enter(x))
        position = self.position if self.position.shape[2:] == x.shape[2:] else F.interpolate(self.position, size=x.shape[2:], mode='trilinear', align_corners=False)
        tokens   = (x + position).flatten(2).transpose(1, 2)

        for block in self.blocks:
            tokens = block(tokens)

        return tokens.transpose(1, 2).reshape(x.shape)


# SUBIDA DA RESACEUNET SEM NORMALIZAÇÃO: VIZINHO MAIS PRÓXIMO E CONVOLUÇÃO, A PORTA DE ATENÇÃO NO SALTO (ABERTA NO INÍCIO), A CONCATENAÇÃO E O BLOCO RESIDUAL
class UpStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        middle     = max(out_channels // 2, 8)
        self.up    = unit(in_channels, out_channels)
        self.theta = nn.Conv3d(out_channels, middle, 1)
        self.phi   = nn.Conv3d(out_channels, middle, 1)
        self.psi   = nn.Conv3d(middle, 1, 1)
        self.block = ResBlock(2 * out_channels, out_channels)

    def forward(self, x, skip):
        x    = self.up(F.interpolate(x, scale_factor=2, mode='nearest'))
        gate = torch.sigmoid(self.psi(F.leaky_relu(self.theta(skip) + self.phi(x), 0.1)) + 2.0)
        return self.block(torch.cat([x, skip * gate], 1))


# A RESACEUNET DA grva (BLOCOS RESIDUAIS COM ACE NAS PROFUNDIDADES 1, 1, 2, 2, GARGALO DILATADO COM ATENÇÃO GLOBAL, PORTAS NOS SALTOS) SEM GroupNorm, LayerNorm,
# DROPOUT NEM DropPath, COM A ENTRADA EM z E A INICIALIZAÇÃO DA UNET DO WU
class ResACECore(nn.Module):
    DEPTHS = (1, 1, 2, 2)

    def __init__(self, in_channels, num_classes, base_filters, dropout, center, scale, grid):
        super().__init__()
        self.center, self.scale = center, scale
        f = [base_filters * 2 ** k for k in range(5)]

        self.encoder = nn.ModuleList([nn.Sequential(*[ResBlock(o if d else i, o) for d in range(depth)]) for i, o, depth in zip([in_channels] + f[:3], f[:4], self.DEPTHS)])
        self.drop    = nn.Dropout3d(dropout)
        self.bottom  = Bottleneck(f[3], f[4], grid)
        self.decoder = nn.ModuleList([UpStage(f[k + 1], f[k]) for k in reversed(range(4))])
        self.out     = nn.Conv3d(f[0], num_classes, 1)

        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x     = (x - self.center) / self.scale
        skips = []

        for block in self.encoder:
            skips.append(block(x))
            x = self.drop(F.max_pool3d(skips[-1], 2))

        x = self.drop(self.bottom(x))

        for block in self.decoder:
            x = block(x, skips.pop())

        return self.out(x)


# resaceunet_grva_v2 (GRVA, 03/12): AS DUAS LEITURAS NO z DA dbrnet_v2, PESADAS PELO PERÍODO LOCAL, SOBRE O NÚCLEO DA RESACEUNET SEM NORMALIZAÇÃO
class ResACEUnetV2(DBRNetV2):
    def __init__(self, in_channels=1, num_classes=1, base_filters=16, dropout=0.0, center=0.0, scale=1.0, img_size=(128, 128, 128)):
        super().__init__(core=ResACECore(in_channels, num_classes, base_filters, dropout, center, scale, tuple(s // 16 for s in img_size)))


# SÓ A ESCALA E O DESLOCAMENTO POR CANAL QUE O GroupNorm APRENDE, SEM A MÉDIA E O DESVIO DA JANELA: O CONTROLE QUE TIRA DA REDE SÓ A NORMALIZAÇÃO
class ChannelAffine(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1, 1))
        self.bias   = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x):
        return x * self.weight + self.bias


# TROCA CADA GroupNorm DE UMA REDE PRONTA PELO QUE make(canais) DEVOLVE, SEM TOCAR NO RESTO (OS PESOS SORTEADOS SÃO OS MESMOS DA ORIGINAL NA MESMA SEMENTE)
def swapNorm(module, make):
    for name, child in module.named_children():
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, make(child.num_channels))
        else:
            swapNorm(child, make)

    return module
