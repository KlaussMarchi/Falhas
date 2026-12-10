import torch
import torch.nn as nn
import torch.nn.functional as F
from monai import losses


class MonaiLoss(nn.Module):
    def __init__(self, multiclass=False):
        super().__init__()
        self.multiclass = multiclass

    def forward(self, logits, target):
        with torch.amp.autocast('cuda', enabled=False):
            logits = logits.float()
            target = target.float()

            # PROTEÇÃO DE SHAPE (OBRIGATÓRIA)
            if not self.multiclass:
                if target.shape != logits.shape:
                    target = target.view_as(logits)

            elif target.dim() == logits.dim() - 1:
                target = target.unsqueeze(1)

            return self._loss(logits, target)

class FocalLoss(MonaiLoss):
    def __init__(self, multiclass=False, gamma=2.0, alpha=None):
        super().__init__(multiclass)

        self._loss = losses.FocalLoss(
            to_onehot_y=multiclass,
            use_softmax=multiclass,
            include_background=True,
            gamma=gamma,
            alpha=alpha,
        )

class DiceFocalLoss(MonaiLoss):
    def __init__(self, multiclass=False, gamma=2.0, alpha=None):
        super().__init__(multiclass)

        self._loss = losses.DiceFocalLoss(
            to_onehot_y=multiclass,
            softmax=multiclass,
            sigmoid=not multiclass,
            include_background=True,
            gamma=gamma,
            alpha=alpha,
        )

# BCE + DICE DA RESACEUNET (ZU ET AL. 2024, EQ. 5; dice_ce DE loss/losses.py EM github.com/39c5bb-miku/ResACEUnet): o
# DiceCELoss do MONAI com sigmoide, que no canal unico usa a BCE e soma os dois termos 1:1. A eq. 7 eleva p ao quadrado
# no denominador do Dice e o codigo dos autores nao (squared_pred falso): fica o codigo, que foi o que gerou os numeros
class DiceCELoss(MonaiLoss):
    def __init__(self, multiclass=False):
        super().__init__(multiclass)

        self._loss = losses.DiceCELoss(
            to_onehot_y=multiclass,
            softmax=multiclass,
            sigmoid=not multiclass,
            include_background=True,
        )

class CrossEntropyLoss(nn.Module):
    def __init__(self, multiclass=False, weight=None):
        super().__init__()
        self.multiclass = multiclass
        self._loss = nn.CrossEntropyLoss(weight=weight) if multiclass else nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        with torch.amp.autocast('cuda', enabled=False):
            logits = logits.float()

            if not self.multiclass:
                target = target.float()

                if target.shape != logits.shape:
                    target = target.view_as(logits)

                return self._loss(logits, target)

            if target.dim() == logits.dim():
                target = target.squeeze(1)

            return self._loss(logits, target.long())

# BCE BALANCEADA DO FAULTSEG3D (WU ET AL., 2019, EQ. 4; cross_entropy_balanced DE unet3.py EM github.com/xinwucwp/faultSeg):
# beta É A FRAÇÃO DE VOXELS SEM FALHA NO LOTE, A FALHA PESA beta/(1 - beta) E O CUSTO TODO SAI MULTIPLICADO POR 1 - beta. O
# LOGIT É CORTADO EM ±16,118 (O CLIP DE 1e-7 QUE O KERAS FAZ NA PROBABILIDADE) E LOTE SEM FALHA NÃO CONTA (O tf.where DO ORIGINAL)
class BalancedBCELoss(nn.Module):
    LIMIT = 16.118

    def __init__(self, multiclass=False):
        super().__init__()
        self.multiclass = multiclass

    def forward(self, logits, target):
        with torch.amp.autocast('cuda', enabled=False):
            logits = logits.float().clamp(-self.LIMIT, self.LIMIT)
            target = target.float().view_as(logits)

            if target.sum() == 0:
                return logits.sum() * 0

            beta = 1 - target.mean()
            cost = F.binary_cross_entropy_with_logits(logits, target, pos_weight=beta / (1 - beta), reduction='none')
            return (cost * (1 - beta)).mean()

# CE-DICE BALANCEADA DO FAULTSEG3D PLUS (LI, WU ET AL., 2024, EQS. 7, 9 E 10): L = gamma*Dice + (1 - gamma)*BCE BALANCEADA, gamma = 0,95. O DICE É O DA EQ. 9
# (1 - 2*sum(p*y) / (sum(p) + sum(y)), SOMAS NO LOTE INTEIRO, COM O 1e-7 DO dice_coef DOS AUTORES) E A BCE É A bce_balanced DAQUI. A EQ. 7 SOMA OS VOXELS; AQUI É A
# MÉDIA, PORQUE COM A SOMA DE MILHÕES DE VOXELS OS 5% DA BCE APAGARIAM O DICE. A cebdice DO train.py DO PLUS NÃO FOI PUBLICADA: A ESCALA ENTRE OS DOIS TERMOS É SUPOSIÇÃO
class BalancedCEDiceLoss(nn.Module):
    GAMMA  = 0.95
    SMOOTH = 1e-7

    def __init__(self, multiclass=False):
        super().__init__()
        self.ce = BalancedBCELoss(multiclass=multiclass)

    def forward(self, logits, target):
        with torch.amp.autocast('cuda', enabled=False):
            probs  = torch.sigmoid(logits.float())
            target = target.float().view_as(probs)
            dice   = 1 - (2 * (probs * target).sum() + self.SMOOTH) / (probs.sum() + target.sum() + self.SMOOTH)
            return self.GAMMA * dice + (1 - self.GAMMA) * self.ce(logits, target)


# DICE SUAVIZADO DO MACNN (GAO ET AL., 2022, EQ. 7): L = 1 - (2*sum(p*g) + 1) / (sum(p) + sum(g) + 1).
# A soma e global sobre o lote inteiro, como no artigo, e o suavizador e 1 (nao 1e-5)
class SmoothDiceLoss(nn.Module):
    SMOOTH = 1.0

    def __init__(self, multiclass=False):
        super().__init__()
        self.multiclass = multiclass

    def forward(self, logits, target):
        with torch.amp.autocast('cuda', enabled=False):
            logits = logits.float()
            target = target.float()

            if self.multiclass:
                probs  = torch.softmax(logits, dim=1)
                target = torch.zeros_like(probs).scatter_(1, target.long().view(probs.shape[0], 1, *probs.shape[2:]), 1.0)
            else:
                probs = torch.sigmoid(logits)

                if target.shape != probs.shape:
                    target = target.view_as(probs)

            overlap = (probs * target).sum()
            volume  = probs.sum() + target.sum()
            return 1.0 - (2.0 * overlap + self.SMOOTH) / (volume + self.SMOOTH)


# PERDA COMPOSTA DA FAULT-SEG-NET (LI ET AL., 2023, EQ. 11): L = mu*Dice + (1-mu)*Focal, com mu = 0.3.
# O Dice e o global suavizado da eq. 10, que ja esta aqui, e o Focal e o da eq. 9 - sem alpha, porque o
# artigo nao pondera classe: quem cuida do desbalanceamento e o termo Dice. Nao da para usar dice_focal no
# lugar: o DiceFocalLoss do MONAI soma os dois com peso 1:1 e nao expoe mu
class CompoundLoss(nn.Module):
    MU = 0.3

    def __init__(self, multiclass=False, gamma=2.0):
        super().__init__()
        self.dice  = SmoothDiceLoss(multiclass=multiclass)
        self.focal = FocalLoss(multiclass=multiclass, gamma=gamma, alpha=None)

    def forward(self, logits, target):
        return self.MU * self.dice(logits, target) + (1.0 - self.MU) * self.focal(logits, target)


# PERDA DE TVERSKY DO FAULTEDGEFORMER (DI ET AL., 2026, EQ. 28): L = 1 - TP / (TP + a*FP + b*FN), com a = 0.3 no
# falso positivo e b = 0.7 no falso negativo. E a que o artigo recomenda (secao 5.3): o mesmo IoU do Dice (0.6948
# contra 0.6965, e 0.6237 da BCE balanceada) com o recall mais alto dos tres (0.9065). As somas sao globais sobre o
# lote, como na smooth_dice; o suavizador 1 nao esta no artigo e so evita 0/0 num lote sem falha.
# MEDIDO AQUI, O RECALL A MAIS NAO CHEGA AO MARLIM: no FaultEdgeFormer, 10 epocas no dataset_74, ela perde da
# smooth_dice nos dois criterios - val_iou 0.345 contra 0.376 e recall no patch 1200 0.092 contra 0.220. A mascara
# engorda, e o piso percentual do FaultStickExtractor sobe e apaga o traco
class TverskyLoss(nn.Module):
    ALPHA  = 0.3
    BETA   = 0.7
    SMOOTH = 1.0

    def __init__(self, multiclass=False):
        super().__init__()
        self.multiclass = multiclass

    def forward(self, logits, target):
        with torch.amp.autocast('cuda', enabled=False):
            logits = logits.float()
            target = target.float()

            if self.multiclass:
                probs  = torch.softmax(logits, dim=1)
                target = torch.zeros_like(probs).scatter_(1, target.long().view(probs.shape[0], 1, *probs.shape[2:]), 1.0)
            else:
                probs = torch.sigmoid(logits)

                if target.shape != probs.shape:
                    target = target.view_as(probs)

            TP = (probs * target).sum()
            FP = (probs * (1.0 - target)).sum()
            FN = ((1.0 - probs) * target).sum()
            return 1.0 - (TP + self.SMOOTH) / (TP + self.ALPHA * FP + self.BETA * FN + self.SMOOTH)


# SOFT-clDICE (SHIT ET AL., 2021, "clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation", ALG. 1 E 2) SOMADO AO dice_focal:
# O ESQUELETO SUAVE SAI DE EROSÕES E ABERTURAS ITERADAS (min e max pool 3D); A PRECISÃO TOPOLÓGICA É O ESQUELETO PREDITO DENTRO DO RÓTULO, E A SENSIBILIDADE
# TOPOLÓGICA É O ESQUELETO DO RÓTULO COBERTO PELA PREDIÇÃO. NA FALHA, QUE É UMA LÂMINA, O ESQUELETO É A SUPERFÍCIE MEDIAL. L = (1 - a)*dice_focal + a*clDice,
# COM a = 0,2 E 3 ITERAÇÕES (O RÓTULO LARGO TEM ~5 VOXELS); SÓ NO CASO BINÁRIO. COM a = 0,5 A dbrnet COLAPSOU EM "TUDO FUNDO" (val_iou 0 ATÉ A ÉPOCA 16)
class DiceFocalClDiceLoss(nn.Module):
    ALPHA  = 0.2
    ITERS  = 3
    SMOOTH = 1.0

    def __init__(self, multiclass=False):
        super().__init__()
        self.base = DiceFocalLoss(multiclass=multiclass)

    @staticmethod
    def erode(x):
        return torch.min(torch.min(-F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0)), -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))), -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1)))

    def skeleton(self, x):
        opened = lambda t: F.max_pool3d(self.erode(t), 3, 1, 1)
        skel   = F.relu(x - opened(x))
        for _ in range(self.ITERS):
            x     = self.erode(x)
            delta = F.relu(x - opened(x))
            skel  = skel + F.relu(delta - skel * delta)
        return skel

    def forward(self, logits, target):
        base = self.base(logits, target)
        with torch.amp.autocast('cuda', enabled=False):
            probs  = torch.sigmoid(logits.float())
            target = target.float().view_as(probs)
            sp, st = self.skeleton(probs), self.skeleton(target)
            tprec  = ((sp * target).sum() + self.SMOOTH) / (sp.sum() + self.SMOOTH)
            tsens  = ((st * probs).sum() + self.SMOOTH) / (st.sum() + self.SMOOTH)
            return (1 - self.ALPHA) * base + self.ALPHA * (1.0 - 2.0 * tprec * tsens / (tprec + tsens))


class Losses:
    FOCAL_ALPHA = 0.93

    options = {
        'cross_entropy': CrossEntropyLoss,
        'dice_focal': DiceFocalLoss,
        'dice_ce': DiceCELoss,
        'focal': FocalLoss,
        'smooth_dice': SmoothDiceLoss,
        'compound': CompoundLoss,
        'tversky': TverskyLoss,
        'dice_focal_cldice': DiceFocalClDiceLoss,
        'bce_balanced': BalancedBCELoss,
        'ce_dice_balanced': BalancedCEDiceLoss,
    }

    def __new__(cls, name, multiclass=False):
        kwargs = {'alpha': cls.FOCAL_ALPHA} if name == 'focal' else {}
        return cls.options[name](multiclass=multiclass, **kwargs)
