import torch.nn.functional as F
import torch
import torch.optim as optim
from torchmetrics.classification import MulticlassJaccardIndex
from torchmetrics.classification import BinaryJaccardIndex

from .types.Unet3D_V2 import Unet3D_V2
from .types.ResACEUnet import ResACEUnet
from .types.ResACEUnet_Zu import ResACEUnetZu
from .types.ResACEUnet_Grva2 import ResACEUnetGrva2
from .types.MACNN  import MACNN
from .types.UNetWu import UNetWu
from .types.FaultSegPlus import FaultSegPlus
from .types.DBRNetV2 import DBRNetV2
from .types.ResACEUnetV2 import ResACEUnetV2, ChannelAffine, swapNorm


class ModelNetwork:
    selected = None

    def __init__(self, network, img_size, classes=1, channels=1, lr=1e-4, dropout=0.1, num_filters=16):
        self.network  = network
        self.img_size = img_size
        self.classes  = classes
        self.multiclass  = (self.classes > 1)
        self.channels    = channels
        self.dropout     = dropout
        self.num_filters = num_filters
        self.lr = lr
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model  = self.get().to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        if self.multiclass:
            self.iou = MulticlassJaccardIndex(num_classes=self.classes, average='macro').to(self.device)
        else:
            self.iou = BinaryJaccardIndex(threshold=0.5).to(self.device)
    
    def get(self):
        classes = self.classes

        # UNET 3D MODIFICADA GRVA (LUCAS E CELIA)
        if self.network == 'dbrnet':
            return Unet3D_V2(img_channels=self.channels, classes=classes, num_filters=self.num_filters, dropout=self.dropout)

        # A MESMA dbrnet SEM AS GroupNorm (GRVA, 01/12; O PRÓPRIO types/Unet3D_V2.py COM batchnorm=False), PARA MEDIR SÓ O EFEITO DELAS
        if self.network == 'dbrnet_notnorm':
            return Unet3D_V2(img_channels=self.channels, classes=classes, num_filters=self.num_filters, dropout=self.dropout, batchnorm=False)

        # RESACUNET MODIFICADA COM BOTTLENECK E PROFUNDIDADE (ZU ET AL. 2024, ResACEUnet...pdf)
        if self.network == 'resaceunet_grva':
            return ResACEUnet(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, dropout_rate=self.dropout, input_shape=self.img_size)

        # A MESMA resaceunet_grva COM CADA GroupNorm TROCADO SÓ PELA ESCALA E DESLOCAMENTO POR CANAL (GRVA, 03/12; types/ResACEUnetV2.py), PARA MEDIR SÓ A NORMALIZAÇÃO
        if self.network == 'resaceunet_grva_notnorm':
            return swapNorm(ResACEUnet(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, dropout_rate=self.dropout, input_shape=self.img_size), ChannelAffine)

        # A MESMA resaceunet_grva COM CADA GroupNorm TROCADO PELO BatchNorm3d (GRVA, 03/12), QUE NA PREDIÇÃO USA A ESTATÍSTICA GUARDADA DO TREINO E NÃO A DA JANELA
        if self.network == 'resaceunet_grva_batchnorm':
            return swapNorm(ResACEUnet(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, dropout_rate=self.dropout, input_shape=self.img_size), torch.nn.BatchNorm3d)

        # resaceunet_grva_v2 (GRVA, 03/12; types/ResACEUnetV2.py): A RESACEUNET DA grva SEM GroupNorm NEM LayerNorm, ATENÇÃO POR COSSENO, ENTRADA EM z E AS DUAS LEITURAS NO z DA dbrnet_v2
        if self.network == 'resaceunet_grva_v2':
            return ResACEUnetV2(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, dropout=self.dropout, center=0.495343, scale=0.197027, img_size=self.img_size)

        # RESACEUNET DO ARTIGO, ENCODER DE 3 ESTÁGIOS (ZU ET AL. 2024, PRIMEIRO COMMIT DE 05/12/2024 EM github.com/39c5bb-miku/ResACEUnet)
        if self.network == 'resaceunet_zu':
            return ResACEUnetZu(in_channels=self.channels, out_channels=classes, img_size=self.img_size, feature_size=self.num_filters, hidden_size=self.num_filters * 32, dims=[self.num_filters * m for m in (2, 4, 32)], dropout_rate=self.dropout)

        # HÍBRIDA GRVA: O ESQUELETO DA UNET DO WU (unet_wu_z, ENTRADA EM z) COM PARES RESIDUAIS E OS BLOCOS ACE DO ARTIGO DO ZU NOS NÍVEIS 1/4 E 1/8
        if self.network == 'resaceunet_grva_2':
            return ResACEUnetGrva2(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, img_size=self.img_size, dropout=self.dropout, center=0.495343, scale=0.197027)

        # MACNN MULTIESCALA COM ATENÇÃO (GAO ET AL. 2022, 3 - Automatic fault detection...pdf)
        if self.network == 'macnn':
            return MACNN(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, dropout_rate=self.dropout, input_shape=self.img_size)

        # UNET DO FAULTSEG3D, SEM NORMALIZAÇÃO NEM DROPOUT (WU ET AL. 2019, fault_seg (wu).pdf; unet3.py EM github.com/xinwucwp/faultSeg), COM A ENTRADA [0, 1] DO dataset_wu_n_p
        # (E DOS BLOCOS) DEVOLVIDA AO z-SCORE EM QUE O WU TREINOU: O dataset_wu_n_p É
        # p = 0,197027 z + 0,495343 (CORTE NO p01/p99 DO CONJUNTO, -2,514 E 2,561 DESVIOS), E SEM NORMALIZAÇÃO A REDE APRENDE NA ESCALA QUE RECEBE
        if self.network == 'unet_wu_z':
            return UNetWu(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, center=0.495343, scale=0.197027)

        # dbrnet_v2 (GRVA, 01/12; types/DBRNetV2.py): A dbrnet SEM GroupNorm, ISOTRÓPICA E COM DUAS ESCALAS NO z PESADAS PELO PERÍODO LOCAL, A ENTRADA EM z DA unet_wu_z
        if self.network == 'dbrnet_v2':
            return DBRNetV2(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, dropout=self.dropout, center=0.495343, scale=0.197027)

        # UNET DO FAULTSEG3D PLUS, UM NÍVEL A MAIS E O DOBRO DE CANAIS (LI, WU ET AL. 2024, GEOPHYSICS; unetsig.py EM projeto_wu_plus), COM A ENTRADA EM z DA unet_wu_z
        if self.network == 'faultseg_plus':
            return FaultSegPlus(in_channels=self.channels, num_classes=classes, base_filters=self.num_filters, center=0.495343, scale=0.197027)

        return None
