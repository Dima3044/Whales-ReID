import torch
import torch.nn as nn
import timm


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x, channel_dim=1):
        # Ограничиваем p, чтобы на первых эпохах не ушло в <= 0 и не вызвало NaN
        p = self.p.clamp(min=1.0, max=10.0)
        
        if x.dim() == 4:
            # Определяем пространственные оси (H, W) в зависимости от формата (B,C,H,W) или (B,H,W,C)
            spatial_dims = (2, 3) if channel_dim == 1 else (1, 2)
            return x.clamp(min=self.eps).pow(p).mean(dim=spatial_dims).pow(1.0 / p)
            
        elif x.dim() == 3:
            # Определяем ось токенов для 3D-тензоров (EVA-02, ViT, ViM)
            token_dim = 2 if channel_dim == 1 else 1
            return x.clamp(min=self.eps).pow(p).mean(dim=token_dim).pow(1.0 / p)
            
        elif x.dim() == 2:
            return x
            
        else:
            raise ValueError(f"GeM: неподдерживаемая размерность тензора {x.shape}")


class WhaleEmbedder(nn.Module):
    def __init__(self, backbone_name, embed_dim=256, pretrained=True, img_size=(448, 224)):
        super().__init__()
        
        # 1. Безопасная распаковка img_size (защита от int и случайных вложенных кортежей)
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        elif isinstance(img_size, (tuple, list)) and len(img_size) == 1 and isinstance(img_size[0], (tuple, list)):
            img_size = tuple(img_size[0])
            
        h, w = int(img_size[0]), int(img_size[1])

        # 2. Универсальная инициализация бэкбона (для трансформеров и для CNN)
        try:
            # Сначала пробуем передать img_size и dynamic_img_size (нужно для EVA-02, ViT, Swin)
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool='',
                img_size=(h, w),
                dynamic_img_size=True
            )
        except TypeError:
            # Если модель не принимает img_size/dynamic_img_size (FastViT, ConvNeXt, ResNet)
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool=''
            )

        # 3. Пробный прогон для автоматического определения реального числа каналов и их оси
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(2, 3, h, w)
            feat = self.backbone(dummy)
            if isinstance(feat, (list, tuple)):
                feat = feat[-1]

        if feat.dim() == 4:
            if feat.shape[1] >= feat.shape[-1]:
                self.channel_dim = 1
                in_features = feat.shape[1]
            else:
                self.channel_dim = -1
                in_features = feat.shape[-1]
        elif feat.dim() == 3:
            if feat.shape[1] == self.backbone.num_features or feat.shape[1] > feat.shape[2]:
                self.channel_dim = 1
                in_features = feat.shape[1]
            else:
                self.channel_dim = -1
                in_features = feat.shape[2]
        else:
            self.channel_dim = 1
            in_features = feat.shape[1]

        self.backbone.train()
        self.gem = GeM(p=3.0)

        # 4. Проекционная голова + BNNeck
        self.head = nn.Sequential(
            nn.Linear(in_features, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim)
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.head[0].weight, mode='fan_out')
        nn.init.constant_(self.head[1].weight, 1.0)
        nn.init.constant_(self.head[1].bias, 0.0)

    def forward(self, x):
        feat_map = self.backbone(x)
        if isinstance(feat_map, (list, tuple)):
            feat_map = feat_map[-1]

        pooled = self.gem(feat_map, channel_dim=self.channel_dim)
        return self.head(pooled)
