import torch
import torch.nn as nn
import timm


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x, channel_dim=1):
        p = self.p.clamp(min=1.0, max=10.0)

        if x.dim() == 4:
            # Определяем пространственные оси (все кроме Batch=0 и channel_dim)
            spatial_dims = (2, 3) if channel_dim == 1 else (1, 2)
            return x.clamp(min=self.eps).pow(p).mean(dim=spatial_dims).pow(1.0 / p)

        elif x.dim() == 3:
            # Определяем ось токенов (все кроме Batch=0 и channel_dim)
            token_dim = 2 if channel_dim == 1 else 1
            return x.clamp(min=self.eps).pow(p).mean(dim=token_dim).pow(1.0 / p)

        elif x.dim() == 2:
            return x

        else:
            raise ValueError(f"GeM: неподдерживаемая размерность тензора {x.shape}")


class WhaleEmbedder(nn.Module):
    def __init__(self, backbone_name, embed_dim=256, pretrained=True, img_size=224):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool='',
        )

        # Делаем пробный прогон в режиме eval, чтобы точно узнать реальную форму выхода
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(2, 3, img_size, img_size)
            feat = self.backbone(dummy)
            if isinstance(feat, (list, tuple)):
                feat = feat[-1]

        # Автоматически определяем реальное число каналов и где находится ось каналов
        if feat.dim() == 4:
            # Обычно (B, C, H, W), но у Swin/EVA бывает (B, H, W, C)
            # Сравниваем с H и W: ось каналов обычно больше пространственных осей на выходе
            if feat.shape[1] >= feat.shape[-1]:
                self.channel_dim = 1
                in_features = feat.shape[1]
            else:
                self.channel_dim = -1
                in_features = feat.shape[-1]
        elif feat.dim() == 3:
            # Сравниваем ось 1 и ось 2 с известным num_features или берем большую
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

        # Используем реальное in_features (например, 320), а не 960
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
