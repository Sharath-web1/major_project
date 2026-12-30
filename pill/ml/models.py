"""Model zoo for the aircraft-defect classifier.

Single models  : custom_cnn, vgg16, vgg19, resnet18, resnet50, inception_v3, inception_v4,
                 efficientnet_b0..b3, efficientnet_b8, mobilenetv3
Hybrid models  : "a+b"  -> two backbones run side by side, pooled features concatenated,
                 one shared classifier head (e.g. "vgg16+resnet50").
Frozen variants: suffix "_frozen" -> ImageNet backbone frozen, only the head is trained.
"""
import torch
import torch.nn as nn
import torchvision.models as tv

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None

TIMM_NAMES = {
    "inception_v4": "inception_v4.tf_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "efficientnet_b1": "efficientnet_b1.ft_in1k",
    "efficientnet_b2": "efficientnet_b2.ra_in1k",
    "efficientnet_b3": "efficientnet_b3.ra2_in1k",
    "efficientnet_b8": "tf_efficientnet_b8.ra_in1k",
    "mobilenetv3": "mobilenetv3_large_100.ra_in1k",
}


class AvgMaxPool(nn.Module):
    """Global average pooling and global max pooling, concatenated (a small local defect survives the max, not the average)."""

    def forward(self, x):
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)


class CustomCNN(nn.Module):
    """Our own network: 4 conv blocks (Conv-BN-ReLU x2 + MaxPool), global pooling.
    pool="avg" (default, used by every main run) or "avgmax" (average + max pooling, model name "custom_cnn_gmp")."""

    def __init__(self, pool="avg"):
        super().__init__()
        self.out_dim = 512 if pool == "avgmax" else 256
        chans = [3, 32, 64, 128, 256]
        blocks = []
        for i in range(4):
            blocks += [
                nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True),
                nn.Conv2d(chans[i + 1], chans[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = AvgMaxPool() if pool == "avgmax" else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.pool(self.features(x))


def make_backbone(name: str, pretrained: bool = True):
    """Return (module producing a pooled feature vector, feature dimension)."""
    if name in ("custom_cnn", "custom_cnn_gmp"):
        m = CustomCNN("avgmax" if name == "custom_cnn_gmp" else "avg")
        return m, m.out_dim
    if name in ("vgg16", "vgg19"):
        ctor = tv.vgg16 if name == "vgg16" else tv.vgg19
        w = "IMAGENET1K_V1" if pretrained else None
        m = ctor(weights=w)
        return nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 512
    if name in ("resnet18", "resnet50"):
        ctor = tv.resnet18 if name == "resnet18" else tv.resnet50
        w = ("IMAGENET1K_V1" if name == "resnet18" else "IMAGENET1K_V2") if pretrained else None
        m = ctor(weights=w)
        d = m.fc.in_features
        m.fc = nn.Identity()
        return m, d
    if name == "inception_v3":
        if pretrained:
            m = tv.inception_v3(weights="IMAGENET1K_V1")
        else:
            m = tv.inception_v3(weights=None, aux_logits=True, init_weights=True)
        m.aux_logits = False
        m.AuxLogits = None
        m.fc = nn.Identity()
        return m, 2048
    if name in TIMM_NAMES:
        if timm is None:
            raise RuntimeError("pip install timm")
        m = timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=0)
        with torch.no_grad():  # probe the real pooled-feature size (e.g. mobilenetv3 adds a 1280-d conv head)
            d = m.eval()(torch.zeros(2, 3, 160, 160)).shape[1]
        return m.train(), d
    raise ValueError(f"unknown backbone {name}")


class Classifier(nn.Module):
    """One or more backbones (feature-level fusion) + shared MLP head."""

    def __init__(self, backbone_names, num_classes, pretrained=True, dropout=0.4, hidden=256, freeze=False):
        super().__init__()
        bbs, dims = [], []
        for n in backbone_names:
            m, d = make_backbone(n, pretrained)
            bbs.append(m)
            dims.append(d)
        self.backbones = nn.ModuleList(bbs)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(sum(dims), hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self.frozen = freeze
        if freeze:
            for p in self.backbones.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:  # keep frozen backbones' BN statistics fixed
            self.backbones.eval()
        return self

    def forward(self, x):
        feats = [b(x) for b in self.backbones]
        f = feats[0] if len(feats) == 1 else torch.cat(feats, dim=1)
        return self.head(f)


def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.4,
                grad_ckpt: bool = False) -> Classifier:
    freeze = name.endswith("_frozen")
    base = name[: -len("_frozen")] if freeze else name
    parts = base.split("+")
    # custom CNN has no pretrained weights; mixed hybrids still pretrain their other half
    model = Classifier(parts, num_classes, pretrained=pretrained, dropout=dropout, freeze=freeze)
    if grad_ckpt:
        for b in model.backbones:
            if hasattr(b, "set_grad_checkpointing"):
                b.set_grad_checkpointing(True)
    return model


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train
