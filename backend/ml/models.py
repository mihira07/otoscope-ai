"""Deep models for otoscope classification (PyTorch). All take (B,3,224,224) and return (B, n_classes) logits.

  claunet : attention U-Net style encoder-decoder (ResNet-34 encoder, attention-gated skip connections) with a
            classification head over multi-scale features. The dataset has no segmentation masks, so it is trained
            with the class label only.
  hybrid  : CNN + Vision Transformer hybrid - ResNet-34 (to stride 16) produces a 14x14 feature map that becomes
            196 tokens for a 4-layer transformer encoder.
  vit     : Vision Transformer ViT-B/16 (ImageNet-pretrained), new classification head.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models

NAMES = {"claunet": "CLA-UNet (attention U-Net encoder-decoder + classifier)",
         "hybrid": "CNN-Transformer hybrid (ResNet-34 + ViT encoder)",
         "vit": "Vision Transformer (ViT-B/16)"}


def _resnet34(pretrained):
    return models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)


class HybridCNNViT(nn.Module):
    def __init__(self, n_classes, pretrained=True, dim=256, depth=4, heads=8):
        super().__init__()
        r = _resnet34(pretrained)
        self.cnn = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)   # -> (B,256,14,14)
        self.proj = nn.Conv2d(256, dim, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 14 * 14 + 1, dim)); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim); self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        t = self.proj(self.cnn(x)).flatten(2).transpose(1, 2)                  # (B,196,dim)
        t = torch.cat([self.cls.expand(x.shape[0], -1, -1), t], 1) + self.pos
        return self.head(self.norm(self.encoder(t)[:, 0]))


class AttnGate(nn.Module):
    """Additive attention gate: the coarse decoder signal g decides which skip-connection features x to keep."""
    def __init__(self, g_ch, x_ch, inter):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter, 1), nn.BatchNorm2d(inter))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter, 1), nn.BatchNorm2d(inter))
        self.psi = nn.Sequential(nn.Conv2d(inter, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x)))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.att = AttnGate(in_ch, skip_ch, max(8, skip_ch // 2))
        self.conv = nn.Sequential(nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True),
                                  nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, self.att(x, skip)], 1))


class CLAUNet(nn.Module):
    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        r = _resnet34(pretrained)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)       # 64  @112
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # 64@56, 128@28, 256@14, 512@7
        self.d3 = UpBlock(512, 256, 256); self.d2 = UpBlock(256, 128, 128)
        self.d1 = UpBlock(128, 64, 64);  self.d0 = UpBlock(64, 64, 32)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(512 + 256 + 128 + 64 + 32, n_classes)

    def forward(self, x):
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); b = self.l4(s3)
        u3 = self.d3(b, s3); u2 = self.d2(u3, s2); u1 = self.d1(u2, s1); u0 = self.d0(u1, s0)
        gp = lambda t: F.adaptive_avg_pool2d(t, 1).flatten(1)
        return self.fc(self.drop(torch.cat([gp(b), gp(u3), gp(u2), gp(u1), gp(u0)], 1)))


def build(name, n_classes, pretrained=True):
    if name == "vit":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
        return m
    if name == "hybrid": return HybridCNNViT(n_classes, pretrained)
    if name == "claunet": return CLAUNet(n_classes, pretrained)
    raise ValueError(name)
