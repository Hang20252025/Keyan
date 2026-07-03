import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7, stride=2, dropout=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        self.shortcut = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x):
        return self.net(x) + self.shortcut(x)


class IQCNN1D(nn.Module):
    def __init__(self, num_classes=16, feature_dim=256):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        self.backbone = nn.Sequential(
            ConvBlock(32, 64, kernel_size=7, stride=2, dropout=0.05),
            ConvBlock(64, 128, kernel_size=7, stride=2, dropout=0.05),
            ConvBlock(128, 256, kernel_size=5, stride=2, dropout=0.10),
            ConvBlock(256, feature_dim, kernel_size=5, stride=2, dropout=0.10),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x, return_feature=False):
        """
        x: [B, 2, L]
        """
        x = self.stem(x)
        x = self.backbone(x)
        feat = self.pool(x).squeeze(-1)
        logits = self.classifier(feat)

        if return_feature:
            return logits, feat

        return logits
