"""
Model 1A — Custom CNN (no pretrained weights).

Architecture:
    Conv(3->32, 3x3) -> BN -> ReLU -> MaxPool(2)   [112x112]
    Conv(32->64, 3x3) -> BN -> ReLU -> MaxPool(2)  [56x56]
    Conv(64->128, 3x3) -> BN -> ReLU -> MaxPool(2) [28x28]
    Conv(128->256, 3x3) -> BN -> ReLU -> MaxPool(2)[14x14]
    AdaptiveAvgPool(1x1) -> Flatten
    Dropout(0.4) -> Linear(256, num_classes)
"""

import torch.nn as nn


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()

        def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(3,   32),
            conv_block(32,  64),
            conv_block(64,  128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)
