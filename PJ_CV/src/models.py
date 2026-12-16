"""Архитектуры: своя CNN и ResNet18 с разными стратегиями fine-tuning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models

from .config import NUM_CLASSES


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + self.shortcut(x))
        return out


class ScratchResNet(nn.Module):
    """
    Компактная ResNet-подобная сеть под малый grayscale-датасет.
    Мотивация: residual-связи стабилизируют обучение с нуля,
    глубина умеренная — меньше риск переобучения на ~400 train-примерах.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 32),
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.layer3 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def build_resnet18(strategy: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    strategy:
      - head: только классификатор
      - partial: разморозка layer4 + fc
      - full: вся сеть
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    net = models.resnet18(weights=weights)
    in_features = net.fc.in_features
    net.fc = nn.Linear(in_features, num_classes)

    if strategy == "head":
        for p in net.parameters():
            p.requires_grad = False
        for p in net.fc.parameters():
            p.requires_grad = True
    elif strategy == "partial":
        for p in net.parameters():
            p.requires_grad = False
        for p in net.layer4.parameters():
            p.requires_grad = True
        for p in net.fc.parameters():
            p.requires_grad = True
    elif strategy == "full":
        for p in net.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return net


def build_model(name: str) -> nn.Module:
    """
    name:
      scratch | resnet18_head | resnet18_partial | resnet18_full
    """
    if name == "scratch":
        return ScratchResNet()
    if name == "resnet18_head":
        return build_resnet18("head")
    if name == "resnet18_partial":
        return build_resnet18("partial")
    if name == "resnet18_full":
        return build_resnet18("full")
    raise ValueError(name)


def trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
