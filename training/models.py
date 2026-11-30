"""Digit classifiers: Model A (CustomCNN, from scratch) and Model B (VGG16, pretrained)"""
import time

import torch
import torch.nn as nn
from torchvision.models import vgg16

NUM_CLASSES = 11  # digits 0-9 and background (10)


def _conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ModelA(nn.Module):
    """CustomCNN for 32x32 crops.

    32x32 -> block (32) -> 16x16 -> block (64) -> 8x8 -> block (128) -> 4x4
          -> global average pool -> dropout -> 11 classes
    """

    def __init__(self, widths=(32, 64, 128), dropout=0.3):
        super(ModelA, self).__init__()
        self.features = nn.Sequential(
            _conv_block(3, widths[0]),
            _conv_block(widths[0], widths[1]),
            _conv_block(widths[1], widths[2]),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(widths[2], NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)        # (N, 128, 4, 4)
        x = torch.flatten(self.pool(x), 1)
        x = self.dropout(x)
        return self.classifier(x)   # (N, 11)


class ModelB(nn.Module):
    """VGG16 convolution layers with a new small head for 64x64 crops.

    64x64 -> VGG16 features -> 2x2x512 -> global average pool -> 256 -> dropout -> 11 classes
    """

    def __init__(self, pretrained=False, hidden=256, dropout=0.5):
        super(ModelB, self).__init__()
        self.features = vgg16(pretrained=pretrained).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)        # (N, 512, 2, 2)
        x = torch.flatten(self.pool(x), 1)
        return self.head(x)         # (N, 11)

    def freeze_features(self):
        """Stage 1: VGG16 convolutions fixed, only the head trains."""
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_last_block(self):
        """Stage 2: also train the last convolution block (features 24-30)."""
        for p in self.features[24:].parameters():
            p.requires_grad = True


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_model(model, size):
    model.eval()
    print("parameters:", count_parameters(model))

    with torch.no_grad():
        print("output shape:", tuple(model(torch.randn(4, 3, size, size)).shape))
        batch = torch.randn(200, 3, size, size)
        start = time.time()
        model(batch)
    print("CPU: {:.2f} s per 1000 crops".format((time.time() - start) * 5))


if __name__ == "__main__":
    print("Model A")
    check_model(ModelA(), 32)

    print("Model B")
    model_b = ModelB(pretrained=False)
    check_model(model_b, 64)
    model_b.freeze_features()
    print("trainable after freeze_features:", count_parameters(model_b))
    model_b.unfreeze_last_block()
    print("trainable after unfreeze_last_block:", count_parameters(model_b))