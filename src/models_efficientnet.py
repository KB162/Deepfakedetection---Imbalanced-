"""
EfficientNet-B0 model for deepfake detection -- comparison architecture
against our ResNet-50 work. Uses the same overall strategy: pretrained
backbone, custom classification head, optional early-layer freezing.
"""

import torch.nn as nn
from torchvision import models


class DeepFakeEfficientNetB0(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, freeze_early_layers=True):
        super().__init__()

        # PARAMETER TO LOG: backbone = EfficientNet-B0, ImageNet pretrained
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.efficientnet_b0(weights=weights)

        # EfficientNet's classifier is a Sequential(Dropout, Linear) --
        # we replace the Linear layer's output size to match our 2 classes.
        in_features = self.model.classifier[1].in_features

        # PARAMETER TO LOG: same head style as our ResNet-50 enhanced model
        # Dropout(0.4) -> Linear(in_features->512) -> BatchNorm1d -> ReLU -> Dropout(0.2) -> Linear(512->2)
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

        if freeze_early_layers:
            self._freeze_early_layers()

    def _freeze_early_layers(self):
        # EfficientNet's backbone is organized as `features`, a list of
        # blocks (features[0] through features[8] for B0). We freeze the
        # first half (early, general-purpose layers), same logic as
        # freezing ResNet's conv1/bn1/layer1/layer2.
        # PARAMETER TO LOG: frozen blocks = features[0] through features[4]
        for i, block in enumerate(self.model.features):
            if i <= 4:
                for param in block.parameters():
                    param.requires_grad = False

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def forward(self, x):
        return self.model(x)