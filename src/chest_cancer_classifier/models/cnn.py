
import torch
import torch.nn as nn

from chest_cancer_classifier.constants.labels import CLASS_NAMES


class ConvBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ChestCTCNN(nn.Module):

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        dropout: float = 0.3
    ):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.dropout = nn.Dropout(p=dropout)

        self.classifier = nn.Linear(
            in_features=256,
            out_features=num_classes
        )

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):

        if isinstance(module, nn.Conv2d):

            nn.init.kaiming_uniform_(
                module.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.BatchNorm2d):

            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Linear):

            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):

        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.dropout(x)
        x = self.classifier(x)

        return x


def build_custom_cnn(
    num_classes: int = len(CLASS_NAMES),
    dropout: float = 0.3
) -> ChestCTCNN:

    return ChestCTCNN(
        num_classes=num_classes,
        dropout=dropout
    )
