import torch
import torch.nn as nn
from mobilenet.reference.blocks import DepthwiseSeparable


class MobileNetV1(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()

        self.conv0 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(32)
        self.relu0 = nn.ReLU(inplace=True)

        # DepthwiseSeparable Stage
        self.ds0  = DepthwiseSeparable(32, 64, stride=1)

        self.ds1  = DepthwiseSeparable(64, 128, stride=2)
        self.ds2  = DepthwiseSeparable(128, 128, stride=1)

        self.ds3  = DepthwiseSeparable(128, 256, stride=2)
        self.ds4  = DepthwiseSeparable(256, 256, stride=1)

        self.ds5  = DepthwiseSeparable(256, 512, stride=2)

        self.ds6  = DepthwiseSeparable(512, 512, stride=1)
        self.ds7  = DepthwiseSeparable(512, 512, stride=1)
        self.ds8  = DepthwiseSeparable(512, 512, stride=1)
        self.ds9  = DepthwiseSeparable(512, 512, stride=1)
        self.ds10 = DepthwiseSeparable(512, 512, stride=1)

        self.ds11 = DepthwiseSeparable(512, 1024, stride=2)
        self.ds12 = DepthwiseSeparable(1024, 1024, stride=1)

        # Head
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu0(self.bn0(self.conv0(x)))

        x = self.ds0(x)
        x = self.ds1(x)
        x = self.ds2(x)
        x = self.ds3(x)
        x = self.ds4(x)
        x = self.ds5(x)
        x = self.ds6(x)
        x = self.ds7(x)
        x = self.ds8(x)
        x = self.ds9(x)
        x = self.ds10(x)
        x = self.ds11(x)
        x = self.ds12(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
