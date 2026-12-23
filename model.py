"""Siamese ResNet-34 used in the project.

Both photos go through the SAME encoder (shared weights). At four scales we
subtract the features, project them to 64 channels, resize them to 64x64,
concatenate them and decode them into 3 classes:
0 = Background, 1 = Added, 2 = Removed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet34_Weights

IMAGE_SIZE = 256
CLASS_NAMES = ["Background", "Added", "Removed"]


class SiameseResNet34(nn.Module):
    def __init__(self, pretrained=False, diff="abs"):
        """diff="abs"    : |before - after|. Used for every result in the report.
                           Swapping the two photos gives the same output.
           diff="signed" : after - before. Swapping the photos changes the output,
                           so the network can learn the direction of the change."""
        super().__init__()
        assert diff in ("abs", "signed")
        self.diff = diff
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        resnet = models.resnet34(weights=weights)

        self.conv1, self.bn1 = resnet.conv1, resnet.bn1
        self.relu, self.maxpool = resnet.relu, resnet.maxpool
        self.layer1, self.layer2 = resnet.layer1, resnet.layer2
        self.layer3, self.layer4 = resnet.layer3, resnet.layer4

        self.project1 = nn.Conv2d(64, 64, 1)
        self.project2 = nn.Conv2d(128, 64, 1)
        self.project3 = nn.Conv2d(256, 64, 1)
        self.project4 = nn.Conv2d(512, 64, 1)

        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),
        )

    def encoder_parameters(self):
        for m in (self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def encode(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f1, f2, f3, f4

    def forward(self, before, after):
        projections = (self.project1, self.project2, self.project3, self.project4)
        differences = []
        for fb, fa, project in zip(self.encode(before), self.encode(after), projections):
            d = fa - fb
            if self.diff == "abs":
                d = torch.abs(d)
            d = F.interpolate(project(d), size=(IMAGE_SIZE // 4, IMAGE_SIZE // 4),
                              mode="bilinear", align_corners=False)
            differences.append(d)
        out = self.decoder(torch.cat(differences, dim=1))
        return F.interpolate(out, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                             align_corners=False)


def load_model(checkpoint, device="cpu", diff="abs"):
    model = SiameseResNet34(pretrained=False, diff=diff)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device).eval()
