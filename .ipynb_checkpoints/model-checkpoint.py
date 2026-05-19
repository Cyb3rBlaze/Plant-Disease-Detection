import torch.nn as nn
import torchvision.models as models


class PlantDiseaseModel(nn.Module):
    def __init__(
        self,
        num_classes=15,
        backbone="mobilenet_v3_small",
        pretrained=True
    ):
        super().__init__()

        backbone = backbone.lower()

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.model = models.resnet18(weights=weights)

            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, num_classes)

        elif backbone == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.model = models.mobilenet_v3_large(weights=weights)

            in_features = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Linear(in_features, num_classes)

        elif backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.model = models.mobilenet_v3_small(weights=weights)

            in_features = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Linear(in_features, num_classes)

        else:
            raise ValueError(
                "Invalid backbone. Choose from: "
                "'resnet18', 'mobilenet_v3_large', 'mobilenet_v3_small'"
            )

    def forward(self, x):
        return self.model(x)