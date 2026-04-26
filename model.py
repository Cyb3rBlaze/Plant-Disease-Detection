import torch.nn as nn
import torch.nn.functional as F

import torchvision

class PlantDiseaseResNet(nn.Module):
    def __init__(self, num_classes=15):
        super(PlantDiseaseResNet, self).__init__()
        
        self.resnet = torchvision.models.resnet18(pretrained=True)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
    
    def forward(self, x):
        return self.resnet(x)