import torch.nn as nn
from torchvision import models

def get_resnet18_cifar10():
    # 1. Load the pre-trained architecture and its weights
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # 2. Extract the size of the final data pipe
    num_ftrs = model.fc.in_features
    
    # 3. Amputate and replace the final classification layer
    model.fc = nn.Linear(num_ftrs, 10)
    
    return model