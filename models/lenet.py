import torch
import torch.nn as nn
import torch.nn.functional as F

class LightCNN(nn.Module):
    """
    Lightweight CNN with three convolutional and three dense layers,
    matching the setup described for DMNIST/MNIST in the literature.
    """
    def __init__(self, num_classes=10):
        super(LightCNN, self).__init__()
        # Input is 1x32x32
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.adap_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # 3 MaxPools + AdaptivePool reduce input to 4x4
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.adap_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def build_lenet(num_classes: int = 10):
    return LightCNN(num_classes)
