import torch.nn as nn
from torchvision.models import resnet18


# MLP para dados 28x28 (MNIST/FMNIST): 2 hidden layers, 256 units, Dropout 0.2
class SimpleMLP(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.features(x)


# ResNet18 adaptada para CIFAR (32x32): kernel 3x3 no conv1, sem maxpool inicial
class SlimResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = resnet18(weights=None)
        self.net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.net.maxpool = nn.Identity()
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x):
        return self.net(x)


MODEL_REGISTRY = {
    'mnist': lambda: SimpleMLP(10),
    'fmnist': lambda: SimpleMLP(10),
    'cifar10': lambda: SlimResNet18(10),
    'cifar100': lambda: SlimResNet18(100),
}


def get_model(dataset_name):
    return MODEL_REGISTRY[dataset_name]()