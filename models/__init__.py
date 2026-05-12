import torch.nn as nn
from config import ID_DATASET
from .vgg    import build_vgg16
from .resnet import build_resnet18
from .lenet  import build_lenet

def get_backbone(backbone_name: str = None, num_classes: int = 10, dataset_name: str = None) -> nn.Module:
    ds = dataset_name or ID_DATASET
    if backbone_name:
        name = backbone_name
    elif ds in ('mnist', 'dmnist'):
        name = 'lenet'
    elif ds == 'cifar100' or num_classes == 100:
        name = 'resnet18'
    elif ds in ('cifar10', 'cifar10_lt', 'classical', 'lt_mild', 'lt_heavy'):
        name = 'vgg16_bn'
    else:
        name = 'resnet18'
        
    if name == 'lenet':     return build_lenet(num_classes)
    if name == 'vgg16_bn':  return build_vgg16(num_classes)
    if name == 'resnet18':  return build_resnet18(num_classes)
    raise ValueError(f"Unknown backbone: {name!r}")

