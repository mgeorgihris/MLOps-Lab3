"""Model for transfer learning: normalization layer + pretrained backbone."""

import torch
from torch import nn
from torchvision import models

from training.common import IMAGENET_MEAN, IMAGENET_STD


class Normalize(nn.Module):
    """First layer of the model: normalizes with the mean and std of ImageNet.

    It is part of the model, so it is exported inside the ONNX file and the
    inference code only has to resize the image and scale it to [0, 1]
    (no training-serving skew). Do not move or rename this class once models are
    registered: MLflow stores the pickled model with a reference to it.
    """

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def build_model(model_name: str, num_classes: int, seed: int) -> nn.Sequential:
    """Normalization layer followed by the backbone with a new final layer.

    The feature extractor (all the pretrained parameters) is frozen. Only the new
    final layer, with as many neurons as classes, is trained.
    """
    backbone = models.get_model(model_name, weights="IMAGENET1K_V1")
    for parameter in backbone.parameters():
        parameter.requires_grad = False

    # Fix the seed BEFORE creating the new layer: otherwise its initial weights
    # change in every run
    torch.manual_seed(seed)
    if hasattr(backbone, "fc"):  # resnet18
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    else:  # mobilenet_v2, mobilenet_v3_small, efficientnet_b0
        last_layer = backbone.classifier[-1]
        backbone.classifier[-1] = nn.Linear(last_layer.in_features, num_classes)

    return nn.Sequential(Normalize(), backbone)


def set_train_mode(model: nn.Module) -> None:
    """Training mode, but the frozen BatchNorm layers keep their ImageNet statistics.

    The parameters of the backbone are frozen, but the running mean/variance of
    BatchNorm would still change in train mode, and the model would behave
    differently in training and in evaluation.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
