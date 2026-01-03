import timm
import torch.nn as nn


def create_swin_model(num_classes=5, pretrained=True):
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=pretrained,
        num_classes=num_classes
    )
    return model

