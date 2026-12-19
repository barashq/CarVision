"""Свёрточная сеть для распознавания марки автомобиля."""
import torch
from torch import nn


def block(inputs, outputs):
    # Свёртка сохраняет ширину и высоту, пуллинг уменьшает их вдвое.
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CarCNN(nn.Module):
    def __init__(self, num_classes, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # CrossEntropyLoss принимает логиты напрямую.
        return self.classifier(self.features(x))


MODEL_NAMES = {"cnn": "CNN", "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0"}


def build_model(architecture, num_classes, dropout, pretrained=False):
    if architecture == "cnn":
        return CarCNN(num_classes, dropout)
    if architecture == "efficientnet_b0":
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        inputs = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(inputs, num_classes))
        return model
    if architecture != "resnet18":
        raise ValueError(f"Неизвестная архитектура {architecture}")

    from torchvision.models import ResNet18_Weights, resnet18

    # Веса ImageNet нужны только в начале нового обучения.
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    classes = checkpoint["classes"]
    # В первых экспериментах название архитектуры не сохранялось.
    architecture = checkpoint.get("architecture", "cnn")
    model = build_model(architecture, len(classes), checkpoint["dropout"]).to(device)
    model.architecture = architecture
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes, checkpoint["preprocess"]
