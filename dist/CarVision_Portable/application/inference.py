"""Распознавание только локальной моделью на процессоре."""
import os
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import efficientnet_b0

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(min(4, os.cpu_count() or 1))


def load():
    data = torch.load(ROOT / "models/best.pth", map_location="cpu", weights_only=True)
    names = data["classes"]
    prep = data["preprocess"]
    if data["architecture"] != "efficientnet_b0" or len(names) != 10 or prep["size"] != 224:
        raise ValueError("Неверная модель. Восстановите models/best.pth из архива.")
    model = efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(data["dropout"]), nn.Linear(1280, len(names)))
    model.load_state_dict(data["state_dict"])
    model.eval()
    transform = transforms.Compose([
        transforms.Resize(prep["resize"]),
        transforms.CenterCrop(prep["size"]),
        transforms.ToTensor(),
        transforms.Normalize(prep["mean"], prep["std"]),
    ])
    return model, names, transform


@torch.inference_mode()
def predict(image, loaded):
    model, names, transform = loaded
    batch = transform(image).unsqueeze(0)
    scores, indices = model(batch).softmax(dim=1)[0].topk(3)
    return [(names[i], score) for i, score in zip(indices.tolist(), scores.tolist())]
