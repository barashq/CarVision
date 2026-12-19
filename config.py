"""Общие настройки и проверка видеокарты."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"

IMAGENET = {
    "size": 224,
    "resize": 256,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

PREPROCESS = {
    "size": 128,
    "mean": [0.5] * 3,
    "std": [0.5] * 3,
}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
    print("torch.cuda.is_available()", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))
        a = torch.ones(512, 512, device="cuda")
        result = a @ a
        assert (result == 512).all().item()
        print("Умножение матриц 512x512 успешно,", result.device)
    else:
        print("Используется CPU. Проверьте драйвер и сборку PyTorch.")
